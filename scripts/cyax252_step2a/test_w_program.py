from __future__ import annotations

import ast
import builtins
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import tempfile
import symtable
import unittest

import w_program as wp


def synthetic_runtime() -> wp.Runtime:
    overlay = os.environ.get(wp.MPMATH_OVERLAY_ENV)
    if not overlay:
        raise unittest.SkipTest(
            f"set {wp.MPMATH_OVERLAY_ENV} to the verified read-only overlay"
        )
    return wp.load_production_runtime(overlay)


def synthetic_row(spin: str = "0.731") -> wp.SampleRow:
    return wp.SampleRow(
        row_id=1,
        mass_msun=Fraction(Decimal("123456789")),
        spin=Fraction(Decimal(spin)),
    )


def synthetic_pair(alpha: Fraction, row: wp.SampleRow | None = None) -> wp.SelectedPair:
    selected_row = row or synthetic_row()
    mu = alpha / (
        wp.c13_g_ev_inverse_per_msun() * selected_row.mass_msun
    )
    return wp.SelectedPair(
        wp.MuPoint(mu**25, ("synthetic:off-grid-alpha",)),
        selected_row,
    )


class InputTests(unittest.TestCase):
    def test_ascii_parser_preserves_exact_decimals_and_duplicate_rows(self) -> None:
        rows = wp.parse_sample_bytes(
            b"# synthetic fixture\n\n 10.50 0.80 \n10.5 0.80\n"
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].row_id, 1)
        self.assertEqual(rows[1].row_id, 2)
        self.assertEqual(rows[0].mass_msun, Fraction(21, 2))
        self.assertEqual(rows[0].spin, Fraction(4, 5))
        self.assertEqual(rows[0].mass_msun, rows[1].mass_msun)
        self.assertEqual(rows[0].spin, rows[1].spin)

    def test_parser_rejects_non_two_token_data_rows(self) -> None:
        with self.assertRaises(wp.Step2aError) as caught:
            wp.parse_sample_bytes(b"10.5 0.8 extra\n")
        self.assertEqual(caught.exception.category, "INVALID_ROW")

    def test_parser_rejects_non_ascii(self) -> None:
        with self.assertRaises(wp.Step2aError) as caught:
            wp.parse_sample_bytes(b"10.5 \xff\n")
        self.assertEqual(caught.exception.category, "NON_ASCII_INPUT")

    def test_identity_mismatch_refuses_before_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.dat"
            path.write_bytes(b"malformed content that must not be parsed\n")
            with self.assertRaises(wp.Step2aError) as caught:
                wp.verify_file_identity(path, "0" * 64, "synthetic sample")
        self.assertEqual(caught.exception.category, "IDENTITY_MISMATCH")
        self.assertEqual(caught.exception.stage, "preflight")

    def test_exact_cutoff_is_strict(self) -> None:
        row = wp.SampleRow(1, Fraction(10), Fraction(4, 5))
        g = Fraction(1)
        at_boundary_mu = wp.SELECTION_CUTOFF / (g * row.mass_msun)
        below_boundary_mu = wp.SELECTION_CUTOFF / 2 / (g * row.mass_msun)
        boundary = wp.MuPoint(at_boundary_mu**25, ("synthetic:boundary",))
        below = wp.MuPoint(below_boundary_mu**25, ("synthetic:below",))
        self.assertEqual(wp.select_pairs([row], [boundary], g=g), ())
        selected = wp.select_pairs([row], [below], g=g)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].row.row_id, 1)

    def test_duplicate_mu_origins_are_merged(self) -> None:
        key = Fraction(1, 10**100)
        points = wp._merge_mu_points(((key, "origin:b"), (key, "origin:a")))
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].origins, ("origin:a", "origin:b"))


class RuntimeTests(unittest.TestCase):
    def test_production_runtime_uses_verified_overlay(self) -> None:
        runtime = synthetic_runtime()
        self.assertEqual(runtime.version, wp.EXPECTED_MPMATH_VERSION)
        self.assertEqual(runtime.backend, "python")
        self.assertEqual(runtime.ctx.prec, wp.PRECISION_BITS)
        self.assertEqual(
            runtime.overlay_manifest_sha256,
            wp.EXPECTED_MPMATH_MANIFEST_SHA256,
        )
        self.assertEqual(runtime.verified_overlay_file_count, 100)
        self.assertEqual(len(runtime.interpreter_sha256), 64)

    def test_overlay_manifest_is_checked_before_import(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            overlay = Path(directory) / "implementation-v1" / "dependency" / "mpmath-1.4.1"
            overlay.mkdir(parents=True)
            with self.assertRaises(wp.Step2aError) as caught:
                wp.verify_mpmath_overlay(overlay)
        self.assertEqual(caught.exception.category, "INPUT_UNAVAILABLE")

    def test_low_alpha_ratio_approaches_one_on_synthetic_points(self) -> None:
        runtime = synthetic_runtime()
        row = synthetic_row()
        errors = []
        for alpha in (
            Fraction(1, 200),
            Fraction(1, 400),
            Fraction(1, 800),
            Fraction(1, 1600),
        ):
            pair = synthetic_pair(alpha, row)
            mu = wp.mu_from_mu25(runtime.ctx, pair.mu_point.mu25_ev25)
            w_nlo, computed_alpha, _omega0 = wp._nlo_imaginary_frequency(
                runtime.ctx,
                mu=mu,
                mass_msun=row.mass_msun,
                spin=row.spin,
                argument="interior",
            )
            w_lo = wp.production_carrier(
                runtime.ctx, mu=mu, alpha=computed_alpha, spin=row.spin
            )
            ratio = wp.checked_ratio(
                runtime.ctx,
                w_nlo=w_nlo,
                w_lo=w_lo,
                argument="interior",
            )
            errors.append(abs(ratio - 1))
        self.assertLess(errors[-1], errors[0])

    def test_synthetic_success_path_writes_bound_schema(self) -> None:
        runtime = synthetic_runtime()
        pair = synthetic_pair(Fraction(3, 1000))
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "synthetic-run"
            sample_bytes = b"# synthetic only\n10 0.7\n"
            record = wp.execute_pairs(
                [pair],
                runtime=runtime,
                alpha_low=Fraction(1, 50),
                output_dir=output_dir,
                run_metadata={
                    "run_id": "synthetic-test",
                    "grant_sha256": None,
                    "review_sha256": None,
                },
                input_metadata={
                    "sample_sha256": hashlib.sha256(sample_bytes).hexdigest(),
                    "executable_sha256": wp.sha256_file(Path(wp.__file__)),
                    "synthetic_test_only": True,
                },
            )
            lines = (output_dir / "w-results.jsonl").read_text().splitlines()
            result = json.loads(lines[0])
        self.assertEqual(record["status"], "COMPLETE")
        self.assertEqual(record["selected_count"], 1)
        self.assertEqual(record["completed_count"], 1)
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["row_id"], 1)
        self.assertIn("significand", result["w"])
        self.assertFalse(record["runtime"]["synthetic_test_runtime_override"])
        self.assertEqual(record["runtime"]["mpmath_verified_overlay_file_count"], 100)

    def test_first_synthetic_failure_is_recorded_and_stops(self) -> None:
        runtime = synthetic_runtime()
        bad = synthetic_pair(Fraction(3, 1000), synthetic_row("0"))
        good = synthetic_pair(Fraction(1, 2000))
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "synthetic-failure"
            record = wp.execute_pairs(
                [bad, good],
                runtime=runtime,
                alpha_low=Fraction(1, 50),
                output_dir=output_dir,
                run_metadata={"run_id": "synthetic-failure"},
                input_metadata={"synthetic_test_only": True},
            )
            lines = (output_dir / "w-results.jsonl").read_text().splitlines()
            failure = json.loads(lines[0])
        self.assertEqual(record["status"], "PARTIAL")
        self.assertEqual(record["completed_count"], 0)
        self.assertEqual(len(lines), 1)
        self.assertEqual(failure["status"], "FAILED")
        self.assertEqual(failure["termination_cause"], "NONPOSITIVE_W_LO")

    def test_ratio_refuses_nonpositive_and_nonfinite_rates(self) -> None:
        runtime = synthetic_runtime()
        with self.assertRaises(wp.Step2aError) as zero_denominator:
            wp.checked_ratio(
                runtime.ctx,
                w_nlo=runtime.ctx.mpf(1),
                w_lo=runtime.ctx.mpf(0),
                argument="interior",
            )
        self.assertEqual(
            zero_denominator.exception.category, "NONPOSITIVE_W_LO"
        )
        with self.assertRaises(wp.Step2aError) as negative_rate:
            wp.checked_ratio(
                runtime.ctx,
                w_nlo=runtime.ctx.mpf(-1),
                w_lo=runtime.ctx.mpf(1),
                argument="boundary",
            )
        self.assertEqual(negative_rate.exception.category, "NONPOSITIVE_W_NLO")
        with self.assertRaises(wp.Step2aError) as nonfinite_rate:
            wp.checked_ratio(
                runtime.ctx,
                w_nlo=runtime.ctx.inf,
                w_lo=runtime.ctx.mpf(1),
                argument="interior",
            )
        self.assertEqual(nonfinite_rate.exception.category, "NONFINITE_VALUE")


class StaticBoundaryTests(unittest.TestCase):
    def test_program_has_no_bhsr_or_superrad_import(self) -> None:
        source = Path(wp.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".", 1)[0])
        self.assertNotIn("bhsr", imports)
        self.assertNotIn("superrad", imports)

    def test_program_has_no_unresolved_global_names(self) -> None:
        source = Path(wp.__file__).read_text(encoding="utf-8")
        module = symtable.symtable(source, wp.__file__, "exec")
        module_names = {
            symbol.get_name()
            for symbol in module.get_symbols()
            if symbol.is_assigned() or symbol.is_imported()
        }
        allowed = set(dir(builtins)) | {
            "__file__",
            "__name__",
            "__package__",
            "__spec__",
        }
        unresolved: list[str] = []

        def inspect_scope(scope: symtable.SymbolTable) -> None:
            if scope is not module:
                for symbol in scope.get_symbols():
                    name = symbol.get_name()
                    if (
                        symbol.is_global()
                        and symbol.is_referenced()
                        and name not in module_names
                        and name not in allowed
                    ):
                        unresolved.append(f"{scope.get_name()}:{name}")
            for child in scope.get_children():
                inspect_scope(child)

        inspect_scope(module)
        self.assertEqual(unresolved, [])


if __name__ == "__main__":
    unittest.main()
