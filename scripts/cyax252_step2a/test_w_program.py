from __future__ import annotations

import ast
import builtins
from contextlib import ExitStack, contextmanager
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import symtable
import sys
import tempfile
import types
import unittest
from typing import Any, Iterator
from unittest import mock

import w_program as wp


SYNTHETIC_SPIN = Fraction(16, 23)
SYNTHETIC_ALPHA = Fraction(1, 103)
SYNTHETIC_MASS = Fraction(123456789, 37)


def has_non_decimal_denominator(value: Fraction) -> bool:
    denominator = value.denominator
    while denominator % 2 == 0:
        denominator //= 2
    while denominator % 5 == 0:
        denominator //= 5
    return denominator > 1


def synthetic_runtime() -> wp.Runtime:
    overlay = os.environ.get(wp.MPMATH_OVERLAY_ENV)
    if not overlay:
        raise unittest.SkipTest(
            f"set {wp.MPMATH_OVERLAY_ENV} to the verified read-only overlay"
        )
    return wp.load_production_runtime(overlay)


def synthetic_row(
    spin: Fraction = SYNTHETIC_SPIN,
    mass_msun: Fraction = SYNTHETIC_MASS,
    row_id: int = 1,
) -> wp.SampleRow:
    assert has_non_decimal_denominator(spin)
    assert has_non_decimal_denominator(mass_msun)
    return wp.SampleRow(row_id=row_id, mass_msun=mass_msun, spin=spin)


def synthetic_pair(
    alpha: Fraction = SYNTHETIC_ALPHA,
    row: wp.SampleRow | None = None,
) -> wp.SelectedPair:
    assert has_non_decimal_denominator(alpha)
    selected_row = row or synthetic_row()
    mu = alpha / (wp.c13_g_ev_inverse_per_msun() * selected_row.mass_msun)
    return wp.SelectedPair(
        wp.MuPoint(mu**25, ("synthetic:off-grid-alpha",)),
        selected_row,
    )


def _write(path: Path, contents: bytes) -> str:
    path.write_bytes(contents)
    return hashlib.sha256(contents).hexdigest()


def synthetic_main_case(root: Path, run_id: str) -> dict[str, Any]:
    root.mkdir(parents=True)
    spec = root / "synthetic-spec.md"
    sample = root / "synthetic-sample.dat"
    grant = root / "synthetic-grant.json"
    review = root / "synthetic-review.json"
    spec_sha = _write(spec, b"synthetic spec fixture\n")
    # Valid decimal syntax is parsed, then replaced by non-decimal exact
    # rationals in the main-run fixture before any rate calculation.
    sample_sha = _write(sample, b"# synthetic fixture only\n123456789 0.6923\n")
    grant_sha = _write(grant, b'{"synthetic_only":true}\n')
    review_sha = _write(review, b'{"synthetic_only":true}\n')
    w_run = root / "w-run"
    w_run.mkdir()
    return {
        "root": root,
        "run_id": run_id,
        "spec": spec,
        "sample": sample,
        "grant": grant,
        "review": review,
        "spec_sha256": spec_sha,
        "sample_sha256": sample_sha,
        "grant_sha256": grant_sha,
        "review_sha256": review_sha,
        "output_dir": w_run / run_id,
    }


def synthetic_main_args(
    case: dict[str, Any], *, alpha_low: str = "0.020", output_dir: Path | None = None
) -> list[str]:
    overlay = os.environ.get(wp.MPMATH_OVERLAY_ENV)
    if not overlay:
        raise unittest.SkipTest(
            f"set {wp.MPMATH_OVERLAY_ENV} to the verified read-only overlay"
        )
    return [
        "--spec-file",
        str(case["spec"]),
        "--sample-file",
        str(case["sample"]),
        "--alpha-low",
        alpha_low,
        "--grant-record",
        str(case["grant"]),
        "--grant-sha256",
        case["grant_sha256"],
        "--review-record",
        str(case["review"]),
        "--review-sha256",
        case["review_sha256"],
        "--run-id",
        case["run_id"],
        "--output-dir",
        str(output_dir or case["output_dir"]),
        "--mpmath-overlay",
        overlay,
    ]


@contextmanager
def patched_synthetic_main(
    case: dict[str, Any], *, expected_rows: int = 1
) -> Iterator[None]:
    original_parser = wp.parse_sample_bytes

    def parse_non_decimal_rate_row(data: bytes) -> tuple[wp.SampleRow, ...]:
        parsed = original_parser(data)
        return tuple(
            wp.SampleRow(row.row_id, SYNTHETIC_MASS, SYNTHETIC_SPIN)
            for row in parsed
        )

    def one_safe_synthetic_point(rows: list[wp.SampleRow] | tuple[wp.SampleRow, ...]):
        return (synthetic_pair(SYNTHETIC_ALPHA, rows[0]).mu_point,)

    with ExitStack() as stack:
        stack.enter_context(
            mock.patch.multiple(
                wp,
                SPEC_SHA256=case["spec_sha256"],
                SAMPLE_SHA256=case["sample_sha256"],
                EXPECTED_SAMPLE_ROWS=expected_rows,
            )
        )
        stack.enter_context(
            mock.patch.object(
                wp, "parse_sample_bytes", side_effect=parse_non_decimal_rate_row
            )
        )
        stack.enter_context(
            mock.patch.object(wp, "build_mu_points", side_effect=one_safe_synthetic_point)
        )
        yield


class InputTests(unittest.TestCase):
    def test_ascii_parser_preserves_exact_decimals_and_duplicate_rows(self) -> None:
        rows = wp.parse_sample_bytes(
            b"# synthetic parser fixture\n\n 10.50 0.80 \n10.5 0.80\n"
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
            path.write_bytes(b"malformed synthetic content\n")
            with self.assertRaises(wp.Step2aError) as caught:
                wp.verify_file_identity(path, "0" * 64, "synthetic sample")
        self.assertEqual(caught.exception.category, "IDENTITY_MISMATCH")
        self.assertEqual(caught.exception.stage, "preflight")

    def test_exact_cutoff_is_strict(self) -> None:
        row = synthetic_row(mass_msun=Fraction(10, 3))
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
        key = Fraction(1, 3**100)
        points = wp._merge_mu_points(((key, "origin:b"), (key, "origin:a")))
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].origins, ("origin:a", "origin:b"))

    def test_build_mu_points_uses_exact_grid_replay_and_median_seams(self) -> None:
        rows = (
            synthetic_row(row_id=1, mass_msun=Fraction(7, 3)),
            synthetic_row(row_id=2, mass_msun=Fraction(11, 7)),
            synthetic_row(row_id=3, mass_msun=Fraction(19, 13)),
        )
        points = wp.build_mu_points(rows)
        by_key = {point.mu25_ev25: point for point in points}
        self.assertEqual(len(points), 111)
        self.assertIn(Fraction(1, 10**350), by_key)
        self.assertIn(Fraction(1, 10**250), by_key)
        replay = Fraction(Decimal("2.7e-13")) ** 25
        self.assertIn("replay:mu=2.7e-13-eV", by_key[replay].origins)
        median_mu = Fraction(3, 50) / (
            wp.c13_g_ev_inverse_per_msun() * Fraction(11, 7)
        )
        seam = by_key[median_mu**25]
        self.assertIn("seam:s0=0.06:mass_ref=median", seam.origins)

    def test_c13_g_literal_is_exact(self) -> None:
        expected = (
            Fraction(Decimal("1.99841e30"))
            / Fraction(Decimal("1.782622e-36"))
            / (10**9 * Fraction(Decimal("1.220890e19"))) ** 2
        )
        self.assertEqual(wp.c13_g_ev_inverse_per_msun(), expected)


class RuntimeTests(unittest.TestCase):
    def _copy_overlay(self, destination: Path) -> Path:
        source_text = os.environ.get(wp.MPMATH_OVERLAY_ENV)
        if not source_text:
            self.skipTest(
                f"set {wp.MPMATH_OVERLAY_ENV} to the verified read-only overlay"
            )
        source = Path(source_text)
        root = destination / "implementation-v1"
        overlay = root / "dependency" / "mpmath-1.4.1"
        overlay.parent.mkdir(parents=True)
        shutil.copytree(source, overlay)
        shutil.copy2(
            source.parent.parent / "dependency-manifest.json",
            root / "dependency-manifest.json",
        )
        return overlay

    def test_production_runtime_uses_verified_overlay(self) -> None:
        self.assertEqual(sys.flags.isolated, 1)
        self.assertEqual(sys.flags.dont_write_bytecode, 1)
        runtime = synthetic_runtime()
        self.assertEqual(runtime.version, wp.EXPECTED_MPMATH_VERSION)
        self.assertEqual(runtime.backend, "python")
        self.assertEqual(runtime.ctx.prec, wp.PRECISION_BITS)
        self.assertEqual(
            runtime.overlay_manifest_sha256,
            wp.EXPECTED_MPMATH_MANIFEST_SHA256,
        )
        self.assertEqual(runtime.verified_overlay_file_count, 100)
        self.assertEqual(runtime.interpreter_sha256, wp.EXPECTED_PYTHON_SHA256)

    def test_overlay_missing_manifest_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            overlay = Path(directory) / "implementation-v1" / "dependency" / "mpmath-1.4.1"
            overlay.mkdir(parents=True)
            with self.assertRaises(wp.Step2aError) as caught:
                wp.verify_mpmath_overlay(overlay)
        self.assertEqual(caught.exception.category, "INPUT_UNAVAILABLE")

    def test_overlay_file_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            overlay = self._copy_overlay(Path(directory))
            target = overlay / "mpmath" / "__init__.py"
            target.chmod(0o600)
            target.write_bytes(target.read_bytes() + b"\n# synthetic mutation\n")
            with self.assertRaises(wp.Step2aError) as caught:
                wp.verify_mpmath_overlay(overlay)
        self.assertEqual(caught.exception.category, "RUNTIME_OVERLAY_MISMATCH")

    def test_overlay_unlisted_file_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            overlay = self._copy_overlay(Path(directory))
            (overlay / "unlisted-synthetic-file.txt").write_text(
                "synthetic only\n", encoding="ascii"
            )
            with self.assertRaises(wp.Step2aError) as caught:
                wp.verify_mpmath_overlay(overlay)
        self.assertEqual(
            caught.exception.category, "RUNTIME_OVERLAY_UNLISTED_FILE"
        )

    def test_runtime_refuses_backend_mismatch(self) -> None:
        runtime = synthetic_runtime()
        with mock.patch.object(runtime.module.libmp, "BACKEND", "gmpy"):
            with self.assertRaises(wp.Step2aError) as caught:
                wp.load_production_runtime(runtime.module.__path__[0].rsplit("/mpmath", 1)[0])
        self.assertEqual(caught.exception.category, "RUNTIME_BACKEND_MISMATCH")

    def test_runtime_refuses_mpmath_preloaded_from_elsewhere(self) -> None:
        runtime = synthetic_runtime()
        fake = types.ModuleType("mpmath")
        fake.__file__ = "/synthetic/other-mpmath/__init__.py"
        overlay = Path(runtime.module.__file__).resolve().parents[1]
        with mock.patch.dict(sys.modules, {"mpmath": fake}):
            with self.assertRaises(wp.Step2aError) as caught:
                wp.load_production_runtime(overlay)
        self.assertEqual(caught.exception.category, "RUNTIME_MODULE_PRELOADED")

    def test_runtime_refuses_interpreter_sha_mismatch(self) -> None:
        runtime = synthetic_runtime()
        overlay = Path(runtime.module.__file__).resolve().parents[1]
        with mock.patch.object(wp, "EXPECTED_PYTHON_SHA256", "0" * 64):
            with self.assertRaises(wp.Step2aError) as caught:
                wp.load_production_runtime(overlay)
        self.assertEqual(
            caught.exception.category, "RUNTIME_INTERPRETER_SHA_MISMATCH"
        )

    def test_alpha_to_zero_trend_meets_explicit_tolerance(self) -> None:
        runtime = synthetic_runtime()
        row = synthetic_row()
        errors = []
        for alpha in (
            Fraction(1, 3**4),
            Fraction(1, 3**5),
            Fraction(1, 3**6),
            Fraction(1, 3**7),
            Fraction(1, 3**8),
            Fraction(1, 3**9),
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
        self.assertTrue(all(later < earlier for earlier, later in zip(errors, errors[1:])))
        tolerance = runtime.ctx.mpf("1e-3")
        self.assertLess(errors[-1], tolerance)

    def test_synthetic_main_success_writes_exactly_two_bound_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case = synthetic_main_case(Path(directory) / "case", "synthetic-main")
            with patched_synthetic_main(case):
                exit_status = wp.main(synthetic_main_args(case))
            self.assertEqual(exit_status, 0)
            self.assertEqual(
                {path.name for path in case["output_dir"].iterdir()},
                {"w-results.jsonl", "run-record.json"},
            )
            result = json.loads(
                (case["output_dir"] / "w-results.jsonl").read_text(encoding="ascii")
            )
            run_record = json.loads(
                (case["output_dir"] / "run-record.json").read_text(encoding="ascii")
            )
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["a_star"], wp.fraction_json(SYNTHETIC_SPIN))
        self.assertEqual(result["alpha_low"], wp.fraction_json(Fraction(1, 50)))
        self.assertEqual(run_record["status"], "COMPLETE")
        self.assertEqual(run_record["completed_count"], 1)
        self.assertEqual(run_record["unavailable_fields"], [])
        self.assertEqual(run_record["runtime"]["python_executable_sha256"], wp.EXPECTED_PYTHON_SHA256)

    def test_main_refuses_alpha_low_other_than_frozen_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case = synthetic_main_case(Path(directory) / "case", "bad-alpha-low")
            with patched_synthetic_main(case):
                exit_status = wp.main(synthetic_main_args(case, alpha_low="0.021"))
            record = json.loads(
                (case["output_dir"] / "run-record.json").read_text(encoding="ascii")
            )
        self.assertEqual(exit_status, 2)
        self.assertEqual(record["status"], "PREENTRY_FAILED")
        self.assertEqual(record["failure"]["termination_cause"], "ALPHA_LOW_MISMATCH")

    def test_main_refuses_each_input_identity_mismatch_and_records_preentry(self) -> None:
        for target in ("spec", "grant", "review", "sample"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                case = synthetic_main_case(Path(directory) / "case", f"bad-{target}")
                case[target].write_bytes(b"different synthetic bytes\n")
                with patched_synthetic_main(case):
                    exit_status = wp.main(synthetic_main_args(case))
                record = json.loads(
                    (case["output_dir"] / "run-record.json").read_text(
                        encoding="ascii"
                    )
                )
                self.assertEqual(exit_status, 2)
                self.assertEqual(record["status"], "PREENTRY_FAILED")
                self.assertEqual(
                    record["failure"]["termination_cause"], "IDENTITY_MISMATCH"
                )
                self.assertNotIn("runtime", record["unavailable_fields"])
                self.assertIn("selected_count", record["unavailable_fields"])

    def test_main_refuses_sample_row_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case = synthetic_main_case(Path(directory) / "case", "bad-row-count")
            with patched_synthetic_main(case, expected_rows=2):
                exit_status = wp.main(synthetic_main_args(case))
            record = json.loads(
                (case["output_dir"] / "run-record.json").read_text(encoding="ascii")
            )
        self.assertEqual(exit_status, 2)
        self.assertEqual(record["status"], "PREENTRY_FAILED")
        self.assertEqual(
            record["failure"]["termination_cause"], "SAMPLE_ROW_COUNT_MISMATCH"
        )

    def test_main_refuses_existing_output_directory_without_modifying_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case = synthetic_main_case(Path(directory) / "case", "already-exists")
            case["output_dir"].mkdir()
            sentinel = case["output_dir"] / "preserve.txt"
            sentinel.write_text("synthetic sentinel\n", encoding="ascii")
            exit_status = wp.main(synthetic_main_args(case))
            self.assertEqual(exit_status, 2)
            self.assertEqual(sentinel.read_text(encoding="ascii"), "synthetic sentinel\n")
            self.assertFalse((case["output_dir"] / "run-record.json").exists())

    def test_main_refuses_output_path_outside_w_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case = synthetic_main_case(Path(directory) / "case", "wrong-location")
            invalid_output = case["root"] / "other" / case["run_id"]
            exit_status = wp.main(
                synthetic_main_args(case, output_dir=invalid_output)
            )
            self.assertEqual(exit_status, 2)
            self.assertFalse(invalid_output.exists())

    def test_boundary_failure_lists_unavailable_result_fields(self) -> None:
        runtime = synthetic_runtime()
        pair = synthetic_pair()
        ratio = runtime.ctx.mpf(1)
        alpha = runtime.ctx.mpf(1) / 103
        boundary_error = wp.Step2aError(
            "SYNTHETIC_BOUNDARY_FAILURE",
            "synthetic boundary failure",
            stage="entry",
            argument="boundary",
        )
        with mock.patch.object(
            wp,
            "ratio_at",
            side_effect=[(ratio, alpha), boundary_error],
        ):
            with self.assertRaises(wp.Step2aError) as caught:
                wp.evaluate_pair(
                    runtime, pair, alpha_low=wp.SELECTION_CUTOFF
                )
        failure = wp._technical_record(pair, caught.exception)
        self.assertIn("alpha", failure["completed_fields"])
        self.assertIn("ratio_at_alpha", failure["completed_fields"])
        self.assertEqual(
            set(failure["unavailable_fields"]),
            {"alpha_boundary_used", "ratio_at_alpha_low", "w"},
        )

    def test_first_synthetic_failure_is_recorded_and_stops(self) -> None:
        runtime = synthetic_runtime()
        row = synthetic_row()
        bad = synthetic_pair(SYNTHETIC_ALPHA, row)
        good = synthetic_pair(Fraction(1, 107), row)
        with tempfile.TemporaryDirectory() as directory:
            w_run = Path(directory) / "w-run"
            w_run.mkdir()
            output_dir = w_run / "synthetic-failure"
            with mock.patch.object(
                wp, "production_carrier", return_value=runtime.ctx.mpf(0)
            ):
                record = wp.execute_pairs(
                    [bad, good],
                    runtime=runtime,
                    alpha_low=wp.SELECTION_CUTOFF,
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

    def test_execute_pairs_writes_interrupted_prefix_for_base_exceptions(self) -> None:
        runtime = synthetic_runtime()
        pair = synthetic_pair()
        for index, interruption in enumerate(
            (KeyboardInterrupt(), OSError("synthetic write/evaluation error"))
        ):
            with self.subTest(type=type(interruption).__name__), tempfile.TemporaryDirectory() as directory:
                w_run = Path(directory) / "w-run"
                w_run.mkdir()
                output_dir = w_run / f"interrupted-{index}"
                with mock.patch.object(wp, "evaluate_pair", side_effect=interruption):
                    with self.assertRaises(type(interruption)):
                        wp.execute_pairs(
                            [pair],
                            runtime=runtime,
                            alpha_low=wp.SELECTION_CUTOFF,
                            output_dir=output_dir,
                            run_metadata={"run_id": output_dir.name},
                            input_metadata={"synthetic_test_only": True},
                        )
                prefix = (output_dir / "w-results.jsonl").read_bytes()
                record = json.loads(
                    (output_dir / "run-record.json").read_text(encoding="ascii")
                )
                self.assertEqual(record["status"], "INTERRUPTED")
                self.assertEqual(record["prefix_sha256"], hashlib.sha256(prefix).hexdigest())
                self.assertEqual(record["prefix_record_count"], 0)
                self.assertEqual(record["started_utc"][-1], "Z")
                self.assertEqual(record["finished_utc"][-1], "Z")
                expected_exit = 130 if isinstance(interruption, KeyboardInterrupt) else 2
                self.assertEqual(record["exit_status"], expected_exit)

    def test_main_records_synthetic_sigterm_as_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case = synthetic_main_case(Path(directory) / "case", "sigterm-main")
            with patched_synthetic_main(case):
                with mock.patch.object(
                    wp,
                    "evaluate_pair",
                    side_effect=lambda *_args, **_kwargs: signal.raise_signal(
                        signal.SIGTERM
                    ),
                ):
                    exit_status = wp.main(synthetic_main_args(case))
            record = json.loads(
                (case["output_dir"] / "run-record.json").read_text(encoding="ascii")
            )
            prefix = (case["output_dir"] / "w-results.jsonl").read_bytes()
        self.assertEqual(exit_status, 128 + signal.SIGTERM)
        self.assertEqual(record["status"], "INTERRUPTED")
        self.assertEqual(record["prefix_sha256"], hashlib.sha256(prefix).hexdigest())
        self.assertEqual(record["interruption"]["termination_cause"], str(signal.SIGTERM))

    def test_ratio_refuses_nonpositive_and_nonfinite_rates(self) -> None:
        runtime = synthetic_runtime()
        with self.assertRaises(wp.Step2aError) as zero_denominator:
            wp.checked_ratio(
                runtime.ctx,
                w_nlo=runtime.ctx.mpf(1),
                w_lo=runtime.ctx.mpf(0),
                argument="interior",
            )
        self.assertEqual(zero_denominator.exception.category, "NONPOSITIVE_W_LO")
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
