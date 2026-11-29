"""Standalone step 2a widening program for CYAX-0252-GATE-A1-001.

The production CLI is bound to the frozen input specification and its runtime
identity. Do not import BHSR or SuperRad from this module.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import sys
from typing import Any, Iterable, Mapping, Sequence


SPEC_SHA256 = "a6a507e696ffb574b0b2cb80f0723188f3e87bb65f09b2cc9275470e3e281f9d"
SAMPLE_SHA256 = "d2e2f88abcdbd6a545f4c20d071df844b253fefbadcd20bd601734bacbdf1318"
PAPER_SHA256 = "67081ffa50635449b1728eabcd22fd1de4fb179691e5ddb0c1ffbbb9ef65db83"
SOURCE_REVISION = "f045872a46329d0536bb0a7a1df8dc1148c2e6fa"
SOURCE_HASHES = {
    "python/bhsr/bhsr.py": "f100e35155d08f6c0c451f23e82a12775c48b787964cfe738b80187d2be1fdf5",
    "python/bhsr/kerr_bh.py": "2d4a923c33df9ea8cd67276035968e156db3221126f49bbdea80d69443e23f0c",
    "python/bhsr/constants.py": "d89b2dbfc60ea4131686b43fa16beb1b139404825ae8c797537dd951b2227be6",
}
EXPECTED_MPMATH_VERSION = "1.4.1"
EXPECTED_MPMATH_WHEEL_SHA256 = (
    "dc4f0ea2304480d4a9a48a94c1020571558ade522b44a6912efac63a586e140f"
)
EXPECTED_MPMATH_MANIFEST_SHA256 = (
    "35d43cbf0cbded9ec9433dcfd439557c7df5bb5cf896b3595df07b6e9b1201c8"
)
EXPECTED_PYTHON_SHA256 = (
    "bd6306515305e7505d98dab49007f0196607878b0e4bf9d1f762be2a58804862"
)
MPMATH_OVERLAY_ENV = "CYAX252_MPMATH_OVERLAY"
PRECISION_BITS = 402
DATA_RELATIVE_PATH = "data/samples/M33_X-7_samples.dat"
EXPECTED_SAMPLE_ROWS = 1838
SELECTION_CUTOFF = Fraction(1, 50)

_DECIMAL_TOKEN = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z"
)


class Step2aError(Exception):
    """A fail-closed input, identity, or numerical error."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        stage: str = "preflight",
        argument: str | None = None,
        sign_category: str | None = None,
        completed_fields: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.stage = stage
        self.argument = argument
        self.sign_category = sign_category
        self.completed_fields = dict(completed_fields or {})


class _SignalTermination(BaseException):
    def __init__(self, signum: int) -> None:
        super().__init__(f"received signal {signum}")
        self.signum = signum


@dataclass(frozen=True)
class SampleRow:
    row_id: int
    mass_msun: Fraction
    spin: Fraction


@dataclass(frozen=True)
class MuPoint:
    """A mass point represented by its exact positive mu^25 key."""

    mu25_ev25: Fraction
    origins: tuple[str, ...]


@dataclass(frozen=True)
class SelectedPair:
    mu_point: MuPoint
    row: SampleRow


@dataclass(frozen=True)
class Runtime:
    module: Any
    ctx: Any
    version: str
    backend: str
    overlay_manifest_sha256: str
    verified_overlay_file_count: int
    interpreter_path: str
    interpreter_sha256: str
    test_only: bool = False


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file_identity(path: Path, expected_sha256: str, label: str) -> bytes:
    """Read once, verify the digest, and return those same verified bytes."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise Step2aError(
            "INPUT_UNAVAILABLE", f"{label} could not be read", stage="preflight"
        ) from exc
    observed = sha256_bytes(data)
    if observed != expected_sha256:
        raise Step2aError(
            "IDENTITY_MISMATCH",
            f"{label} SHA-256 mismatch",
            stage="preflight",
        )
    return data


def decimal_fraction(token: str, *, label: str = "value") -> Fraction:
    if not _DECIMAL_TOKEN.fullmatch(token):
        raise Step2aError(
            "INVALID_DECIMAL",
            f"{label} is not a finite decimal token",
            stage="preflight",
        )
    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise Step2aError(
            "INVALID_DECIMAL",
            f"{label} is not a finite decimal token",
            stage="preflight",
        ) from exc
    if not value.is_finite():
        raise Step2aError(
            "INVALID_DECIMAL",
            f"{label} is not finite",
            stage="preflight",
        )
    return Fraction(value)


def parse_sample_bytes(data: bytes) -> tuple[SampleRow, ...]:
    """Parse ASCII mass/spin rows, retaining exact decimals and duplicate rows."""
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise Step2aError(
            "NON_ASCII_INPUT", "sample file is not ASCII", stage="preflight"
        ) from exc

    rows: list[SampleRow] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or line.lstrip().startswith("#"):
            continue
        tokens = stripped.split()
        if len(tokens) != 2:
            raise Step2aError(
                "INVALID_ROW",
                f"data line {line_number} must contain exactly two tokens",
                stage="preflight",
            )
        mass = decimal_fraction(tokens[0], label=f"mass on line {line_number}")
        spin = decimal_fraction(tokens[1], label=f"spin on line {line_number}")
        if mass <= 0:
            raise Step2aError(
                "INVALID_MASS",
                f"mass on line {line_number} must be positive",
                stage="preflight",
            )
        if spin < 0 or spin >= 1:
            raise Step2aError(
                "INVALID_SPIN",
                f"spin on line {line_number} must satisfy 0 <= a* < 1",
                stage="preflight",
            )
        rows.append(SampleRow(len(rows) + 1, mass, spin))
    if not rows:
        raise Step2aError(
            "EMPTY_SAMPLE", "sample contains no data rows", stage="preflight"
        )
    return tuple(rows)


def c13_g_ev_inverse_per_msun() -> Fraction:
    """Return the exact C13 G literal binding in step2a-inputs-v2."""
    msol_kg = Fraction(Decimal("1.99841e30"))
    ev_per_kg = Fraction(Decimal("1.782622e-36"))
    planck_mass_ev = 10**9 * Fraction(Decimal("1.220890e19"))
    return (msol_kg / ev_per_kg) / (planck_mass_ev * planck_mass_ev)


def _power_of_ten(exponent: int) -> Fraction:
    if exponent >= 0:
        return Fraction(10**exponent, 1)
    return Fraction(1, 10 ** (-exponent))


def _merge_mu_points(entries: Iterable[tuple[Fraction, str]]) -> tuple[MuPoint, ...]:
    merged: dict[Fraction, set[str]] = {}
    for key, origin in entries:
        if key <= 0:
            raise Step2aError(
                "INVALID_MU_KEY", "mu^25 keys must be positive", stage="preflight"
            )
        merged.setdefault(key, set()).add(origin)
    return tuple(
        MuPoint(key, tuple(sorted(origins))) for key, origins in sorted(merged.items())
    )


def build_mu_points(rows: Sequence[SampleRow]) -> tuple[MuPoint, ...]:
    """Build the frozen sorted union using only exact rational coordinates."""
    if not rows:
        raise Step2aError(
            "EMPTY_SAMPLE", "cannot build mu points without sample rows"
        )
    entries: list[tuple[Fraction, str]] = []
    for j in range(101):
        entries.append((_power_of_ten(j - 350), f"grid:j={j}"))

    replay_mu = Fraction(Decimal("2.7e-13"))
    entries.append((replay_mu**25, "replay:mu=2.7e-13-eV"))

    masses = sorted(row.mass_msun for row in rows)
    middle_left = masses[(len(masses) - 1) // 2]
    middle_right = masses[len(masses) // 2]
    median = (middle_left + middle_right) / 2
    references = {
        "min": masses[0],
        "median": median,
        "max": masses[-1],
    }
    g = c13_g_ev_inverse_per_msun()
    for s0_text, s0 in (("0.05", Fraction(1, 20)),
                         ("0.06", Fraction(3, 50)),
                         ("0.07", Fraction(7, 100))):
        for reference_name, mass in references.items():
            mu = s0 / (g * mass)
            entries.append(
                (mu**25, f"seam:s0={s0_text}:mass_ref={reference_name}")
            )
    return _merge_mu_points(entries)


def select_pairs(
    rows: Sequence[SampleRow],
    mu_points: Sequence[MuPoint],
    *,
    g: Fraction | None = None,
) -> tuple[SelectedPair, ...]:
    """Apply the strict exact alpha < 1/50 predicate; preserve row duplicates."""
    g_value = c13_g_ev_inverse_per_msun() if g is None else g
    cutoff25 = SELECTION_CUTOFF**25
    row_gm25 = {
        row.row_id: (g_value * row.mass_msun) ** 25 for row in rows
    }
    selected: list[SelectedPair] = []
    for point in sorted(mu_points, key=lambda item: item.mu25_ev25):
        for row in sorted(rows, key=lambda item: item.row_id):
            if row_gm25[row.row_id] * point.mu25_ev25 < cutoff25:
                selected.append(SelectedPair(point, row))
    return tuple(selected)


def require_alpha_low(alpha_low: Fraction) -> None:
    if SELECTION_CUTOFF != Fraction(1, 50) or alpha_low != SELECTION_CUTOFF:
        raise Step2aError(
            "ALPHA_LOW_MISMATCH",
            "alpha_low must equal the frozen strict-selection cutoff 1/50",
            stage="preflight",
        )


def verify_mpmath_overlay(overlay_dir: Path | str) -> tuple[Path, int]:
    """Verify the pinned read-only overlay before it can enter the import path."""
    try:
        overlay = Path(overlay_dir).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise Step2aError(
            "RUNTIME_DEPENDENCY_MISSING",
            "the pinned mpmath overlay is unavailable",
            stage="preflight",
        ) from exc
    if not overlay.is_dir() or overlay.name != "mpmath-1.4.1":
        raise Step2aError(
            "RUNTIME_OVERLAY_INVALID",
            "the pinned mpmath overlay directory is invalid",
            stage="preflight",
        )

    manifest_path = overlay.parent.parent / "dependency-manifest.json"
    manifest_bytes = verify_file_identity(
        manifest_path,
        EXPECTED_MPMATH_MANIFEST_SHA256,
        "pinned mpmath dependency manifest",
    )
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Step2aError(
            "RUNTIME_MANIFEST_INVALID",
            "the pinned mpmath dependency manifest is invalid JSON",
            stage="preflight",
        ) from exc

    wheel = manifest.get("wheel") if isinstance(manifest, dict) else None
    records = manifest.get("files") if isinstance(manifest, dict) else None
    if (
        not isinstance(manifest, dict)
        or manifest.get("version") != EXPECTED_MPMATH_VERSION
        or not isinstance(wheel, dict)
        or wheel.get("sha256") != EXPECTED_MPMATH_WHEEL_SHA256
        or not isinstance(records, list)
        or len(records) != 100
    ):
        raise Step2aError(
            "RUNTIME_MANIFEST_INVALID",
            "the pinned mpmath manifest does not match the frozen runtime",
            stage="preflight",
        )

    seen: set[Path] = set()
    for record in records:
        if not isinstance(record, dict):
            raise Step2aError(
                "RUNTIME_MANIFEST_INVALID",
                "the pinned mpmath manifest contains an invalid file record",
                stage="preflight",
            )
        source_path = record.get("path")
        if not isinstance(source_path, str):
            raise Step2aError(
                "RUNTIME_MANIFEST_INVALID",
                "the pinned mpmath manifest contains an invalid file path",
                stage="preflight",
            )
        parts = Path(source_path).parts
        if parts.count(overlay.name) != 1:
            raise Step2aError(
                "RUNTIME_MANIFEST_INVALID",
                "the pinned mpmath manifest contains an unbound file path",
                stage="preflight",
            )
        anchor = parts.index(overlay.name)
        relative_parts = parts[anchor + 1 :]
        if not relative_parts or any(part in {"", ".", ".."} for part in relative_parts):
            raise Step2aError(
                "RUNTIME_MANIFEST_INVALID",
                "the pinned mpmath manifest contains an unsafe file path",
                stage="preflight",
            )
        relative_path = Path(*relative_parts)
        if relative_path in seen:
            raise Step2aError(
                "RUNTIME_MANIFEST_INVALID",
                "the pinned mpmath manifest contains a duplicate file path",
                stage="preflight",
            )
        seen.add(relative_path)
        try:
            path = (overlay / relative_path).resolve(strict=True)
            path.relative_to(overlay)
            data = path.read_bytes()
        except (OSError, RuntimeError, ValueError) as exc:
            raise Step2aError(
                "RUNTIME_OVERLAY_INCOMPLETE",
                "a pinned mpmath overlay file is missing or escapes the overlay",
                stage="preflight",
            ) from exc
        expected_bytes = record.get("bytes")
        expected_sha256 = record.get("sha256")
        if (
            not isinstance(expected_bytes, int)
            or isinstance(expected_bytes, bool)
            or not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or len(data) != expected_bytes
            or sha256_bytes(data) != expected_sha256
        ):
            raise Step2aError(
                "RUNTIME_OVERLAY_MISMATCH",
                "a pinned mpmath overlay file failed its manifest check",
                stage="preflight",
            )
    actual_files: set[Path] = set()
    for path in overlay.rglob("*"):
        relative_path = path.relative_to(overlay)
        if path.is_symlink():
            raise Step2aError(
                "RUNTIME_OVERLAY_UNLISTED_FILE",
                "the mpmath overlay contains a symlink not covered by the manifest",
                stage="preflight",
            )
        if path.is_file():
            actual_files.add(relative_path)
    if actual_files != seen:
        raise Step2aError(
            "RUNTIME_OVERLAY_UNLISTED_FILE",
            "the mpmath overlay contains files not covered by the manifest",
            stage="preflight",
        )
    return overlay, len(seen)


def load_production_runtime(overlay_dir: Path | str | None = None) -> Runtime:
    """Verify and load only the pinned overlay with a local 402-bit context."""
    if sys.flags.isolated != 1 or sys.flags.dont_write_bytecode != 1:
        raise Step2aError(
            "RUNTIME_FLAGS_MISMATCH",
            "the pinned runtime requires Python -I -B",
            stage="preflight",
        )
    if platform.python_implementation() != "CPython" or sys.version_info[:2] != (
        3,
        13,
    ):
        raise Step2aError(
            "RUNTIME_INTERPRETER_MISMATCH",
            "the pinned runtime requires an existing CPython 3.13 interpreter",
            stage="preflight",
        )
    configured_overlay = overlay_dir or os.environ.get(MPMATH_OVERLAY_ENV)
    if not configured_overlay:
        raise Step2aError(
            "RUNTIME_DEPENDENCY_MISSING",
            f"set {MPMATH_OVERLAY_ENV} to the provisioned mpmath overlay",
            stage="preflight",
        )
    overlay, verified_file_count = verify_mpmath_overlay(configured_overlay)

    os.environ["MPMATH_NOGMPY"] = "1"
    try:
        loaded = sys.modules.get("mpmath")
        if loaded is not None:
            loaded_path = Path(getattr(loaded, "__file__", "")).resolve()
            loaded_path.relative_to(overlay)
            mpmath = loaded
        else:
            sys.path.insert(0, str(overlay))
            mpmath = importlib.import_module("mpmath")
    except ImportError as exc:
        raise Step2aError(
            "RUNTIME_DEPENDENCY_MISSING",
            "the verified mpmath overlay could not be imported",
            stage="preflight",
        ) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise Step2aError(
            "RUNTIME_MODULE_PRELOADED",
            "a different mpmath module was imported before overlay verification",
            stage="preflight",
        ) from exc

    try:
        module_path = Path(mpmath.__file__).resolve(strict=True)
        module_path.relative_to(overlay)
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        raise Step2aError(
            "RUNTIME_OVERLAY_MISMATCH",
            "mpmath was not loaded from the verified overlay",
            stage="preflight",
        ) from exc

    version = str(mpmath.__version__)
    backend = str(mpmath.libmp.BACKEND)
    if version != EXPECTED_MPMATH_VERSION:
        raise Step2aError(
            "RUNTIME_VERSION_MISMATCH",
            "mpmath version does not match the frozen specification",
            stage="preflight",
        )
    if backend != "python":
        raise Step2aError(
            "RUNTIME_BACKEND_MISMATCH",
            "mpmath must use its pure Python backend",
            stage="preflight",
        )
    ctx = mpmath.mp.clone()
    ctx.prec = PRECISION_BITS
    interpreter = Path(sys.executable).resolve(strict=True)
    interpreter_sha256 = sha256_file(interpreter)
    if interpreter_sha256 != EXPECTED_PYTHON_SHA256:
        raise Step2aError(
            "RUNTIME_INTERPRETER_SHA_MISMATCH",
            "the CPython interpreter does not match the frozen runtime identity",
            stage="preflight",
        )
    return Runtime(
        mpmath,
        ctx,
        version,
        backend,
        EXPECTED_MPMATH_MANIFEST_SHA256,
        verified_file_count,
        str(interpreter),
        interpreter_sha256,
    )


def fraction_mpf(ctx: Any, value: Fraction) -> Any:
    """Convert an exact rational by integer numerator/denominator division."""
    return ctx.mpf(value.numerator) / ctx.mpf(value.denominator)


def mu_from_mu25(ctx: Any, mu25_ev25: Fraction) -> Any:
    if mu25_ev25 <= 0:
        raise Step2aError(
            "INVALID_MU_KEY", "mu^25 key must be positive", stage="preflight"
        )
    key = fraction_mpf(ctx, mu25_ev25)
    return ctx.root(key, 25)


def _require_finite(ctx: Any, value: Any, argument: str, field: str) -> None:
    try:
        finite = bool(ctx.isfinite(value))
    except (TypeError, ValueError):
        finite = False
    if not finite:
        raise Step2aError(
            "NONFINITE_VALUE",
            f"{field} is not finite",
            stage="entry",
            argument=argument,
            sign_category="NONFINITE",
        )


def _nlo_imaginary_frequency(
    ctx: Any,
    *,
    mu: Any,
    mass_msun: Fraction,
    spin: Fraction,
    argument: str,
    alpha_override: Fraction | None = None,
) -> tuple[Any, Any, Any]:
    """Transcribe the bound 211 Eq. 16, 18, 19, and 22-25 operations."""
    gm = c13_g_ev_inverse_per_msun() * mass_msun
    rg = fraction_mpf(ctx, gm)
    astar = fraction_mpf(ctx, spin)
    alpha = fraction_mpf(ctx, alpha_override) if alpha_override is not None else rg * mu
    alpha2 = alpha * alpha
    nbar = 2
    l = 1
    m = 1

    binding = ctx.mpf(2) * alpha2 / (
        nbar**2
        + ctx.mpf(4) * alpha2
        + nbar * ctx.sqrt(nbar**2 + ctx.mpf(8) * alpha2)
    )
    omega0 = mu * ctx.sqrt(1 - binding)
    omega0_2 = omega0 * omega0
    mu2 = mu * mu
    kappa2 = mu2 * binding
    omega1_denominator = 1 + (
        ctx.mpf(4) * alpha2 * (2 * omega0_2 / mu2 - 1) / nbar**2
    )
    omega1 = kappa2 / (nbar * omega0 * omega1_denominator)

    eps = -ctx.mpf(8) * alpha2 / (2 * l + 1)
    lp = l + eps
    if lp < 0:
        raise Step2aError(
            "INVALID_L_PRIME",
            "l' is negative outside the bound formula domain",
            stage="entry",
        )
    x_squared = Fraction(1) - spin * spin
    x = ctx.sqrt(fraction_mpf(ctx, x_squared))
    r_plus = rg * (1 + x)
    p = -(ctx.mpf(1) / 2) * (m * astar - 2 * r_plus * omega0) / x
    q = 4 * omega0 * p * rg - 2 * (3 - x) * alpha2
    s = ctx.sqrt(ctx.mpc(q - p * p))

    # Eq. 23 gamma product, in the operation order of the bound source.
    g1 = ctx.gamma(2 * lp + 1)
    g2 = ctx.gamma(2 * lp + 2)
    g2n = ctx.gamma(2 * lp + 1 + nbar - l)
    gpmeps = ctx.gamma(1 + 2 * eps) * ctx.gamma(1 - 2 * eps)
    x1 = lp + 1 + ctx.mpc(0, p)
    gabs = abs(ctx.gamma(x1 + s) * ctx.gamma(x1 - s))
    gmix = ctx.gamma(1 - ctx.mpc(0, p) - eps + s)
    gmix *= ctx.gamma(1 - ctx.mpc(0, p) - eps - s)
    gmix *= ctx.gamma(1 + ctx.mpc(0, p) + eps + s)
    gmix *= ctx.gamma(1 + ctx.mpc(0, p) + eps - s)
    numerator = (
        g2n
        * gpmeps
        * gabs
        * gabs
        * ctx.power(2, 4 * lp + 2)
    )
    denominator = (
        math.factorial(nbar - l - 1)
        * g1
        * g1
        * g2
        * g2
        * gmix
    )
    gamma_terms = numerator / denominator

    kappa_b_term = ctx.power(
        rg * rg * x * x * kappa2, lp + ctx.mpf(1) / 2
    )
    prefactor = (ctx.mpf(1) / 2) * (
        q / eps - eps - ctx.mpc(0, 2 * p)
    )
    delta1 = prefactor * kappa_b_term * gamma_terms
    omega = omega0 + (eps + delta1) * omega1

    for field, value in (
        ("alpha", alpha),
        ("omega0", omega0),
        ("omega1", omega1),
        ("delta1", delta1),
        ("omega", omega),
    ):
        _require_finite(ctx, value, argument, field)
    return omega.imag, alpha, omega0


def production_carrier(ctx: Any, *, mu: Any, alpha: Any, spin: Fraction) -> Any:
    astar = fraction_mpf(ctx, spin)
    return astar * mu * ctx.power(alpha, 8) / 48


def checked_ratio(
    ctx: Any,
    *,
    w_nlo: Any,
    w_lo: Any,
    argument: str,
    completed_fields: Mapping[str, Any] | None = None,
) -> Any:
    _require_finite(ctx, w_lo, argument, "W_LO")
    if w_lo <= 0:
        raise Step2aError(
            "NONPOSITIVE_W_LO",
            "W_LO must be positive before division",
            stage="entry",
            argument=argument,
            sign_category="ZERO" if w_lo == 0 else "NEGATIVE",
            completed_fields=completed_fields,
        )
    _require_finite(ctx, w_nlo, argument, "W_NLO")
    if w_nlo <= 0:
        raise Step2aError(
            "NONPOSITIVE_W_NLO",
            "W_NLO must be positive before division",
            stage="entry",
            argument=argument,
            sign_category="ZERO" if w_nlo == 0 else "NEGATIVE",
            completed_fields=completed_fields,
        )
    ratio = w_nlo / w_lo
    _require_finite(ctx, ratio, argument, "ratio")
    return ratio


def ratio_at(
    runtime: Runtime,
    *,
    mu: Any,
    row: SampleRow,
    argument: str,
    alpha_override: Fraction | None = None,
) -> tuple[Any, Any]:
    ctx = runtime.ctx
    try:
        w_nlo, alpha, _omega0 = _nlo_imaginary_frequency(
            ctx,
            mu=mu,
            mass_msun=row.mass_msun,
            spin=row.spin,
            argument=argument,
            alpha_override=alpha_override,
        )
        w_lo = production_carrier(ctx, mu=mu, alpha=alpha, spin=row.spin)
        return checked_ratio(
            ctx, w_nlo=w_nlo, w_lo=w_lo, argument=argument
        ), alpha
    except Step2aError as exc:
        if exc.argument is None:
            exc.argument = argument
        raise
    except Exception as exc:
        raise Step2aError(
            "ARITHMETIC_OR_GAMMA_FAILURE",
            "S-Z ratio calculation failed",
            stage="entry",
            argument=argument,
            sign_category="UNAVAILABLE",
        ) from exc


def mpf_binary(value: Any) -> dict[str, Any]:
    """Encode the exact stored mpf value as signed integer significand * 2^exp."""
    sign, mantissa, exponent, _bit_count = value._mpf_
    signed_mantissa = -int(mantissa) if sign else int(mantissa)
    exponent = int(exponent)
    if signed_mantissa == 0:
        return {"significand": "0", "exponent2": 0}
    while signed_mantissa % 2 == 0:
        signed_mantissa //= 2
        exponent += 1
    return {
        "significand": str(signed_mantissa),
        "exponent2": exponent,
    }


def fraction_json(value: Fraction) -> dict[str, str]:
    return {
        "numerator": str(value.numerator),
        "denominator": str(value.denominator),
    }


def _pair_identity(pair: SelectedPair) -> dict[str, Any]:
    key = pair.mu_point.mu25_ev25
    return {
        "mu_id": {
            "mu25_eV25": fraction_json(key),
            "origins": list(pair.mu_point.origins),
        },
        "row_id": pair.row.row_id,
        "a_star": fraction_json(pair.row.spin),
    }


def evaluate_pair(
    runtime: Runtime,
    pair: SelectedPair,
    *,
    alpha_low: Fraction,
) -> dict[str, Any]:
    ctx = runtime.ctx
    identity = _pair_identity(pair)
    require_alpha_low(alpha_low)
    gm = c13_g_ev_inverse_per_msun() * pair.row.mass_msun
    mu = mu_from_mu25(ctx, pair.mu_point.mu25_ev25)
    try:
        ratio_interior, alpha_interior = ratio_at(
            runtime,
            mu=mu,
            row=pair.row,
            argument="interior",
        )
        completed = {
            "alpha": mpf_binary(alpha_interior),
            "ratio_at_alpha": mpf_binary(ratio_interior),
        }
        mu_low = fraction_mpf(ctx, alpha_low / gm)
        ratio_low, alpha_boundary = ratio_at(
            runtime,
            mu=mu_low,
            row=pair.row,
            argument="boundary",
            alpha_override=alpha_low,
        )
        w = abs(ratio_interior - ratio_low)
        _require_finite(ctx, w, "boundary", "w")
        return {
            **identity,
            "alpha": mpf_binary(alpha_interior),
            "alpha_low": fraction_json(alpha_low),
            "alpha_boundary_used": mpf_binary(alpha_boundary),
            "ratio_at_alpha": mpf_binary(ratio_interior),
            "ratio_at_alpha_low": mpf_binary(ratio_low),
            "w": mpf_binary(w),
            "status": "COMPLETE",
        }
    except Step2aError as exc:
        exc.completed_fields = {
            **exc.completed_fields,
            **(locals().get("completed", {})),
        }
        exc.pair_identity = identity  # type: ignore[attr-defined]
        raise


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def selection_sha256(pairs: Sequence[SelectedPair]) -> str:
    entries = []
    for pair in pairs:
        entries.append(
            {
                "mu25_eV25": fraction_json(pair.mu_point.mu25_ev25),
                "origins": list(pair.mu_point.origins),
                "row_id": pair.row.row_id,
            }
        )
    return sha256_bytes(canonical_json_bytes(entries))


def platform_identity() -> dict[str, str]:
    uname = os.uname()
    mac_version, mac_release, mac_machine = platform.mac_ver()
    return {
        "system": uname.sysname,
        "release": uname.release,
        "machine": uname.machine,
        "mac_version": mac_version,
        "mac_release": mac_release,
        "mac_machine": mac_machine,
    }


def runtime_record(runtime: Runtime) -> dict[str, Any]:
    return {
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "python_executable": runtime.interpreter_path,
        "python_executable_sha256": runtime.interpreter_sha256,
        "platform": platform_identity(),
        "mpmath_version": runtime.version,
        "gamma_provider": "mpmath.ctx.gamma",
        "mpmath_backend": runtime.backend,
        "precision_bits": runtime.ctx.prec,
        "expected_mpmath_wheel_sha256": EXPECTED_MPMATH_WHEEL_SHA256,
        "mpmath_manifest_sha256": runtime.overlay_manifest_sha256,
        "mpmath_verified_overlay_file_count": runtime.verified_overlay_file_count,
        "synthetic_test_runtime_override": runtime.test_only,
    }


def source_record() -> dict[str, Any]:
    return {
        "paper_sha256": PAPER_SHA256,
        "source_revision": SOURCE_REVISION,
        "source_sha256": SOURCE_HASHES,
        "C13_G_eV_inverse_per_Msun": fraction_json(
            c13_g_ev_inverse_per_msun()
        ),
    }


def _technical_record(pair: SelectedPair, exc: Step2aError) -> dict[str, Any]:
    identity = getattr(exc, "pair_identity", _pair_identity(pair))
    completed_fields = dict(exc.completed_fields)
    result_fields = {
        "alpha",
        "alpha_boundary_used",
        "ratio_at_alpha",
        "ratio_at_alpha_low",
        "w",
    }
    return {
        **identity,
        "argument": exc.argument or "unavailable",
        "sign_category": exc.sign_category or "UNAVAILABLE",
        "termination_cause": exc.category,
        "completed_fields": completed_fields,
        "unavailable_fields": sorted(result_fields - completed_fields.keys()),
        "status": "FAILED",
    }


def _validate_output_location(output_dir: Path, run_id: str) -> None:
    if (
        not run_id
        or output_dir.name != run_id
        or output_dir.parent.name != "w-run"
    ):
        raise Step2aError(
            "OUTPUT_PATH_MISMATCH",
            "output_dir must be w-run/<run_id>",
            stage="preflight",
        )
    if output_dir.exists():
        raise Step2aError(
            "OUTPUT_DIR_EXISTS",
            "the run output directory already exists",
            stage="preflight",
        )


def _interruption_exit_status(exc: BaseException) -> int:
    if isinstance(exc, _SignalTermination):
        return 128 + exc.signum
    if isinstance(exc, KeyboardInterrupt):
        return 130
    if isinstance(exc, SystemExit):
        if isinstance(exc.code, int):
            return exc.code
        return 0 if exc.code is None else 1
    return 2


def _write_interrupted_run_record(
    output_dir: Path,
    *,
    run_metadata: Mapping[str, Any],
    input_metadata: Mapping[str, Any],
    pairs: Sequence[SelectedPair],
    completed_count: int,
    started_utc: str,
    exc: BaseException,
    runtime: Runtime | None,
) -> None:
    manifest_path = output_dir / "run-record.json"
    if manifest_path.exists():
        return
    results_path = output_dir / "w-results.jsonl"
    prefix = results_path.read_bytes() if results_path.exists() else b""
    unavailable = []
    if runtime is None:
        unavailable.extend(("runtime", "precision_bits"))
    for field in ("sample_sha256", "executable_sha256"):
        if field not in input_metadata:
            unavailable.append(field)
    record = {
        "schema": "cyax-0252-step2a-w-run-v2",
        "run_id": run_metadata.get("run_id"),
        "grant_sha256": run_metadata.get("grant_sha256"),
        "review_sha256": run_metadata.get("review_sha256"),
        "status": "INTERRUPTED",
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "exit_status": _interruption_exit_status(exc),
        "interruption": {
            "type": type(exc).__name__,
            "termination_cause": str(getattr(exc, "signum", "UNAVAILABLE")),
        },
        "runtime": runtime_record(runtime) if runtime is not None else None,
        "sources": source_record(),
        "precision_bits": runtime.ctx.prec if runtime is not None else None,
        "specification_sha256": SPEC_SHA256,
        "sample_sha256": input_metadata.get("sample_sha256"),
        "executable_sha256": input_metadata.get("executable_sha256"),
        "selected_count": len(pairs),
        "completed_count": completed_count,
        "prefix_record_count": prefix.count(b"\n"),
        "selection_sha256": selection_sha256(pairs) if pairs else None,
        "output_file": "w-results.jsonl",
        "prefix_sha256": sha256_bytes(prefix),
        "input_metadata": dict(input_metadata),
        "unavailable_fields": unavailable,
    }
    with manifest_path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True, indent=2))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def execute_pairs(
    pairs: Sequence[SelectedPair],
    *,
    runtime: Runtime,
    alpha_low: Fraction,
    output_dir: Path,
    run_metadata: Mapping[str, Any],
    input_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute a fixed pair sequence, stopping and recording the first failure."""
    run_id = run_metadata.get("run_id")
    if not isinstance(run_id, str):
        raise Step2aError(
            "INVALID_RUN_ID", "run_id must be a string", stage="preflight"
        )
    require_alpha_low(alpha_low)
    _validate_output_location(output_dir, run_id)
    if not pairs:
        raise Step2aError(
            "EMPTY_SELECTION", "the fixed pair list is empty", stage="preflight"
        )
    started_utc = utc_now()
    output_dir.mkdir(parents=False, exist_ok=False)
    results_path = output_dir / "w-results.jsonl"
    manifest_path = output_dir / "run-record.json"
    completed_count = 0
    failed = False

    try:
        with results_path.open("x", encoding="ascii", newline="\n") as stream:
            for pair in pairs:
                try:
                    result = evaluate_pair(runtime, pair, alpha_low=alpha_low)
                except Step2aError as exc:
                    result = _technical_record(pair, exc)
                    failed = True
                stream.write(
                    json.dumps(result, sort_keys=True, separators=(",", ":"))
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
                if failed:
                    break
                completed_count += 1

        finished_utc = utc_now()
        output_sha = sha256_file(results_path)
        run_record = {
            "schema": "cyax-0252-step2a-w-run-v2",
            "run_id": run_id,
            "grant_sha256": run_metadata.get("grant_sha256"),
            "review_sha256": run_metadata.get("review_sha256"),
            "status": "PARTIAL" if failed else "COMPLETE",
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "exit_status": 2 if failed else 0,
            "precision_bits": runtime.ctx.prec,
            "runtime": runtime_record(runtime),
            "sources": source_record(),
            "specification_sha256": SPEC_SHA256,
            "sample_sha256": input_metadata.get("sample_sha256"),
            "executable_sha256": input_metadata.get("executable_sha256"),
            "selected_count": len(pairs),
            "completed_count": completed_count,
            "selection_sha256": selection_sha256(pairs),
            "output_file": "w-results.jsonl",
            "output_sha256": output_sha,
            "input_metadata": dict(input_metadata),
            "unavailable_fields": [],
        }
        with manifest_path.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(json.dumps(run_record, sort_keys=True, indent=2))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return run_record
    except BaseException as exc:
        _write_interrupted_run_record(
            output_dir,
            run_metadata=run_metadata,
            input_metadata=input_metadata,
            pairs=pairs,
            completed_count=completed_count,
            started_utc=started_utc,
            exc=exc,
            runtime=runtime,
        )
        raise


def _preentry_record(
    output_dir: Path,
    exc: Step2aError,
    metadata: Mapping[str, Any],
    *,
    started_utc: str,
    runtime: Runtime | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    unavailable = [
        "selected_count",
        "completed_count",
        "selection_sha256",
        "output_sha256",
    ]
    for field in ("sample_sha256", "executable_sha256"):
        if field not in metadata:
            unavailable.append(field)
    if runtime is None:
        unavailable.extend(("runtime", "precision_bits"))
    record = {
        "schema": "cyax-0252-step2a-w-run-v2",
        "status": "PREENTRY_FAILED",
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "exit_status": 2,
        "failure": {
            "stage": exc.stage,
            "termination_cause": exc.category,
            "message": str(exc),
        },
        "input_metadata": dict(metadata),
        "runtime": runtime_record(runtime) if runtime is not None else None,
        "sources": source_record(),
        "precision_bits": runtime.ctx.prec if runtime is not None else None,
        "unavailable_fields": unavailable,
    }
    with (output_dir / "run-record.json").open(
        "x", encoding="ascii", newline="\n"
    ) as stream:
        stream.write(json.dumps(record, sort_keys=True, indent=2))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _valid_sha256(text: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", text))


def _hash_argument(path_text: str, expected: str, label: str) -> tuple[bytes, str]:
    if not _valid_sha256(expected):
        raise Step2aError(
            "INVALID_IDENTITY_RECORD",
            f"{label} expected SHA-256 must contain 64 lowercase hex digits",
            stage="preflight",
        )
    path = Path(path_text)
    data = verify_file_identity(path, expected, label)
    return data, expected


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute the authorized CYAX-0252 step 2a widening values."
    )
    parser.add_argument("--spec-file", required=True)
    parser.add_argument("--sample-file", required=True)
    parser.add_argument("--alpha-low", required=True)
    parser.add_argument("--grant-record", required=True)
    parser.add_argument("--grant-sha256", required=True)
    parser.add_argument("--review-record", required=True)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--mpmath-overlay",
        default=None,
        help=f"verified read-only mpmath overlay (or set {MPMATH_OVERLAY_ENV})",
    )
    return parser


def _sigterm_handler(signum: int, _frame: Any) -> None:
    raise _SignalTermination(signum)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    started_utc = utc_now()
    metadata: dict[str, Any] = {
        "run_id": args.run_id,
        "grant_sha256": args.grant_sha256,
        "review_sha256": args.review_sha256,
        "data_source_relative_path": DATA_RELATIVE_PATH,
        "executable_sha256": sha256_file(Path(__file__)),
    }
    output_location_valid = False
    signal_installed = False
    previous_sigterm_handler: Any = None
    runtime: Runtime | None = None
    pairs: Sequence[SelectedPair] = ()
    try:
        _validate_output_location(output_dir, args.run_id)
        output_location_valid = True
        alpha_low = decimal_fraction(args.alpha_low, label="alpha_low")
        metadata["alpha_low"] = fraction_json(alpha_low)
        require_alpha_low(alpha_low)
        previous_sigterm_handler = signal.signal(signal.SIGTERM, _sigterm_handler)
        signal_installed = True

        runtime = load_production_runtime(args.mpmath_overlay)
        _spec_bytes, spec_sha = _hash_argument(
            args.spec_file, SPEC_SHA256, "frozen step2a specification"
        )
        metadata["specification_sha256"] = spec_sha
        _grant_bytes, grant_sha = _hash_argument(
            args.grant_record, args.grant_sha256, "Owner w grant record"
        )
        metadata["grant_sha256"] = grant_sha
        _review_bytes, review_sha = _hash_argument(
            args.review_record, args.review_sha256, "independent code review"
        )
        metadata["review_sha256"] = review_sha
        sample_bytes, sample_sha = _hash_argument(
            args.sample_file, SAMPLE_SHA256, "public M33 sample"
        )
        metadata["sample_sha256"] = sample_sha
        rows = parse_sample_bytes(sample_bytes)
        if len(rows) != EXPECTED_SAMPLE_ROWS:
            raise Step2aError(
                "SAMPLE_ROW_COUNT_MISMATCH",
                "the hash-bound public sample does not contain 1,838 data rows",
                stage="preflight",
            )
        mu_points = build_mu_points(rows)
        pairs = select_pairs(rows, mu_points)
        metadata.update(
            {
                "specification_sha256": spec_sha,
                "sample_sha256": sample_sha,
                "grant_sha256": grant_sha,
                "review_sha256": review_sha,
                "input_row_count": len(rows),
                "alpha_low": fraction_json(alpha_low),
            }
        )
        record = execute_pairs(
            pairs,
            runtime=runtime,
            alpha_low=alpha_low,
            output_dir=output_dir,
            run_metadata={
                "run_id": args.run_id,
                "grant_sha256": grant_sha,
                "review_sha256": review_sha,
            },
            input_metadata=metadata,
        )
        return int(record["exit_status"])
    except Step2aError as exc:
        if output_location_valid and not output_dir.exists():
            _preentry_record(
                output_dir,
                exc,
                metadata,
                started_utc=started_utc,
                runtime=runtime,
            )
        return 2
    except BaseException as exc:
        if output_location_valid and not (output_dir / "run-record.json").exists():
            output_dir.mkdir(parents=True, exist_ok=True)
            _write_interrupted_run_record(
                output_dir,
                run_metadata={
                    "run_id": args.run_id,
                    "grant_sha256": args.grant_sha256,
                    "review_sha256": args.review_sha256,
                },
                input_metadata=metadata,
                pairs=pairs,
                completed_count=0,
                started_utc=started_utc,
                exc=exc,
                runtime=runtime,
            )
        return _interruption_exit_status(exc)
    finally:
        if signal_installed:
            signal.signal(signal.SIGTERM, previous_sigterm_handler)


if __name__ == "__main__":
    raise SystemExit(main())
