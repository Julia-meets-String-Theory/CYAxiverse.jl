"""Shared paths and helpers for the relic-abundance stage (read-only with respect to every input).

All locations come from the run configuration written by 02_write_run_config.py. Its path is the environment variable
SHOROQ_RELIC_CONFIG (default: $WORK/relic/run_config.json). Nothing here is tied to a particular machine.
"""
import hashlib, json, os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SCHEMA = os.path.join(REPO, "configs", "relic_output_schema.json")          # methodology v1; v2 runs: schema_path(cfg)
GSTAR_TABLE = os.path.join(REPO, "data", "standardmodel2018.dat")


def config_path():
    p = os.environ.get("SHOROQ_RELIC_CONFIG")
    if p:
        return p
    work = os.environ.get("WORK")
    if not work:
        raise SystemExit("set SHOROQ_RELIC_CONFIG (or WORK) to locate the relic run configuration")
    return os.path.join(work, "relic", "run_config.json")


def methodology_version(cfg):
    """1 for a v1 run configuration (no methodology_version key), else the stated version (1 or 2)."""
    v = cfg.get("methodology_version", 1)
    if v not in (1, 2):
        raise SystemExit(f"run configuration: unsupported methodology_version {v!r} (this package implements 1 and 2)")
    return v


def schema_path(cfg=None):
    """Output schema of the run: configs/relic_output_schema.json (v1) or relic_output_schema_v2.json (v2, adds the column w_R)."""
    v = methodology_version(cfg if cfg is not None else load_config())
    return SCHEMA if v == 1 else os.path.join(REPO, "configs", "relic_output_schema_v2.json")


def scenario_w_R(cfg, scenario):
    """Constant pre-reheating equation of state of a scenario dict: 0.0 in v1 (fixed), the stated w_R in v2."""
    if methodology_version(cfg) == 1:
        return 0.0
    return float(scenario["w_R"])


# Kinetic normalization of the input spectra (CYAX-0232): a label that is read and passed on, never a factor that is applied.
# Same rule as engine/input/spectrum_convention.jl and CYAxiverse.read.f1_label.
KINETIC_KEYS = ("kinetic_normalization", "kinetic_normalization_inferred")
LEGACY_CONVENTION = "legacy_c_half"


def spectrum_convention(schema, label):
    """(kinetic_normalization, inferred) of a schema version and its label (None if absent); ValueError for every other pair."""
    if schema == "cyaxiverse-physical-spectrum-4" and label == "sugra_c1":
        return "sugra_c1", False
    if schema == "cyaxiverse-physical-spectrum-3" and label is None:
        return LEGACY_CONVENTION, True
    raise ValueError(f"unsupported schema_version {schema!r} with kinetic_normalization {label!r}; accepted: "
                     "cyaxiverse-physical-spectrum-4 labelled sugra_c1, or unlabelled cyaxiverse-physical-spectrum-3 (legacy_c_half)")


def stored_convention(f):
    """spectrum_convention of an open HDF5 spectrum file"""
    def get(k):
        p = f"spectrum/physical/metadata/{k}"
        v = f[p][()] if p in f else None
        return v.decode(errors="replace") if isinstance(v, bytes) else v
    return spectrum_convention(get("schema_version"), get("kinetic_normalization"))


def common_convention(found):
    """The one convention of {geometry_id: (kinetic_normalization, inferred)}; ValueError if the spectra of a run differ."""
    first = {}
    for g, c in found.items():
        first.setdefault(c, g)
    if len(first) != 1:
        raise ValueError("spectra of different kinetic normalizations cannot be combined in one run: " +
                         ", ".join(f"{c[0]} ({sum(x == c for x in found.values())} files, first {g})" for c, g in first.items()))
    return next(iter(first))


def output_schema(cfg):
    """Output schema of the run. Tables of labelled spectra have the two label columns; historical tables keep their frozen columns."""
    sch = json.load(open(schema_path(cfg)))
    if cfg["input"].get("kinetic_normalization", LEGACY_CONVENTION) != LEGACY_CONVENTION:
        extra = [{"name": KINETIC_KEYS[0], "type": "enum:sugra_c1", "null_when": "never"}, {"name": KINETIC_KEYS[1], "type": "bool", "null_when": "never"}]
        sch["tables"] = {t: cols + extra for t, cols in sch["tables"].items()}
    return sch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_config():
    return json.load(open(config_path()))


def canonical_modes():
    """Path of the A1 canonical mode table recorded in the run configuration."""
    return load_config()["input"]["canonical_mode_table"]


def dump_json(obj, path):
    """Deterministic JSON (sorted keys are NOT used: section order is meaningful); floats as shortest repr. Serialised in
    memory first (a non-finite value raises before anything is written) and renamed into place: never a truncated file."""
    text = json.dumps(obj, indent=1, ensure_ascii=True, allow_nan=False) + "\n"
    tmp = f"{path}.writing"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def read_table(path, table):
    """Read an output table with the column types of configs/relic_output_schema.json (not inferred): %.17g writes an
    integral float without a decimal point, so a column whose values are all integral would otherwise be read as int64
    (and e.g. 10 ** int64(-29) raises). NA cells become NaN in float columns."""
    import pandas as pd
    spec = json.load(open(schema_path()))["tables"][table]
    dt = {c["name"]: float for c in spec if c["type"] == "float"}
    T = pd.read_csv(path, dtype=dt, na_values=["NA"], keep_default_na=False, float_precision="round_trip")
    for c in spec:                             # booleans also when the table is empty (no value to infer from)
        if c["type"] == "bool" and T[c["name"]].dtype != bool:
            T[c["name"]] = T[c["name"]].astype(str).str.lower().eq("true")
    return T


def check_run_location(cfg, relic_dir):
    """Stop if this run configuration was written for another relic directory (WORK moved or copied): its absolute paths
    would silently point to the other directory's files."""
    want = os.path.realpath(cfg["run"]["production_output_dir"]); have = os.path.realpath(relic_dir)
    if want != have:
        raise SystemExit(f"run_config.json was written for {want}, but this relic directory is {have}: the WORK directory was moved or "
                         "copied; rerun the relic stage in the new location (outputs are not relocatable)")
