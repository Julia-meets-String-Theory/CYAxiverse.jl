"""External-researcher acceptance test: self-contained, no Shoroq data (fixtures built from tests/external_acceptance/data).

Each case reproduces a defect found by the 2026-10-30 acceptance tests or a documented contract, and states the required
behaviour. Engine stages run through the public drivers (engine/run_*.sh) exactly as a user runs them.
  genuine          two genuine non-Shoroq geometries, DOCUMENTED_EXTERNAL; relic + theta + first-principles recomputation
  genuine_verify   same with VERIFY (theta = 0 inertia scan; needs the producer toolchain, else SKIPPED); vacuum diagnostics
  zero_mixed       F1: a validated spectrum with 0 modes above H0 stays in every geometry table with Omega = 0
  zero_only        F1 + F6: only such geometries; theta reports NO_MATCH
  integer          F2: every log10 value integral
  nomatch          F6: no geometry can reach the TIGHT band; NO_MATCH, no representative angle, no division by zero
  noeligible       all-LATE and zero-mode geometries: EVALUATED_ZERO (Omega = 0) with distinct reasons, kept in theta
  populations      all four validity classes together: EVALUATED_POSITIVE / EVALUATED_ZERO in the primary theta population,
                   PARTIAL_VALIDITY only in the labelled sensitivity population, INFLATION_INVALID_ALL (Omega NA) in neither
  all_invalid      only an all-inflation-excluded geometry: relic stage completes, theta has an empty primary population
  boundary         F5: masses on the class thresholds (incl. 3H(T_eq) +-1 ulp)
  canonical_tamper F4: rows deleted from the canonical mode table after A1 must stop stage 4
  composer         F7/F14: unknown keys, case-colliding labels, boolean theta_max, malformed TIGHT window refused cleanly
  engine_only      F8: DOCUMENTED-only input runs without the CYAxiverse checkout and Julia 1.12
  relocation       F10: a moved or copied WORK is detected with a clear message
  invalid_inputs   F12/F13: contract violations refused with a named reason, no traceback, no truncated JSON
  repeat           byte-identical tables on a second run
Usage: SHOROQ_PATHS=paths.env python tests/test_external_acceptance.py WORK
       PR219_PRODUCER_FIXTURE=WORK_FROM_LEGACY_PRODUCER PR219_ONLY=1 ...
"""
import copy, csv, hashlib, json, math, os, shutil, subprocess, sys

import h5py

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
X = f"{REPO}/tests/external_acceptance"
T = os.path.abspath(sys.argv[1]); os.path.exists(T) and sys.exit(f"{T} exists")
os.makedirs(T)
ENVFILE = os.environ.get("SHOROQ_PATHS", f"{REPO}/configs/paths.env")
P = {}
for line in open(ENVFILE):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1); P[k] = v.strip().strip('"')
PY = P["PYTHON"]
results = []


def record(name, status, detail=""):
    results.append({"case": name, "status": status, "detail": detail}); print(f"{status:7s} {name} {detail}", flush=True)


def sh(args, env=None, log=None):
    e = dict(os.environ); e["SHOROQ_PATHS"] = ENVFILE; e.update(env or {})
    r = subprocess.run(args, capture_output=True, text=True, env=e)
    if log:
        open(log, "w").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    return r


def pipeline(name, lst, run=None, paths=None, theta=True):
    """prepare -> relic -> theta through the public drivers; returns (exit codes, WORK)"""
    W = f"{T}/{name}"; env = {"WORK": W, "RELIC_RUN": run or f"{FX}/run.json"}
    if paths:
        env["SHOROQ_PATHS"] = paths
    codes = []
    for step in (["engine/run_prepare_from_spectra.sh", lst], ["engine/run_relic.sh"]) + ((["engine/run_theta.sh"],) if theta else ()):
        r = sh(["bash", f"{REPO}/{step[0]}"] + step[1:], env, log=f"{T}/{name}.{os.path.basename(step[0])}.log"); codes.append(r.returncode)
        if r.returncode:
            break
    return codes, W


def table(path):
    return list(csv.DictReader(open(path)))


def strict_json(path):
    def bad(x):
        raise ValueError(f"non-finite constant {x}")
    return json.load(open(path), parse_constant=bad)


def validators_pass(W):
    v = json.load(open(f"{W}/relic/tables/output_validation.json"))["all_pass"]
    c = json.load(open(f"{W}/relic/validation/production_verification.json"))["all_pass"]
    fp = sh([PY, f"{X}/first_principles.py", f"{W}/relic"], log=f"{W}.first_principles.log").returncode == 0
    return v and c and fp, f"schema={v} C/B={c} first_principles={fp}"


def theta_ok(W):
    x = json.load(open(f"{W}/final_analysis/verification/crosscheck_python.json"))["all_checks_pass"]
    s = strict_json(f"{W}/final_analysis/theta/theta_summary_final.json")
    return x, s


def case(name, fn):
    try:
        st, detail = fn()
        record(name, st, detail)
    except Exception as e:  # a crash of the check itself is a failure of the case
        record(name, "FAIL", f"{type(e).__name__}: {e}")


FX = f"{T}/fixtures"
r = sh([PY, f"{X}/make_fixtures.py", FX]); r.returncode == 0 or sys.exit(r.stderr)
LABS = [s["label"] for s in json.load(open(f"{FX}/run.json"))["scenarios"]]


def c_genuine():
    codes, W = pipeline("genuine", f"{FX}/list_genuine.json")
    if codes != [0, 0, 0]:
        return "FAIL", f"exit codes {codes}"
    ok, d = validators_pass(W); x, s = theta_ok(W)
    elig = all(r["abundance_validity"] == "EVALUATED_POSITIVE" and r["theta_population"] == "PRIMARY" for lab in LABS
               for r in table(f"{W}/relic/tables/geometry_abundance_validity_{lab}.csv"))
    return ("PASS" if ok and x and elig else "FAIL"), f"{d} theta_crosscheck={x} eligibility={elig}"


def c_genuine_verify():
    # an empty CYAX_REPO means the enclosing CYAxiverse.jl checkout (configs/paths.env.example)
    cyax = P.get("CYAX_REPO") or os.path.normpath(f"{REPO}/../..")
    if not (os.path.exists(f"{cyax}/scripts/batch_physical_spectrum.jl") and P.get("JULIA_VMM")):
        return "SKIPPED", "producer toolchain (CYAX_REPO or enclosing checkout, JULIA_VMM) not configured"
    lst = f"{FX}/list_genuine_verify.json"
    if "KINETIC_NORMALIZATION" in open(f"{cyax}/src/CYAxiverse.jl").read():       # a sugra_c1 checkout verifies sugra_c1 spectra only (CYAX-0232)
        L = json.load(open(lst))
        for x in L["spectra"]:
            x["path"] = x["path"].replace("external_acceptance/data/", "external_acceptance/data_sugra_c1/")
        lst = f"{T}/list_genuine_verify_sugra_c1.json"; json.dump(L, open(lst, "w"))
    codes, W = pipeline("genuine_verify", lst, theta=False)
    if codes != [0, 0]:
        return "FAIL", f"exit codes {codes}"
    man = json.load(open(f"{W}/relic_input/relic_abundance_input_manifest.json"))
    st = {g["geometry_id"]: g["vacuum_validation"] for g in man["geometries"]}
    ok = all(v["state"] == "VERIFIED_THETA0_INERTIA" for v in st.values())
    diag = st["h11_015/np_0000001/cy_0000001"].get("diagnostics", {})
    flag = diag.get("subH0_inertia_resolved") is False
    vrows = table(f"{W}/relic/a1/vacuum_validation.csv")
    shown = any(r.get("subH0_inertia_resolved") == "False" for r in vrows)
    return ("PASS" if ok and flag and shown else "FAIL"), f"states_verified={ok} h11_015 sub-H0 inertia flagged unresolved={flag} in A1 table={shown}"


def validity_checks(W, gid, cls, reason, omega, complete, partial, pop):
    """geometry_summary Omega (None = NA), validity table class/reason/complete/partial/theta population, every scenario"""
    out = []
    num = lambda v: None if v in ("NA", "") else float(v)
    for lab in LABS:
        g = {r["geometry_id"]: r for r in table(f"{W}/relic/tables/geometry_summary_{lab}.csv")}
        e = {r["geometry_id"]: r for r in table(f"{W}/relic/tables/geometry_abundance_validity_{lab}.csv")}
        r = g.get(gid); q = e.get(gid)
        ok = r is not None and q is not None and len(g) == len(e) and q["abundance_validity"] == cls and q["reason"] == reason and q["theta_population"] == pop
        for got, want in ((num(r["Omega_geometry_h2_at_theta_ref"]) if r else None, omega), (num(q["Omega_complete_h2_at_theta_ref"]) if q else None, complete),
                          (num(q["Omega_valid_modes_partial_h2_at_theta_ref"]) if q else None, partial)):
            ok &= (got is None) if want is None else (got is not None and (got > 0 if want == ">0" else got == want))
        out.append(ok)
    return all(out)


def zero_checks(W, gid, reason):
    return validity_checks(W, gid, "EVALUATED_ZERO", reason, 0.0, 0.0, None, "PRIMARY")


def c_zero_mixed():
    codes, W = pipeline("zero_mixed", f"{FX}/list_zero_mixed.json")
    if codes[:2] != [0, 0]:
        return "FAIL", f"exit codes {codes}"
    gid = "h11_015/np_0000501/cy_0000001"
    z = zero_checks(W, gid, "NO_MODES_ABOVE_THRESHOLD")
    ok, d = validators_pass(W)
    if codes != [0, 0, 0]:
        return "FAIL", f"relic zero-mode row kept={z} {d}; theta exit {codes}"
    x, s = theta_ok(W)
    tg = [r for r in table(f"{W}/final_analysis/theta/theta_geometry_final.csv") if r["geometry_id"] == gid]
    t_ok = len(tg) == len(LABS) and all(math.isinf(float(r["theta_90"])) and r["class_at_theta_rep"] in ("ALLOWED_UNDERABUNDANT", "") for r in tg)
    pop = all(json.load(open(f"{W}/relic/tables/global_summary.json"))[lab]["census"]["geometries"] == 2 for lab in LABS)
    return ("PASS" if z and ok and x and t_ok and pop else "FAIL"), f"zero row kept with Omega=0={z} {d} theta_crosscheck={x} theta_rows={t_ok} census_geometries=2:{pop}"


def c_zero_only():
    codes, W = pipeline("zero_only", f"{FX}/list_zero_only.json")
    if codes != [0, 0, 0]:
        return "FAIL", f"exit codes {codes}"
    x, s = theta_ok(W)
    nm = all(s[lab]["N_tight_max"] == 0 and s[lab]["upper_boundary"]["status"] == "NO_MATCH" and s[lab]["theta_rep"] is None for lab in LABS)
    return ("PASS" if x and nm else "FAIL"), f"theta_crosscheck={x} NO_MATCH={nm}"


def c_integer():
    codes, W = pipeline("integer", f"{FX}/list_integer.json")
    if codes != [0, 0, 0]:
        return "FAIL", f"exit codes {codes}"
    ok, d = validators_pass(W); x, s = theta_ok(W)
    return ("PASS" if ok and x else "FAIL"), f"{d} theta_crosscheck={x}"


def c_nomatch():
    codes, W = pipeline("nomatch", f"{FX}/list_nomatch.json")
    if codes != [0, 0, 0]:
        return "FAIL", f"exit codes {codes}"
    x, s = theta_ok(W)
    nm = all(s[lab]["N_tight_max"] == 0 and s[lab]["upper_boundary"]["status"] == "NO_MATCH" and s[lab]["theta_rep"] is None and s[lab]["maximal_intervals"] == []
             and "NO_MATCH" in s[lab]["descriptor"] for lab in LABS)
    return ("PASS" if x and nm else "FAIL"), f"theta_crosscheck={x} NO_MATCH status/no representative angle/strict JSON={nm}"


def c_noeligible():
    codes, W = pipeline("noeligible", f"{FX}/list_noeligible.json")
    if codes[:2] != [0, 0]:
        return "FAIL", f"exit codes {codes}"
    z = (zero_checks(W, "h11_015/np_0000506/cy_0000001", "ALL_MODES_FROZEN_OR_LATE") and zero_checks(W, "h11_015/np_0000501/cy_0000001", "NO_MODES_ABOVE_THRESHOLD"))
    ok, d = validators_pass(W)
    x = codes == [0, 0, 0] and theta_ok(W)[0]
    return ("PASS" if z and ok and x else "FAIL"), f"reasons distinct, Omega=0={z} {d} theta={x}"


def theta_pop(W):
    s = strict_json(f"{W}/final_analysis/theta/theta_population_summary.json")
    rows = table(f"{W}/final_analysis/theta/theta_population.csv")
    return s, rows


def c_populations():
    codes, W = pipeline("populations", f"{FX}/list_populations.json")
    if codes[:2] != [0, 0]:
        return "FAIL", f"exit codes {codes}"
    g = lambda k: f"h11_{'009' if k == 'g9' else '015'}/np_{ {'g9': '0000001', 'zero': '0000501', 'late': '0000506', 'inv': '0000507', 'part': '0000509', 'plate': '0000510'}[k]}/cy_0000001"
    rel = (validity_checks(W, g("g9"), "EVALUATED_POSITIVE", "NA", ">0", ">0", None, "PRIMARY")
           and validity_checks(W, g("zero"), "EVALUATED_ZERO", "NO_MODES_ABOVE_THRESHOLD", 0.0, 0.0, None, "PRIMARY")
           and validity_checks(W, g("late"), "EVALUATED_ZERO", "ALL_MODES_FROZEN_OR_LATE", 0.0, 0.0, None, "PRIMARY")
           and validity_checks(W, g("inv"), "INFLATION_INVALID_ALL", "ALL_MODES_INFLATION_EXCLUDED", None, None, None, "EXCLUDED_NOT_EVALUATED")
           and validity_checks(W, g("part"), "PARTIAL_VALIDITY", "SOME_MODES_INFLATION_EXCLUDED", ">0", None, ">0", "SENSITIVITY_ONLY")
           and validity_checks(W, g("plate"), "PARTIAL_VALIDITY", "SOME_MODES_INFLATION_EXCLUDED", None, None, 0.0, "SENSITIVITY_ONLY"))
    ok, d = validators_pass(W)
    if codes != [0, 0, 0]:
        return "FAIL", f"relic classes={rel} {d}; theta exit {codes}"
    x, s = theta_ok(W)
    xs = json.load(open(f"{W}/final_analysis/verification/crosscheck_python_sensitivity_partial_validity.json"))["all_checks_pass"]
    ps, rows = theta_pop(W)
    den = all(ps["scenarios"][lab]["primary"]["n_geometries"] == 3 and ps["scenarios"][lab]["sensitivity_partial_validity"]["n_geometries"] == 5
              and ps["scenarios"][lab]["excluded_not_evaluated"]["n_geometries"] == 1 and ps["scenarios"][lab]["total_geometries"] == 6 for lab in LABS)
    tg = {r["geometry_id"] for r in table(f"{W}/final_analysis/theta/theta_geometry_final.csv")}
    ts = {r["geometry_id"] for r in table(f"{W}/final_analysis/theta_sensitivity_partial_validity/theta_geometry_final.csv")}
    sets = tg == {g("g9"), g("zero"), g("late")} and ts == tg | {g("part"), g("plate")}
    lbl = s["population"] == "PRIMARY" and strict_json(f"{W}/final_analysis/theta_sensitivity_partial_validity/theta_summary_final.json")["population"] == "SENSITIVITY_INCLUDING_PARTIAL_VALIDITY"
    listed = {r["geometry_id"]: r["theta_population"] for r in rows}.get(g("inv")) == "EXCLUDED_NOT_EVALUATED"
    good = rel and ok and x and xs and den and sets and lbl and listed
    return ("PASS" if good else "FAIL"), f"relic classes={rel} {d} crosscheck primary={x} sensitivity={xs} denominators={den} sets={sets} labels={lbl} invalid listed={listed}"


def c_all_invalid():
    codes, W = pipeline("all_invalid", f"{FX}/list_all_invalid.json")
    if codes != [0, 0, 0]:
        return "FAIL", f"exit codes {codes}"
    ok, d = validators_pass(W); ps, rows = theta_pop(W)
    e = all(ps["scenarios"][lab]["primary"]["n_geometries"] == 0 and ps["scenarios"][lab]["primary"]["status"] == "EMPTY_POPULATION" for lab in LABS)
    return ("PASS" if ok and e else "FAIL"), f"{d} empty primary population reported={e}"


def c_boundary():
    codes, W = pipeline("boundary", f"{FX}/list_boundary.json")
    if codes != [0, 0, 0]:
        return "FAIL", f"exit codes {codes}"
    ok, d = validators_pass(W); x, s = theta_ok(W)
    return ("PASS" if ok and x else "FAIL"), f"{d} theta_crosscheck={x}"


def c_canonical_tamper():
    W = f"{T}/canonical_tamper"; os.makedirs(W); shutil.copytree(f"{T}/genuine/relic_input", f"{W}/relic_input", symlinks=True)
    env = {"WORK": W, "RELIC_RUN": f"{FX}/run.json"}
    S = f"{REPO}/engine/relic"; R = f"{W}/relic"; os.makedirs(R)
    sh([PY, f"{S}/00_compose_run_config.py", "relic", f"{REPO}/configs/methodology_v1.json", f"{FX}/run.json", f"{R}/template.json"], env)
    sh([PY, f"{S}/01_build_mode_table.py", f"{R}/template.json", f"{W}/relic_input", f"{R}/a1"], env)
    sh([PY, f"{S}/02_write_run_config.py", f"{R}/template.json", f"{W}/relic_input", f"{R}/a1", R, f"{R}/run_config.json"], env)
    lines = open(f"{R}/a1/canonical_modes.csv").read().splitlines(); open(f"{R}/a1/canonical_modes.csv", "w").write("\n".join(lines[:-1]) + "\n")
    jl = [P["JULIA_ANALYSIS"], "--startup-file=no", f"--project={REPO}/environment/julia_analysis", f"{S}/compute_relic_abundance.jl",
          f"{R}/run_config.json", f"{R}/a1/canonical_modes.csv", f"{R}/tables", "abundance"]
    env2 = {"JULIA_DEPOT_PATH": P["JULIA_ANALYSIS_DEPOT"]} if P.get("JULIA_ANALYSIS_DEPOT") else {}
    r = sh(jl, env2, log=f"{W}.driver.log")
    refused = r.returncode != 0 and "canonical mode table" in (r.stdout + r.stderr)
    return ("PASS" if refused else "FAIL"), f"driver exit {r.returncode}; refusal names the canonical table checksum: {refused}"


def c_composer():
    base = {"schema": "cyaxiverse_relic_run/1", "scenarios": [{"label": "a", "T_reh_GeV": 1e4}]}
    bad = {"unknown_toplevel_key": dict(base, production_run_aproved=True),
           "unknown_scenario_key": dict(base, scenarios=[{"label": "a", "T_reh_GeV": 1e4, "w_R": 0.33}]),
           "unknown_theta_section": dict(base, theta_analyses={"theta": {"theta_max": 0.2}}),
           "case_colliding_labels": dict(base, scenarios=[{"label": "Tr", "T_reh_GeV": 1e4}, {"label": "TR", "T_reh_GeV": 1e9}]),
           "theta_max_bool": dict(base, theta_analysis={"theta": {"theta_max": True}}),
           "tight_three_elements": dict(base, theta_analysis={"dark_matter": {"TIGHT_DM": [0.9, 1.0, 1.1]}}),
           "omega_dm_string": dict(base, theta_analysis={"dark_matter": {"Omega_DM_h2": "0.12"}})}
    D = f"{T}/composer"; os.makedirs(D); fails = []
    for k, v in bad.items():
        json.dump(v, open(f"{D}/{k}.json", "w"))
        for kind, meth in (("relic", "methodology_v1.json"), ("theta", "theta_methodology_v1.json")):
            r = sh([PY, f"{REPO}/engine/relic/00_compose_run_config.py", kind, f"{REPO}/configs/{meth}", f"{D}/{k}.json", f"{D}/{k}.{kind}.out.json"])
            if r.returncode != 0 and "Traceback" not in r.stderr:
                break
        else:
            fails.append(k)
    open(f"{D}/truncated.json", "w").write('{"schema": "cyaxiverse_relic_run/1", "scen')
    r = sh([PY, f"{REPO}/engine/relic/00_compose_run_config.py", "relic", f"{REPO}/configs/methodology_v1.json", f"{D}/truncated.json", f"{D}/t.out.json"])
    if r.returncode == 0 or "Traceback" in r.stderr:
        fails.append("truncated_json")
    return ("PASS" if not fails else "FAIL"), f"accepted or traceback: {fails}"


def c_engine_only():
    pe = f"{T}/paths_engine_only.env"
    # values are quoted: a path containing spaces (the README's .venv inside a checkout under such a directory) must survive `source`
    open(pe, "w").write("".join(f'{k}="{v}"\n' for k, v in P.items() if k not in ("CYAX_REPO", "JULIA_VMM", "JULIA_VMM_DEPOT")))
    codes, W = pipeline("engine_only", f"{FX}/list_genuine.json", paths=pe)
    return ("PASS" if codes == [0, 0, 0] else "FAIL"), f"exit codes {codes} without CYAX_REPO/JULIA_VMM"


def c_relocation():
    src = f"{T}/genuine"
    for kind in ("moved", "copied"):
        W = f"{T}/relocation_{kind}"; shutil.copytree(src, W, symlinks=True); shutil.rmtree(f"{W}/final_analysis")
        if kind == "moved":
            os.rename(src, src + ".hidden")
        r = sh(["bash", f"{REPO}/engine/run_theta.sh"], {"WORK": W, "RELIC_RUN": f"{FX}/run.json"}, log=f"{W}.log")
        if kind == "moved":
            os.rename(src + ".hidden", src)
        if not (r.returncode != 0 and "moved or copied" in (r.stdout + r.stderr)):
            return "FAIL", f"{kind} WORK: exit {r.returncode}, no clear relocation message"
    return "PASS", "moved and copied WORK both stopped with a relocation message"


def c_invalid_inputs():
    out = {}
    for k in sorted(json.load(open(f"{FX}/cases.json"))):
        if not k.startswith("bad_"):
            continue
        codes, W = pipeline(k, f"{FX}/list_{k}.json", theta=False)
        logs = "".join(open(f"{T}/{k}.{s}.log").read() for s in ("run_prepare_from_spectra.sh", "run_relic.sh") if os.path.exists(f"{T}/{k}.{s}.log"))
        js_ok = True
        a1 = f"{W}/relic/a1/a1_input_verification.json"
        if os.path.exists(a1):
            try:
                json.load(open(a1))
            except ValueError:
                js_ok = False
        out[k] = {"refused": codes[-1] != 0, "traceback": "Traceback" in logs, "json_ok": js_ok}
    bad = {k: v for k, v in out.items() if not v["refused"] or v["traceback"] or not v["json_ok"]}
    return ("PASS" if not bad else "FAIL"), f"{len(out)} cases; not clean: {bad}"



# ---- regression: theta stage with mixed NO_MATCH / matched scenarios (external audit I-01) --------------------------------------
# The genuine h11 = 15 geometry has Omega(theta_ref) = 7.6e-4 at 5 MeV (no TIGHT match for theta <= 0.5) and 1.24 at 1e4 GeV and above (match).
SCEN = {"5MeV": 0.005, "10MeV": 0.01, "20MeV": 0.02, "1e4GeV": 1e4, "1e10GeV": 1e10}


def mixed_run(name, labels):
    p = f"{T}/run_{name}.json"
    json.dump({"schema": "cyaxiverse_relic_run/1", "scenarios": [{"label": l, "T_reh_GeV": SCEN[l]} for l in labels]}, open(p, "w"))
    return p


def mixed_case(name, labels, lst="h15only", sens_match=()):
    """theta stage must complete for any order of matched / NO_MATCH scenarios and report each scenario correctly"""
    run = mixed_run(name, labels)
    codes, W = pipeline(name, f"{FX}/list_{lst}.json", run=run)
    if codes != [0, 0, 0]:
        return False, f"exit codes {codes}", W
    ok = True
    for pop, d, cc in (("primary", "theta", "crosscheck_python.json"), ("sensitivity", "theta_sensitivity_partial_validity", "crosscheck_python_sensitivity_partial_validity.json")):
        s = strict_json(f"{W}/final_analysis/{d}/theta_summary_final.json")
        ok &= json.load(open(f"{W}/final_analysis/verification/{cc}"))["all_checks_pass"]
        for l in labels:
            want_nm = SCEN[l] < 0.1 and not (pop == "sensitivity" and l in sens_match)   # the partial sum of a PARTIAL_VALIDITY geometry can match
            nm = s[l]["N_tight_max"] == 0 and s[l]["theta_rep"] is None and s[l]["maximal_intervals"] == [] and "NO_MATCH" in s[l]["descriptor"]
            mt = s[l]["N_tight_max"] >= 1 and s[l]["theta_rep"] is not None and len(s[l]["maximal_intervals"]) >= 1
            ok &= nm if want_nm else mt
        rows = table(f"{W}/final_analysis/{d}/theta_geometry_final.csv")
        ok &= {r["scenario"] for r in rows} == set(labels)
        for r in rows:                                   # NO_MATCH scenarios carry no representative angle, matched ones do
            ok &= (r["theta_rep_scenario"] in ("", "NA")) == (SCEN[r["scenario"]] < 0.1 and not (pop == "sensitivity" and r["scenario"] in sens_match))
    return ok, "", W


def c_theta_mixed():
    sub = {"all_matched": ["1e4GeV", "1e10GeV"], "nomatch_first": ["5MeV", "1e4GeV"], "matched_first": ["1e4GeV", "5MeV"],
           "alternating": ["5MeV", "1e4GeV", "10MeV", "1e10GeV", "20MeV"]}
    bad = {}
    for k, labels in sub.items():
        ok, d, _ = mixed_case("mixed_" + k, labels)
        if not ok:
            bad[k] = d or "assertion"
    ok, d, _ = mixed_case("mixed_partial_pop", ["5MeV", "1e4GeV"], lst="h15_partial", sens_match=("5MeV",))   # populations differ at 5 MeV
    if not ok:
        bad["partial_pop"] = d or "assertion"
    return ("PASS" if not bad else "FAIL"), f"all matched, NO_MATCH first, NO_MATCH last, alternating, primary+sensitivity populations; failures: {bad}"


def c_theta_retry():
    """a failed theta stage leaves no blocking final_analysis/ (partial output kept under a new name); the documented rerun then succeeds"""
    codes, W = pipeline("retry", f"{FX}/list_h15only.json", run=mixed_run("retry_ok", ["5MeV", "1e4GeV"]), theta=False)
    if codes != [0, 0]:
        return "FAIL", f"relic exit codes {codes}"
    badrun = f"{T}/run_retry_bad.json"
    json.dump({"schema": "cyaxiverse_relic_run/1", "scenarios": [{"label": l, "T_reh_GeV": SCEN[l]} for l in ("5MeV", "1e4GeV")],
               "theta_analysis": {"theta": {"theta_max": 2.0}}}, open(badrun, "w"))
    r1 = sh(["bash", f"{REPO}/engine/run_theta.sh"], {"WORK": W, "RELIC_RUN": badrun}, log=f"{T}/retry.fail.log")
    ok1 = r1.returncode != 0 and "final_analysis" not in os.listdir(W)                 # refused configuration: nothing blocks the rerun
    # a failure AFTER output was written (a needed relic table is missing): the partial final_analysis/ is kept under a new name
    tab = f"{W}/relic/tables/master_modes_5MeV.csv"; os.rename(tab, tab + ".hidden")
    r2 = sh(["bash", f"{REPO}/engine/run_theta.sh"], {"WORK": W, "RELIC_RUN": f"{T}/run_retry_ok.json"}, log=f"{T}/retry.fail2.log")
    os.rename(tab + ".hidden", tab)
    names = os.listdir(W); kept = [x for x in names if x.startswith("final_analysis.failed.")]
    ok2 = r2.returncode != 0 and "final_analysis" not in names and len(kept) == 1
    r3 = sh(["bash", f"{REPO}/engine/run_theta.sh"], {"WORK": W, "RELIC_RUN": f"{T}/run_retry_ok.json"}, log=f"{T}/retry.rerun.log")
    x = r3.returncode == 0 and theta_ok(W)[0]
    return ("PASS" if ok1 and ok2 and x else "FAIL"), f"refused config leaves no blocker={ok1} failure after output keeps partial under a new name={ok2} ({kept}) rerun ok={x}"


def c_repeat():
    codes, W = pipeline("repeat", f"{FX}/list_genuine.json")
    same = codes == [0, 0, 0] and all(open(f"{W}/relic/tables/{f}", "rb").read() == open(f"{T}/genuine/relic/tables/{f}", "rb").read()
                                      for lab in LABS for f in (f"master_modes_{lab}.csv", f"geometry_summary_{lab}.csv", f"geometry_abundance_validity_{lab}.csv"))
    th = codes == [0, 0, 0] and open(f"{W}/final_analysis/theta/theta_summary_final.json", "rb").read() == open(f"{T}/genuine/final_analysis/theta/theta_summary_final.json", "rb").read()
    return ("PASS" if same and th else "FAIL"), f"tables identical={same} theta summary identical={th}"


# ---- PR219 focused regressions ------------------------------------------------
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rewrite_input_checksums(input_dir):
    with open(f"{input_dir}/SHA256SUMS.txt", "w") as stream:
        for name in ("relic_abundance_input_manifest.json", "relic_abundance_input_geometries.csv"):
            stream.write(f"{_sha(f'{input_dir}/{name}')}  {name}\n")


def _normalise_direct_input(input_dir, producer=False):
    """Make a disposable prebuilt witness with stable relative source paths."""
    path = f"{input_dir}/relic_abundance_input_manifest.json"
    M = json.load(open(path))
    for r in M["geometries"]:
        r["spectrum_source"] = f"spectra/{r['geometry_id']}/cyax.h5"
        if producer:
            r.pop("vacuum_validation", None)
    M["spectrum_source_base"] = ""
    json.dump(M, open(path, "w"), indent=1)
    _rewrite_input_checksums(input_dir)
    return M


def _run_a1(name, input_dir):
    R = f"{T}/{name}.relic_template.json"; A = f"{T}/{name}.a1"
    c = sh([PY, f"{REPO}/engine/relic/00_compose_run_config.py", "relic", f"{REPO}/configs/methodology_v1.json",
            f"{FX}/run.json", R], log=f"{T}/{name}.compose.log")
    if c.returncode:
        return c, ""
    r = sh([PY, f"{REPO}/engine/relic/01_build_mode_table.py", R, input_dir, A], log=f"{T}/{name}.a1.log")
    return r, (r.stdout + r.stderr)


def _run_builder(name, spectra_list):
    out = f"{T}/{name}"
    r = sh([PY, f"{REPO}/engine/input/build_input_from_spectra.py", spectra_list, out], log=f"{T}/{name}.builder.log")
    return r, out, (r.stdout + r.stderr)


def _builder_duplicate_list(name, first_path, first_gid, second_gid, second_path=None):
    p = f"{T}/{name}.json"
    json.dump({"schema": "cyaxiverse_relic_spectra/1", "vacuum_policy": {"on_unusable": "refuse"},
               "spectra": [{"path": first_path, "geometry_id": first_gid},
                            {"path": second_path or first_path, "geometry_id": second_gid}]}, open(p, "w"))
    return p


def _producer_witness(name):
    src = f"{T}/genuine/relic_input"; dst = f"{T}/{name}"
    shutil.copytree(src, dst, symlinks=True)
    M = _normalise_direct_input(dst, producer=True)
    for r in M["geometries"]:
        r["vacuum_source"] = "theta = 0 (frozen production spectrum; no leading direction with |m| >= H0 is tachyonic)"
        r["validation_status"] = "FROZEN_PRODUCTION_VALIDATED"
    M["created"] = "built by producers/vacuum/05_build_relic_input.py"
    M["frozen_dataset"] = {"root": "WORK (spectra/, geometry/, materialized/)", "code": "fixture",
                           "spectra_settings": "batch_physical_spectrum.jl --prec 500 --quartics"}
    M["vacuum_correction"] = {"workspace": "WORK/vacuum_repair", "method": "repository leading-branch minimum"}
    M["summary"].update(unaffected_geometries=len(M["geometries"]), repaired_geometries=0)
    # These rows are the producer's actual binding contract: a scan row for
    # every manifest geometry, with no repaired rows in this small witness.
    scan = []
    for r in M["geometries"]:
        scan.append({"h11": r["h11"], "position": r["position"], "frst": r["frst"],
                     "stored_physical_count": r["theta0_stored_modes_above_H0"],
                     "inertia_below_minus_H0": 0, "inertia_above_H0": r["theta0_stored_modes_above_H0"]})
    evidence = {
        "00_theta0_inertia_scan.jsonl": scan,
        "01_theta0_structure.jsonl": [], "02_vacua_auto_groups.jsonl": [],
        "03_minima_validation.jsonl": [], "04_vacuum_spectra.jsonl": [],
        "05_selection_report.json": {}, "05_vacuum_classification.json": [],
    }
    for filename, rows in evidence.items():
        path = f"{dst}/{filename}"
        if filename.endswith(".jsonl"):
            with open(path, "w") as stream:
                for row in rows:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
        else:
            json.dump(rows, open(path, "w"), indent=1, sort_keys=True)
    M["producer_evidence"] = {"root": ".", "files": {filename: _sha(f"{dst}/{filename}") for filename in evidence}}
    json.dump(M, open(f"{dst}/relic_abundance_input_manifest.json", "w"), indent=1)
    _rewrite_input_checksums(dst)
    return dst


def _duplicate_record(M, source, gid, frst=2):
    r = copy.deepcopy(source); r["geometry_id"] = gid; r["frst"] = frst; r["spectrum_source"] = f"spectra/{gid}/cyax.h5"
    return r


def _producer_corrected_witness(name):
    """Add one repaired geometry with bound scan, minimum, and spectrum rows."""
    dst = _producer_witness(name)
    manifest_path = f"{dst}/relic_abundance_input_manifest.json"
    M = json.load(open(manifest_path))
    rec = next(r for r in M["geometries"] if r["h11"] == 15)
    gid = rec["geometry_id"]
    view = f"{dst}/spectra/{gid}/cyax.h5"
    target = f"{dst}/vacuum_repair/corrected_spectra/{gid}/cyax.h5"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(os.path.realpath(view), target)
    with h5py.File(target, "r+") as f:
        md = f["spectrum/physical/metadata"]
        md.create_dataset("evaluation_point", data=b"validated_leading_branch_minimum")
        f.create_group("vacuum_correction")
    os.unlink(view); os.symlink(os.path.relpath(target, os.path.dirname(view)), view)
    rec.update(status="VACUUM_CORRECTED", spectrum_source=f"vacuum_repair/corrected_spectra/{gid}/cyax.h5",
               spectrum_source_sha256=_sha(target), vacuum_source="vacuum repair: leading-branch minimum copy 1/1; validation vacuum_repair/03_minima_validation.jsonl",
               validation_status="VACUUM_VALIDATED (synthetic correction verdict)", theta0_tachyonic_abs_m_ge_H0=1)
    M["summary"].update(unaffected_geometries=1, repaired_geometries=1)
    scan = []
    with open(f"{dst}/00_theta0_inertia_scan.jsonl") as stream:
        for line in stream:
            row = json.loads(line)
            if row["h11"] == 15:
                row.update(inertia_below_minus_H0=1, inertia_above_H0=1)
            scan.append(row)
    with open(f"{dst}/00_theta0_inertia_scan.jsonl", "w") as stream:
        for row in scan:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    valrow = {"h11": 15, "position": 1, "frst": 1, "copies": [{"copy": 1, "correction_status": "converged", "p1661_neg_ge_H0": 0, "p3322_neg_ge_H0": 0}]}
    sprow = {"h11": 15, "position": 1, "frst": 1, "chosen_copy": 1, "output": os.path.abspath(target)}
    with open(f"{dst}/03_minima_validation.jsonl", "w") as stream:
        stream.write(json.dumps(valrow, sort_keys=True) + "\n")
    with open(f"{dst}/04_vacuum_spectra.jsonl", "w") as stream:
        stream.write(json.dumps(sprow, sort_keys=True) + "\n")
    json.dump([{"geometry_id": gid, "h11": 15, "position": 1, "frst": 1, "vacuum_class": "MINIMUM_FOUND"}],
              open(f"{dst}/05_vacuum_classification.json", "w"), indent=1, sort_keys=True)
    names = ["00_theta0_inertia_scan.jsonl", "01_theta0_structure.jsonl", "02_vacua_auto_groups.jsonl",
             "03_minima_validation.jsonl", "04_vacuum_spectra.jsonl", "05_selection_report.json", "05_vacuum_classification.json"]
    M["producer_evidence"]["files"] = {filename: _sha(f"{dst}/{filename}") for filename in names}
    json.dump(M, open(manifest_path, "w"), indent=1); _rewrite_input_checksums(dst)
    return dst


def c_pr219():
    """Small, runnable coverage for all five PR219 defects and provenance boundaries."""
    checks = {}
    # Public input-builder contract: the shipped genuine example remains
    # exactly two geometries and seven modes, while repeated paths, symlinks,
    # hard links, and byte-identical copies stop before a manifest is written
    # and report both canonical geometry IDs.
    br, bout, blog = _run_builder("pr219_builder_normal", f"{FX}/list_genuine.json")
    if br.returncode == 0:
        bm = json.load(open(f"{bout}/relic_abundance_input_manifest.json"))
        checks["builder_counts_2_geometries_7_modes"] = bm["summary"]["final_usable_geometries"] == 2 and bm["summary"]["final_usable_modes"] == 7
    else:
        checks["builder_counts_2_geometries_7_modes"] = False
    seed = f"{T}/pr219_builder_seed.h5"; shutil.copy2(f"{REPO}/tests/external_acceptance/data/h11_009/np_0000001/cy_0000001/cyax.h5", seed)
    ids = ("h11_009/np_0000001/cy_0000001", "h11_015/np_0000001/cy_0000001")
    duplicate_sources = {"same_path": seed}
    symlink = f"{T}/pr219_builder_symlink.h5"; os.symlink(seed, symlink); duplicate_sources["symlink"] = symlink
    hardlink = f"{T}/pr219_builder_hardlink.h5"
    try:
        os.link(seed, hardlink); duplicate_sources["hardlink"] = hardlink
    except OSError:
        # The source and WORK can be on different filesystems on macOS.  Keep
        # the public hard-link case runnable by placing both paths in WORK.
        hardlink = f"{T}/pr219_builder_hardlink_seed.h5"; shutil.copy2(seed, hardlink); os.link(hardlink, f"{T}/pr219_builder_hardlink.h5")
        duplicate_sources["hardlink"] = f"{T}/pr219_builder_hardlink.h5"
    copied = f"{T}/pr219_builder_copied.h5"; shutil.copy2(seed, copied); duplicate_sources["byte_copy"] = copied
    for kind, source in duplicate_sources.items():
        p = _builder_duplicate_list("pr219_builder_" + kind, seed, ids[0], ids[1], None if kind == "same_path" else source)
        r, _, log = _run_builder("pr219_builder_" + kind, p)
        checks["builder_" + kind + "_refused_with_both_ids"] = r.returncode != 0 and all(gid in log for gid in ids)

    legacy_fixture = os.environ.get("PR219_PRODUCER_FIXTURE") or os.path.join(X, "legacy_producer")
    if not os.path.isdir(legacy_fixture):
        legacy_fixture = None
    legacy_detail = "legacy producer fixture unavailable"
    if legacy_fixture:
        # This is a read-only witness produced from shipped spectra and the
        # actual producer scan.  Do not whitelist its identity: A1 must read
        # the manifest's source hashes and evidence rows.
        r, log = _run_a1("pr219_legacy_producer", f"{legacy_fixture}/relic_input")
        out = f"{T}/pr219_legacy_producer.a1/a1_input_verification.json"
        ok = False
        if r.returncode == 0 and os.path.isfile(out):
            a1 = json.load(open(out)); pop = a1["population"]
            ok = a1["all_checks_pass"] and pop["geometries_read"] == 2 and pop["modes_read"] == 7 and pop["manifest_geometries"] == 2
        checks["genuine_legacy_producer_fixture"] = ok
        # The bundled fixture is deliberately pre-evidence.  Test a missing
        # witness through an input-only view, without copying its
        # repository-relative symlinks or mutating the fixture.
        missing_root = f"{T}/pr219_legacy_missing_witness"; missing_input = f"{missing_root}/relic_input"
        os.makedirs(missing_input)
        os.symlink(os.path.relpath(f"{legacy_fixture}/spectra", missing_root), f"{missing_root}/spectra")
        os.symlink(os.path.relpath(f"{legacy_fixture}/relic_input/spectra", missing_input), f"{missing_input}/spectra")
        for filename in ("relic_abundance_input_manifest.json", "relic_abundance_input_geometries.csv"):
            shutil.copy2(f"{legacy_fixture}/relic_input/{filename}", f"{missing_input}/{filename}")
        _rewrite_input_checksums(missing_input)
        r, log = _run_a1("pr219_legacy_missing_witness", missing_input)
        checks["legacy_missing_witness_refused"] = r.returncode != 0 and "producer_evidence" in log
        legacy_detail = "legacy producer fixture and pre-evidence compatibility passed"

    # Normal producer-shaped witness: a descriptive correction key is accepted
    # only when the scan/evidence rows and their manifest hashes bind it.
    producer = _producer_witness("pr219_producer")
    r, log = _run_a1("pr219_producer", producer)
    checks["producer_witness"] = r.returncode == 0
    corrected = _producer_corrected_witness("pr219_producer_corrected")
    r, log = _run_a1("pr219_producer_corrected", corrected)
    checks["producer_corrected_witness"] = r.returncode == 0

    # A repaired row with a falsified classification verdict is rejected even
    # when all locator and file hashes still match.
    badverdict = f"{T}/pr219_bad_verdict"; shutil.copytree(corrected, badverdict, symlinks=True)
    M = json.load(open(f"{badverdict}/relic_abundance_input_manifest.json")); json.dump([{"geometry_id": M["geometries"][1]["geometry_id"], "h11": 15, "position": 1, "frst": 1, "vacuum_class": "SADDLE_ONLY"}], open(f"{badverdict}/05_vacuum_classification.json", "w"), indent=1)
    M["producer_evidence"]["files"]["05_vacuum_classification.json"] = _sha(f"{badverdict}/05_vacuum_classification.json")
    json.dump(M, open(f"{badverdict}/relic_abundance_input_manifest.json", "w"), indent=1); _rewrite_input_checksums(badverdict)
    r, log = _run_a1("pr219_bad_verdict", badverdict)
    checks["producer_verdict_refused"] = r.returncode != 0 and "MINIMUM_FOUND" in log

    # A falsified evidence locator is not a warning: the producer witness must
    # be rejected before a geometry can enter the canonical table.
    badloc = f"{T}/pr219_bad_locator"; shutil.copytree(producer, badloc, symlinks=True)
    M = json.load(open(f"{badloc}/relic_abundance_input_manifest.json")); M["producer_evidence"]["root"] = "not-the-workspace"
    json.dump(M, open(f"{badloc}/relic_abundance_input_manifest.json", "w"), indent=1); _rewrite_input_checksums(badloc)
    r, log = _run_a1("pr219_bad_locator", badloc)
    checks["producer_locator_refused"] = r.returncode != 0 and "producer_evidence" in log
    badhash = f"{T}/pr219_bad_evidence_hash"; shutil.copytree(producer, badhash, symlinks=True)
    M = json.load(open(f"{badhash}/relic_abundance_input_manifest.json")); M["producer_evidence"]["files"].pop("00_theta0_inertia_scan.jsonl")
    json.dump(M, open(f"{badhash}/relic_abundance_input_manifest.json", "w"), indent=1); _rewrite_input_checksums(badhash)
    r, log = _run_a1("pr219_bad_evidence_hash", badhash)
    checks["producer_missing_hash_refused_cleanly"] = r.returncode != 0 and "missing producer evidence hash" in log and "Traceback" not in log

    # Direct input plus an untrusted top-level correction annotation remains
    # unverified when its per-geometry evidence is absent.
    direct = f"{T}/pr219_direct_annotation"; shutil.copytree(f"{T}/genuine/relic_input", direct, symlinks=True)
    M = _normalise_direct_input(direct)
    for row in M["geometries"]:
        row.pop("vacuum_validation", None)
    M["vacuum_correction"] = {"workspace": "WORK/vacuum_repair", "method": "unverified annotation"}
    json.dump(M, open(f"{direct}/relic_abundance_input_manifest.json", "w"), indent=1); _rewrite_input_checksums(direct)
    r, log = _run_a1("pr219_direct_annotation", direct)
    checks["direct_annotation_refused"] = r.returncode != 0 and "vacuum_validation_not_usable" in log

    # Repeated symlink/inode and byte-identical copied source files are both
    # refused, with the geometry IDs retained in the diagnostic.
    base = f"{T}/genuine/relic_input"; baseM = json.load(open(f"{base}/relic_abundance_input_manifest.json"))
    sy = f"{T}/pr219_symlink"; shutil.copytree(base, sy, symlinks=True); M = _normalise_direct_input(sy)
    first = M["geometries"][0]; dupgid = f"h11_{first['h11']:03d}/np_{first['position']:07d}/cy_0000002"
    dup = _duplicate_record(M, first, dupgid); dup["spectrum_source"] = first["spectrum_source"]; M["geometries"].append(dup)
    source_view = f"{sy}/spectra/{first['geometry_id']}/cyax.h5"; dup_view = f"{sy}/spectra/{dupgid}/cyax.h5"
    os.makedirs(os.path.dirname(dup_view), exist_ok=True); os.symlink(os.path.relpath(source_view, os.path.dirname(dup_view)), dup_view)
    json.dump(M, open(f"{sy}/relic_abundance_input_manifest.json", "w"), indent=1); _rewrite_input_checksums(sy)
    r, log = _run_a1("pr219_symlink", sy); checks["symlink_refused"] = r.returncode != 0 and "duplicate_source_identity" in log

    cp = f"{T}/pr219_copy"; shutil.copytree(base, cp, symlinks=True); M = _normalise_direct_input(cp)
    first = M["geometries"][0]; dupgid = f"h11_{first['h11']:03d}/np_{first['position']:07d}/cy_0000002"
    dup = _duplicate_record(M, first, dupgid); M["geometries"].append(dup)
    dup_view = f"{cp}/spectra/{dupgid}/cyax.h5"; os.makedirs(os.path.dirname(dup_view), exist_ok=True)
    shutil.copy2(os.path.realpath(f"{cp}/spectra/{first['geometry_id']}/cyax.h5"), dup_view)
    json.dump(M, open(f"{cp}/relic_abundance_input_manifest.json", "w"), indent=1); _rewrite_input_checksums(cp)
    r, log = _run_a1("pr219_copy", cp); checks["copy_refused"] = r.returncode != 0 and "byte_identical_source_copy" in log

    stale = f"{T}/pr219_stale"; shutil.copytree(base, stale, symlinks=True); M = _normalise_direct_input(stale)
    # A stale prebuilt manifest has a valid spectrum but an old source digest.
    M["geometries"][0]["spectrum_source_sha256"] = "0" * 64
    json.dump(M, open(f"{stale}/relic_abundance_input_manifest.json", "w"), indent=1)
    _rewrite_input_checksums(stale)
    r, log = _run_a1("pr219_stale", stale); checks["stale_refused"] = r.returncode != 0 and "spectrum_sha256" in log

    # SHA256SUMS is an exact two-file allow-list: omission, duplication and
    # altered digest all stop A1 before any named file is opened.
    for kind in ("omitted", "duplicate", "altered"):
        d = f"{T}/pr219_checksum_{kind}"; shutil.copytree(base, d, symlinks=True); _normalise_direct_input(d)
        lines = open(f"{d}/SHA256SUMS.txt").read().splitlines()
        if kind == "omitted":
            lines = lines[:1]
        elif kind == "duplicate":
            lines.append(lines[0])
        else:
            h, name = lines[0].split(); lines[0] = ("0" * 64 if h != "0" * 64 else "1" * 64) + "  " + name
        open(f"{d}/SHA256SUMS.txt", "w").write("\n".join(lines) + "\n")
        r, log = _run_a1("pr219_checksum_" + kind, d)
        checks["checksum_" + kind] = r.returncode != 0 and ("checksum" in log.lower() or "digest" in log.lower())

    # Public composer/driver checks for schema and w_R compatibility, including
    # omitted-vs-explicit zero and the stage-5 cross-version mismatch.
    def compose_pr219(name, methodology, run):
        path = f"{T}/pr219_{name}.json"; out = f"{T}/pr219_{name}.out.json"; json.dump(run, open(path, "w"))
        return sh([PY, f"{REPO}/engine/relic/00_compose_run_config.py", "relic", f"{REPO}/configs/methodology_{methodology}.json", path, out]), out
    v2_omit = {"schema": "cyaxiverse_relic_run/2", "scenarios": [{"label": "a", "T_reh_GeV": 1e4}]}
    v2_zero = {"schema": "cyaxiverse_relic_run/2", "scenarios": [{"label": "a", "T_reh_GeV": 1e4, "w_R": 0}]}
    ro, oo = compose_pr219("v2_omit", "v2", v2_omit); rz, oz = compose_pr219("v2_zero", "v2", v2_zero)
    checks["wR_omitted_equals_zero"] = ro.returncode == 0 and rz.returncode == 0 and json.load(open(oo))["reheating"]["scenarios"][0]["w_R"] == json.load(open(oz))["reheating"]["scenarios"][0]["w_R"] == 0.0
    rv1, _ = compose_pr219("v1_cross_version", "v1", v2_zero); checks["schema_cross_version_refused"] = rv1.returncode != 0 and "schema" in (rv1.stdout + rv1.stderr)
    mismatch = f"{T}/pr219_v2_mismatch.json"; json.dump(v2_zero | {"scenarios": [{"label": "a", "T_reh_GeV": 1e4, "w_R": 1}]}, open(mismatch, "w"))
    final = f"{T}/genuine/final_analysis"; hidden = final + ".pr219_hidden"; os.rename(final, hidden)
    try:
        r = sh(["bash", f"{REPO}/engine/run_theta.sh"], {"WORK": f"{T}/genuine", "RELIC_RUN": mismatch})
    finally:
        if os.path.exists(hidden):
            os.rename(hidden, final)
    checks["theta_cross_version_refused"] = r.returncode != 0 and ("schema" in (r.stdout + r.stderr).lower() or "w_r" in (r.stdout + r.stderr).lower())

    # Extreme log cases stop with a field/mode diagnostic and preserve the
    # inflation-invalid/valid classification in the message.
    for label, marker, cls in (("extreme_mass", "field mass_eV", "inflation-invalid"), ("extreme_fpert", "field f_pert_GeV", "inflation-valid")):
        codes, W = pipeline("pr219_" + label, f"{FX}/list_{label}.json", theta=False)
        log = "".join(open(f"{T}/pr219_{label}.{s}.log").read() for s in ("run_prepare_from_spectra.sh", "run_relic.sh") if os.path.exists(f"{T}/pr219_{label}.{s}.log"))
        checks[label] = codes[0] == 0 and codes[1] != 0 and marker in log and cls in log
    good = all(checks.values())
    return ("PASS" if good else "FAIL"), f"{sum(checks.values())}/{len(checks)} PR219 checks passed; failures={[k for k, v in checks.items() if not v]}; {legacy_detail}"


_cases = [("genuine", c_genuine), ("genuine_verify", c_genuine_verify), ("zero_mixed", c_zero_mixed), ("zero_only", c_zero_only),
              ("integer", c_integer), ("nomatch", c_nomatch), ("noeligible", c_noeligible), ("populations", c_populations),
              ("all_invalid", c_all_invalid), ("boundary", c_boundary),
              ("canonical_tamper", c_canonical_tamper), ("composer", c_composer), ("engine_only", c_engine_only),
              ("relocation", c_relocation), ("invalid_inputs", c_invalid_inputs), ("theta_mixed", c_theta_mixed), ("theta_retry", c_theta_retry), ("repeat", c_repeat),
              ("pr219_regressions", c_pr219)]
if os.environ.get("PR219_ONLY"):
    _cases = [("genuine", c_genuine), ("pr219_regressions", c_pr219)]
for n, fn in _cases:
    case(n, fn)
summary = {"test": "external_acceptance", "cases": results, "n_pass": sum(r["status"] == "PASS" for r in results),
           "n_fail": sum(r["status"] == "FAIL" for r in results), "n_skipped": sum(r["status"] == "SKIPPED" for r in results)}
summary["verdict"] = "PASS" if summary["n_fail"] == 0 else "FAIL"
json.dump(summary, open(f"{T}/test_external_acceptance.json", "w"), indent=1)
print(f"EXTERNAL ACCEPTANCE {summary['verdict']}: {summary['n_pass']} passed, {summary['n_fail']} failed, {summary['n_skipped']} skipped")
sys.exit(0 if summary["n_fail"] == 0 else 1)
