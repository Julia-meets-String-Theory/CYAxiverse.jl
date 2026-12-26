# Kinetic normalization of the input spectra (CYAX-0232): which spectra are accepted, that conventions are never mixed, that stored
# values are used unchanged, and that the label reaches the outputs. Two real non-diagonal geometries (h11 = 9 and 15), each in both
# conventions: external_acceptance/data (legacy_c_half) and external_acceptance/data_sugra_c1.
# Usage: SHOROQ_PATHS=configs/paths.env julia --project=environment/julia_analysis tests/test_kinetic_normalization.jl
# The solver cases need the producer toolchain (JULIA_VMM) and are reported as broken without it.
using CSV, HDF5, JSON, SHA, Test
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "engine", "input", "spectrum_convention.jl"))
const T = mktempdir()
const DATA = Dict("sugra_c1" => joinpath(@__DIR__, "external_acceptance", "data_sugra_c1"), "legacy_c_half" => joinpath(@__DIR__, "external_acceptance", "data"))
const IDS = ["h11_009/np_0000001/cy_0000001", "h11_015/np_0000001/cy_0000001"]
const KEYS = ("kinetic_normalization", "kinetic_normalization_inferred")
file(c, id) = joinpath(DATA[c], id, "cyax.h5")
checksum(p) = bytes2hex(open(sha256, p))
save(path, x) = (open(io -> JSON.print(io, x, 1), path, "w"); path)
save_tmp(name, x) = save(joinpath(T, name), x)
const ENVFILE = get(ENV, "SHOROQ_PATHS", joinpath(ROOT, "configs", "paths.env"))
const PATHS = Dict(split(replace(strip(l), "\"" => ""), '='; limit=2) for l in eachline(ENVFILE) if occursin('=', l) && !startswith(strip(l), "#"))
const PY = PATHS["PYTHON"]; const RELIC = joinpath(ROOT, "engine", "relic")

evidence = joinpath(DATA["sugra_c1"], "provenance.json")
documented = Dict("state" => "DOCUMENTED_EXTERNAL", "method" => "theta = 0 inertia scan", "reference" => "provenance.json",
    "evidence" => [Dict("path" => evidence, "sha256" => checksum(evidence))])
spectra(files; vacuum=documented) = Dict("schema" => "cyaxiverse_relic_spectra/1", "vacuum_policy" => Dict("on_unusable" => "refuse"),
    "spectra" => [Dict("path" => f, "geometry_id" => id, "vacuum_validation" => vacuum) for (id, f) in zip(IDS, files)])
# 7 GeV: 3 H_R lies between the two masses of the h11 = 15 mode, so this mode changes class with the normalization
const LABS = ["T7GeV", "T5MeV", "T1e10GeV"]
const RUN = save_tmp("run.json", Dict("schema" => "cyaxiverse_relic_run/1", "scenarios" =>
    [Dict("label" => l, "T_reh_GeV" => t) for (l, t) in zip(LABS, (7.0, 0.005, 1e10))]))

"""Exit code and output of a command; a log file because Julia 1.8 closes an IOBuffer after one process."""
function sh(cmd; env...)
    log = tempname(T)
    p = run(pipeline(ignorestatus(addenv(cmd, [string(k) => v for (k, v) in env]...)); stdout=log, stderr=log, append=true))
    return p.exitcode, read(log, String)
end
function stages(name, list; steps=("prepare_from_spectra", "relic", "theta"), run=RUN)
    work = joinpath(T, name); codes = Int[]; text = ""
    for s in steps
        code, out = sh(`bash $(joinpath(ROOT, "engine", "run_$s.sh")) $(s == "prepare_from_spectra" ? [list] : String[])`; WORK=work, RELIC_RUN=run)
        push!(codes, code); text *= out
        code == 0 || break
    end
    logs = joinpath(work, "logs"); isdir(logs) && (text *= join(read(joinpath(logs, f), String) for f in readdir(logs)))
    return (; codes, text, work)
end
"""Input reader A1 alone on a prebuilt input directory."""
function a1(input)
    template = tempname(T)
    sh(`$PY $RELIC/00_compose_run_config.py relic $ROOT/configs/methodology_v1.json $RUN $template`)[1] == 0 || error("composer failed")
    return sh(`$PY $RELIC/01_build_mode_table.py $template $input $(tempname(T))`)
end
"""Copy of a spectrum file with changed metadata (value `nothing`: dataset removed)."""
function relabel(source, changes...; corrected=false)
    p = tempname(T) * ".h5"; cp(source, p); chmod(p, 0o644)
    h5open(p, "r+") do f
        g = f["spectrum/physical/metadata"]
        for (k, v) in changes
            haskey(g, k) && delete_object(g, k)
            v === nothing || (g[k] = v)
        end
        corrected && (g["evaluation_point"] = "validated_leading_branch_minimum"; create_group(f, "vacuum_correction"))
    end
    return p
end
"""Copy of a prepared input directory with an edited manifest, optionally with another file behind the second geometry."""
function prebuilt(source, edit!; replace_second=nothing)
    d = mktempdir(T); p = joinpath(d, "relic_abundance_input_manifest.json")
    M = JSON.parsefile(joinpath(source, "relic_abundance_input_manifest.json"))
    for r in M["geometries"]
        if r["geometry_id"] == IDS[2] && replace_second !== nothing
            r["spectrum_source"] = replace_second; r["spectrum_source_sha256"] = checksum(replace_second)
        end
        link = joinpath(d, "spectra", r["geometry_id"], "cyax.h5"); mkpath(dirname(link)); symlink(r["spectrum_source"], link)
    end
    edit!(M); save(p, M); cp(joinpath(source, "relic_abundance_input_geometries.csv"), joinpath(d, "relic_abundance_input_geometries.csv"))
    write(joinpath(d, "SHA256SUMS.txt"), join("$(checksum(joinpath(d, n)))  $n\n" for n in ("relic_abundance_input_manifest.json", "relic_abundance_input_geometries.csv")))
    return d
end

const V4, V3 = CURRENT_SCHEMA, LEGACY_SCHEMA
const PAIRS = [(V4, "sugra_c1"), (V3, nothing), (V4, nothing), (V4, "legacy_c_half"), (V4, "p96_reproduction_c_half"), (V4, ""), (V3, "sugra_c1"),
    (V3, "legacy_c_half"), (nothing, nothing), (nothing, "sugra_c1"), ("cyaxiverse-physical-spectrum-5", "sugra_c1"), ("cyaxiverse-physical-spectrum-2", nothing)]
c1 = [file("sugra_c1", id) for id in IDS]; old = [file("legacy_c_half", id) for id in IDS]

@testset "kinetic normalization" begin
    @testset "acceptance rule, same in Julia and Python" begin
        found = map(p -> try; collect(Any, spectrum_convention(p...)); catch; nothing; end, PAIRS)
        @test found[1:2] == [["sugra_c1", false], ["legacy_c_half", true]] && all(isnothing, found[3:end])
        code, out = sh(`$PY -c "import json, sys
sys.path.insert(0, sys.argv[1])
from common import spectrum_convention
def rule(p):
    try:
        return spectrum_convention(*p)
    except ValueError:
        return None
print(json.dumps([rule(p) for p in json.loads(sys.argv[2])]))" $RELIC $(JSON.json(PAIRS))`)
        @test code == 0 && JSON.parse(out) == found
    end
    @testset "run configuration" begin
        input(schema; kw...) = merge(Dict{String,Any}("spectrum_settings" => Dict("schema_version" => schema)), Dict(string(k) => v for (k, v) in kw))
        @test run_convention(input(V3)) == ("legacy_c_half", true)                                  # written before CYAX-0232
        @test run_convention(input(V3; kinetic_normalization="legacy_c_half", kinetic_normalization_inferred=true)) == ("legacy_c_half", true)
        @test run_convention(input(V4; kinetic_normalization="sugra_c1", kinetic_normalization_inferred=false)) == ("sugra_c1", false)
        for bad in (input(V4), input(V3; kinetic_normalization="sugra_c1", kinetic_normalization_inferred=false), input(V4; kinetic_normalization="sugra_c1"),
                    input(V4; kinetic_normalization="legacy_c_half", kinetic_normalization_inferred=true), input(V3; kinetic_normalization_inferred=false))
            @test_throws ErrorException run_convention(bad)
        end
    end

    refused = [("mixed", [c1[1], old[2]], "cannot be combined"), ("mixed_reversed", [old[1], c1[2]], "cannot be combined"),
        ("mixed_vacuum_corrected", [c1[1], relabel(old[2]; corrected=true)], "cannot be combined"),
        ("schema4_without_label", [relabel(c1[1], "kinetic_normalization" => nothing), c1[2]], "unsupported schema_version"),
        ("schema4_unknown_label", [relabel(c1[1], "kinetic_normalization" => "sugra"), c1[2]], "unsupported schema_version"),
        ("schema4_legacy_label", [relabel(c1[1], "kinetic_normalization" => "legacy_c_half"), c1[2]], "unsupported schema_version"),
        ("schema3_with_label", [relabel(old[1], "kinetic_normalization" => "sugra_c1"), c1[2]], "unsupported schema_version"),
        ("no_schema", [relabel(c1[1], "schema_version" => nothing), c1[2]], "unsupported schema_version"),
        ("future_schema", [relabel(c1[1], "schema_version" => "cyaxiverse-physical-spectrum-5"), c1[2]], "unsupported schema_version")]
    accepted = [("current", c1), ("historical", old), ("current_vacuum_corrected", [c1[1], relabel(c1[2]; corrected=true)])]
    jobs = vcat([(n, f) for (n, f, _) in refused], accepted)
    results = Dict(first(j) => r for (j, r) in zip(jobs, asyncmap(j -> stages(j[1], save_tmp("$(j[1])_list.json", spectra(j[2]))), jobs; ntasks=4)))
    @testset "input builder refuses: $n" for (n, _, text) in refused
        r = results[n]
        @test r.codes[end] != 0 && length(r.codes) == 1 && occursin(text, r.text) && !occursin("Traceback", r.text)
    end
    @testset "accepted end to end: $n" for (n, _) in accepted
        @test results[n].codes == [0, 0, 0]
    end
    new, hist, fixed = (results[n] for (n, _) in accepted)
    table(r, t, lab) = CSV.File(joinpath(r.work, "relic", "tables", "$(t)_$lab.csv"); missingstring="NA")

    @testset "stored values used unchanged" begin
        for (r, conv) in ((new, "sugra_c1"), (hist, "legacy_c_half")), lab in LABS, row in table(r, "master_modes", lab)
            h5open(file(conv, row.geometry_id), "r") do f
                k = findfirst(==(row.mode_index), read(f["spectrum/physical/mode_indices"]))
                @test row.log10_mass_eV === read(f["spectrum/physical/m"])[k] && row.log10_f_pert_GeV === read(f["spectrum/physical/fpert_log10"])[k]
            end
        end
        @test [row.Omega_h2_at_theta_ref for row in table(fixed, "master_modes", "T7GeV")] == [row.Omega_h2_at_theta_ref for row in table(new, "master_modes", "T7GeV")]
        @test Set(row.vacuum_status for row in table(fixed, "master_modes", "T7GeV")) == Set(["ORIGINAL_SPECTRUM", "VACUUM_CORRECTED"])
    end
    @testset "one normalization step between the two sets of spectra, none added by the module" begin
        for id in IDS
            a, b = (h5open(f -> Dict(k => read(f["spectrum/physical/$k"]) for k in ("m", "fpert_log10", "lambda_self_log10")), file(c, id), "r") for c in ("sugra_c1", "legacy_c_half"))
            @test all(isapprox.(a["m"] .- b["m"], -log10(2) / 2; atol=1e-9))                                 # m x 1/sqrt(2)
            @test all(isapprox.(a["fpert_log10"] .- b["fpert_log10"], log10(2) / 2; atol=1e-9))              # f_pert x sqrt(2)
            @test all(isapprox.(a["lambda_self_log10"] .- b["lambda_self_log10"], -2log10(2); atol=1e-9))    # lambda x 1/4
        end
        crossed = String[]
        for lab in LABS, (n, o) in zip(table(new, "master_modes", lab), table(hist, "master_modes", lab))
            @test (n.geometry_id, n.mode_index) == (o.geometry_id, o.mode_index)
            @test isapprox(n.log10_mass_eV - o.log10_mass_eV, -log10(2) / 2; atol=1e-9)
            n.category == o.category || push!(crossed, "$lab $(n.geometry_id) $(o.category) $(n.category)")
            if n.category == o.category == "PRE_REHEATING" && n.included_in_cdm_sum
                @test isapprox(n.Omega_h2_at_theta_ref / o.Omega_h2_at_theta_ref, 2; rtol=1e-8)          # w_R = 0: Omega ~ f^2
            elseif n.category == o.category == "POST_REHEATING"
                @test 1.4 < n.Omega_h2_at_theta_ref / o.Omega_h2_at_theta_ref < 2                        # about 2^(3/4), with g*(T)
            end
        end
        @test "T7GeV $(IDS[2]) PRE_REHEATING POST_REHEATING" in crossed                                  # crosses m = 3 H_R
    end
    @testset "label in the outputs" begin
        tables = ["relic/a1/canonical_modes.csv", "relic/a1/canonical_geometries.csv"]
        append!(tables, "relic/tables/$(t)_T7GeV.csv" for t in ("master_modes", "geometry_summary", "h11_summary", "geometry_abundance_validity"))
        append!(tables, "final_analysis/theta/$t.csv" for t in ("theta_population", "theta_geometry_final", "theta_summary_final"))
        for f in tables
            rows = CSV.File(joinpath(new.work, f))
            @test all(==("sugra_c1"), rows.kinetic_normalization) && !any(rows.kinetic_normalization_inferred)
            @test !(:kinetic_normalization in propertynames(CSV.File(joinpath(hist.work, f))))           # frozen columns
        end
        label(r, f) = (d = JSON.parsefile(joinpath(r.work, f)); f == "relic/run_config.json" && (d = d["input"]); Tuple(get(d, k, nothing) for k in KEYS))
        for f in ("relic_input/relic_abundance_input_manifest.json", "relic/a1/a1_input_verification.json", "relic/run_config.json", "relic/tables/run_metadata.json",
                  "final_analysis/verification/input_verification.json")
            @test label(new, f) == ("sugra_c1", false) && label(hist, f) == ("legacy_c_half", true)
        end
        checks(r) = JSON.parsefile(joinpath(r.work, "final_analysis/verification/input_verification.json"))["n_checks"]
        @test checks(hist) == 41 && checks(new) == 42                                                     # historical list of checks unchanged
        for f in ("relic/tables/population_validity_summary.json", "final_analysis/theta/theta_summary_final.json", "final_analysis/theta/theta_population_summary.json")
            @test label(new, f) == ("sugra_c1", false) && label(hist, f) == (nothing, nothing)          # historical content unchanged
        end
    end
    @testset "prebuilt inputs are checked against the files" begin
        input = joinpath(new.work, "relic_input")
        @test a1(prebuilt(input, identity))[1] == 0
        @test a1(prebuilt(input, M -> foreach(k -> delete!(M, k), KEYS)))[1] == 0                         # no statement: the files decide
        cases = [("other convention in the manifest", prebuilt(input, M -> (M["kinetic_normalization"] = "legacy_c_half")), "manifest states"),
            ("other convention in a record", prebuilt(input, M -> (M["geometries"][1]["kinetic_normalization"] = "legacy_c_half")), "manifest record states"),
            ("mixed files", prebuilt(input, M -> foreach(k -> delete!(M, k), KEYS); replace_second=old[2]), "cannot be combined"),
            ("mixed files, one label", prebuilt(input, identity; replace_second=old[2]), "manifest states"),
            ("unlabelled schema 4", prebuilt(input, identity; replace_second=relabel(c1[2], "kinetic_normalization" => nothing)), "unsupported schema_version")]
        @testset "$n" for (n, d, text) in cases
            code, out = a1(d)
            @test code != 0 && occursin(text, out) && !occursin("Traceback", out)
        end
    end
    @testset "a run configuration cannot override the files" begin
        config = JSON.parsefile(joinpath(new.work, "relic", "run_config.json"))
        relic(c) = sh(`$(Base.julia_cmd()) --startup-file=no --project=$ROOT/environment/julia_analysis $RELIC/compute_relic_abundance.jl $(save(tempname(T), c)) $(new.work)/relic/a1/canonical_modes.csv $(tempname(T)) abundance`)
        half = deepcopy(config); half["input"]["kinetic_normalization"] = "legacy_c_half"
        code, out = relic(half); @test code != 0 && occursin("unsupported schema_version", out)
        full = deepcopy(half); full["input"]["kinetic_normalization_inferred"] = true; full["input"]["spectrum_settings"]["schema_version"] = V3
        code, out = relic(full); @test code != 0 && occursin("different kinetic normalizations", out)
        code, out = stages("unknown_key", save_tmp("unknown_key_list.json", spectra(c1)); steps=("prepare_from_spectra", "relic"),
            run=save_tmp("unknown_key.json", merge(JSON.parsefile(RUN), Dict("kinetic_normalization" => "legacy_c_half"))))
        @test code == [0, 1] && occursin("unknown key", out)
        # the theta stage reads the files again: a relic run relabelled as a whole is refused there
        work = joinpath(T, "historical"); mv(joinpath(work, "final_analysis"), joinpath(T, "kept_final_analysis"))
        path = joinpath(work, "relic", "run_config.json"); c = JSON.parsefile(path)
        merge!(c["input"], Dict("kinetic_normalization" => "sugra_c1", "kinetic_normalization_inferred" => false)); c["input"]["spectrum_settings"]["schema_version"] = V4
        save(path, c); code, out = stages("historical", ""; steps=("theta",))
        @test code == [1] && occursin("FAIL every spectrum has the kinetic normalization of the relic run", out)
    end
    @testset "solver in the convention of the spectra" begin
        if get(PATHS, "JULIA_VMM", "") == ""
            @test_broken false
        else
            repo = get(PATHS, "CYAX_REPO", ""); repo = repo == "" ? normpath(joinpath(ROOT, "..", "..")) : repo
            current = occursin("KINETIC_NORMALIZATION", read(joinpath(repo, "src", "CYAxiverse.jl"), String))
            conv, same, other = current ? ("sugra_c1", c1, old) : ("legacy_c_half", old, c1)
            verify(n, f) = stages(n, save_tmp("$(n)_list.json", spectra(f; vacuum=Dict("state" => "VERIFY"))); steps=("prepare_from_spectra", "relic"))
            a, b = asyncmap(x -> verify(x...), [("verify_same", same), ("verify_other", other)])
            @test a.codes == [0, 0] && b.codes == [1] && occursin("kinetic normalization mismatch", b.text)
            withenv("ALLOW_OTHER_CYAX_COMMIT" => "1") do
                r = verify("verify_other_override", other)
                @test r.codes == [1] && occursin("kinetic normalization mismatch", r.text)
            end
            scan = joinpath(T, "verify_same", "vacuum_check", "inertia_scan.jsonl")                       # a scan of the other convention
            out = joinpath(T, "foreign_scan"); list = save_tmp("foreign_list.json", spectra(other; vacuum=Dict("state" => "VERIFY")))
            code, text = sh(`$PY $ROOT/engine/input/build_input_from_spectra.py $list $out --inertia-scan $scan`)
            @test code != 0 && occursin("another kinetic normalization", text) && !ispath(out)
            # geometry cross-check: Kinv unchanged and C C' = inv(K_real), for the convention of the checkout
            data = joinpath(T, "crosscheck"); jsonl = joinpath(T, "crosscheck.jsonl")
            for (id, f) in zip(IDS, same); mkpath(joinpath(data, id)); cp(f, joinpath(data, id, "cyax.h5")); end
            depot = get(PATHS, "JULIA_VMM_DEPOT", "")
            code, text = sh(`$(PATHS["JULIA_VMM"]) --startup-file=no --project=$repo $ROOT/producers/geometry/julia_crosscheck.jl $jsonl`;
                CYAXIVERSE_DATA_DIR=data, (depot == "" ? () : (JULIA_DEPOT_PATH=depot,))...)
            rows = code == 0 ? JSON.parse.(readlines(jsonl)) : []
            @test length(rows) == 2 && all(r -> r["geometry_Kinv_equals_factored_Kinv"] && r["cholesky_residual"] <= 1e-12, rows)
            code == 0 || println(last(text, 2000))
            println("solver cases run with a $conv checkout")
        end
    end
end
