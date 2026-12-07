using CSV
using JSON
using Test

include(joinpath(@__DIR__, "..", "engine", "relic", "verifier_sampling.jl"))
include(joinpath(@__DIR__, "high_h11_fixture.jl"))

const RESEARCH_ROOT = normpath(joinpath(@__DIR__, ".."))
const VERIFIER = joinpath(RESEARCH_ROOT, "engine", "relic", "04_verify_relic_outputs.py")

function read_paths(path)
    values = Dict{String,String}()
    isfile(path) || return values
    for line in readlines(path)
        line = strip(line)
        (isempty(line) || startswith(line, '#') || !occursin('=', line)) && continue
        key, value = split(line, '='; limit = 2)
        values[strip(key)] = strip(strip(value), '"')
    end
    return values
end

const PATHS_FILE = get(ENV, "SHOROQ_PATHS", joinpath(RESEARCH_ROOT, "configs", "paths.env"))
const PATHS = read_paths(PATHS_FILE)
const PYTHON = get(ENV, "CYAX_VERIFIER_PYTHON", get(PATHS, "PYTHON", something(Sys.which("python3"), "")))
const JULIA = get(ENV, "JULIA_ANALYSIS", get(PATHS, "JULIA_ANALYSIS", something(Sys.which("julia"), "")))
const PREPARE = joinpath(RESEARCH_ROOT, "engine", "run_prepare_from_spectra.sh")
const RELIC = joinpath(RESEARCH_ROOT, "engine", "run_relic.sh")
const THETA = joinpath(RESEARCH_ROOT, "engine", "run_theta.sh")

isempty(PYTHON) && error("the public verifier regression requires python3 or CYAX_VERIFIER_PYTHON")
isempty(JULIA) && error("the public verifier regression requires julia or JULIA_ANALYSIS")

function verifier_command(output; julia = JULIA)
    config = joinpath(output, "run_config.json")
    return addenv(`$PYTHON -B $VERIFIER $output`,
                  "SHOROQ_RELIC_CONFIG" => config,
                  "JULIA_ANALYSIS" => julia)
end

function failed_verifier(output; julia = JULIA)
    log = joinpath(output, "negative_verifier.log")
    ok = open(log, "w") do io
        success(pipeline(verifier_command(output; julia = julia), stdout = io, stderr = io))
    end
    report = JSON.parsefile(joinpath(output, "validation", "production_verification.json"))
    return !ok, read(log, String), report
end

function failed_site_verifier(output)
    log = joinpath(output, "no_site_verifier.log")
    config = joinpath(output, "run_config.json")
    ok = open(log, "w") do io
        success(pipeline(addenv(`$PYTHON -S -B $VERIFIER $output`,
                                "SHOROQ_RELIC_CONFIG" => config), stdout = io, stderr = io))
    end
    report = JSON.parsefile(joinpath(output, "validation", "production_verification.json"))
    return !ok, read(log, String), report
end

function failed_theta_gate(output)
    work = dirname(output)
    kind = replace(basename(work), "_work" => "")
    relic_run = joinpath(dirname(work), "$(kind)_inputs", "run.json")
    log = joinpath(work, "logs", "theta_gate.log")
    ok = open(log, "w") do io
        success(pipeline(addenv(`bash $THETA`,
                                "SHOROQ_PATHS" => PATHS_FILE,
                                "WORK" => work,
                                "RELIC_RUN" => relic_run), stdout = io, stderr = io))
    end
    return !ok, read(log, String)
end

function run_public_stage(parent, kind)
    inputs = write_high_h11_inputs(parent, kind, RESEARCH_ROOT)
    work = joinpath(parent, String(kind) * "_work")
    base_env = Dict("SHOROQ_PATHS" => PATHS_FILE, "WORK" => work)
    run(addenv(`bash $PREPARE $(inputs.list_path)`, pairs(base_env)...))
    run(addenv(`bash $RELIC`, pairs(merge(base_env, Dict("RELIC_RUN" => inputs.run_path)))...))
    return joinpath(work, "relic")
end

function csv_mode_keys(output)
    path = joinpath(output, "validation", "B_stratified_sample_5MeV.csv")
    return Set((String(row.geometry_id), Int(row.h11), Int(row.mode_index), String(row.h11_bin))
               for row in CSV.File(path))
end

function report_mode_keys(report)
    rows = report["B_sample"]["5MeV"]["sampled_mode_witnesses"]
    return Set((String(row["geometry_id"]), Int(row["h11"]), Int(row["mode_index"]), String(row["h11_bin"]))
               for row in rows)
end

function report_geometry_ids(report)
    geometry = report["B_geometries"]["5MeV"]
    ids = String.(geometry["ids"])
    witnesses = String[row["geometry_id"] for row in geometry["sampled_geometry_witnesses"]]
    return ids, witnesses
end

function endpoint_witnesses(report, h11)
    witnesses = report["B_geometries"]["5MeV"]["sampled_geometry_witnesses"]
    return [(String(row["geometry_id"]), Int(row["number_of_modes"])) for row in witnesses if Int(row["h11"]) == h11]
end

@testset "bounded high-h11 verifier policy" begin
    @test h11_bin(51) == "51-100"
    @test h11_bin(100) == "51-100"
    @test h11_bin(101) == "101-150"
    @test h11_bin(451) == "451-500"
    @test h11_bin(500) == "451-500"
    @test h11_bin(501) == "501-550"

    labels, endpoints = sampling_policy([51, 100, 101, 184])
    @test labels[51] == "51-100"
    @test labels[184] == "151-200"
    @test endpoints == [184]

    labels, endpoints = sampling_policy([451, 491])
    @test labels[491] == "451-500"
    @test endpoints == [491]
end

@testset "public high-h11 verifier workflow" begin
    root = mktempdir()
    present = run_public_stage(root, :present)
    absent = run_public_stage(root, :absent)
    zero_only = run_public_stage(root, :zero_only)

    @test success(verifier_command(present))
    present_report = JSON.parsefile(joinpath(present, "validation", "production_verification.json"))
    @test present_report["all_pass"] === true
    @test csv_mode_keys(present) == report_mode_keys(present_report)
    present_ids, present_witness_ids = report_geometry_ids(present_report)
    @test Set(present_ids) == Set(present_witness_ids)
    @test sort(endpoint_witnesses(present_report, 491)) == sort([
        (_geometry_id(491, 1), 0), (_geometry_id(491, 6), 2)])
    @test csv_mode_keys(present) ⊇ Set([
        (_geometry_id(491, 6), 491, 489, "451-500"),
        (_geometry_id(491, 6), 491, 490, "451-500")])

    missing_dependency_failed, missing_dependency_log, missing_dependency_report = failed_site_verifier(present)
    @test missing_dependency_failed
    @test occursin("No module named", missing_dependency_log)
    @test missing_dependency_report["all_pass"] === false
    missing_gate_failed, missing_gate_log = failed_theta_gate(present)
    @test missing_gate_failed
    @test occursin("stage 4 verification did not pass", missing_gate_log)

    @test success(verifier_command(absent))
    absent_report = JSON.parsefile(joinpath(absent, "validation", "production_verification.json"))
    @test absent_report["all_pass"] === true
    @test csv_mode_keys(absent) == report_mode_keys(absent_report)
    absent_ids, absent_witness_ids = report_geometry_ids(absent_report)
    @test Set(absent_ids) == Set(absent_witness_ids)
    @test endpoint_witnesses(absent_report, 491) == []
    @test endpoint_witnesses(absent_report, 487) == [(_geometry_id(487, 3), 1)]
    @test endpoint_witnesses(absent_report, 483) == [(_geometry_id(483, 4), 0)]
    @test all(Int(row.h11) != 491 for row in CSV.File(joinpath(absent, "tables", "geometry_summary_5MeV.csv")))

    @test success(verifier_command(zero_only))
    zero_report = JSON.parsefile(joinpath(zero_only, "validation", "production_verification.json"))
    @test zero_report["all_pass"] === true
    @test isempty(report_mode_keys(zero_report))
    zero_ids, zero_witness_ids = report_geometry_ids(zero_report)
    @test zero_ids == [_geometry_id(491, 1)]
    @test zero_witness_ids == [_geometry_id(491, 1)]
    @test endpoint_witnesses(zero_report, 491) == [(_geometry_id(491, 1), 0)]

    master = joinpath(present, "tables", "master_modes_5MeV.csv")
    pristine_master = read(master, String)
    corrupt_high_h11_identity!(present)
    corrupt_failed, corrupt_log, corrupt_report = failed_verifier(present)
    @test corrupt_failed
    @test occursin("persisted mode h11 disagrees with its geometry", corrupt_log)
    @test corrupt_report["all_pass"] === false
    write(master, pristine_master)
    duplicate_high_h11_mode!(present)
    duplicate_failed, duplicate_log, duplicate_report = failed_verifier(present)
    @test duplicate_failed
    @test occursin("duplicate persisted mode key", duplicate_log)
    @test duplicate_report["all_pass"] === false
    write(master, pristine_master)

    wrapper = joinpath(root, "julia_without_endpoints")
    quoted_julia = replace(JULIA, "'" => "'\\''")
    open(wrapper, "w") do io
        write(io, "#!/bin/sh\nset -eu\n")
        write(io, "'$quoted_julia' \"\$@\" | sed '/^ENDPOINTS[[:space:]]/d'\n")
    end
    chmod(wrapper, 0o755)
    incomplete_failed, incomplete_log, incomplete_report = failed_verifier(present; julia = wrapper)
    @test incomplete_failed
    @test occursin("exactly one ENDPOINTS record", incomplete_log)
    @test incomplete_report["all_pass"] === false

    bad_bins_wrapper = joinpath(root, "julia_bad_bins")
    tab = '\t'
    awk_script = "BEGIN { FS = OFS = \"$(tab)\" } " *
                 "\$1 == \"BIN\" && (\$2 == \"100\" || \$2 == \"101\") " *
                 "{ \$3 = \"75-124\" } { print }"
    open(bad_bins_wrapper, "w") do io
        write(io, "#!/bin/sh\nset -eu\n")
        write(io, "'$quoted_julia' \"\$@\" | awk '", awk_script, "'\n")
    end
    chmod(bad_bins_wrapper, 0o755)
    bad_bins_failed, bad_bins_log, bad_bins_report = failed_verifier(present; julia = bad_bins_wrapper)
    @test bad_bins_failed
    @test occursin("response validator", bad_bins_log)
    @test bad_bins_report["all_pass"] === false
end
