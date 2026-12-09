const _CYAX252_A1_TMPDIR = get(ENV, "CYAX252_STEP3_TMPDIR", "")
isempty(_CYAX252_A1_TMPDIR) &&
    throw(ArgumentError("CYAX252_STEP3_TMPDIR must be set before loading the A1 harness"))

if !isdefined(@__MODULE__, :Cyax252Step3)
    include(joinpath(@__DIR__, "step3.jl"))
end

module Cyax252A1Harness

using Dates
using Nemo
using SHA
using ..Cyax252Step3

const S3 = Cyax252Step3
const WP = S3.WP
const WORK_ID = "CYAX-0252-GATE-A1-001"
const HARNESS_SCHEMA = "cyax-0252-a1-harness-v1"
const TABLE_OBJECT_SCHEMA = "cyax-0252-a1-table-object-v1"
const BUILD_RECORD_SCHEMA = "cyax-0252-a1-build-record-v1"
const GRANT_RECORD_SCHEMA = "cyax-0252-a1-run-grant-v1"
const INPUT_MANIFEST_SCHEMA = "cyax-0252-a1-input-manifest-v2"
const CHECK_RECORD_SCHEMA = "cyax-0252-a1-check-v2"
const JOINT_VERDICT_SCHEMA = "cyax-0252-a1-joint-verdict-v2"
const CUSTODY_RECORD_SCHEMA = "cyax-0252-a1-grant1-custody-v1"
const GRANT_EXPIRY_CEILING = "2027-01-08T23:59:59Z"
const GRANT1_SCOPE = "grant1-build-qualify"
const GRANT2_SCOPE = "grant2-checks-verdict"
const LOCKED_SOURCE_FILES = (
    "scripts/cyax252_step2a/w_program.jl",
    "scripts/cyax252_step3/core.jl",
    "scripts/cyax252_step3/json.jl",
    "scripts/cyax252_step3/kernel.jl",
    "scripts/cyax252_step3/npz.jl",
    "scripts/cyax252_step3/prepare_pycall_validation.jl",
    "scripts/cyax252_step3/run_superrad_pycall_validation_frozen.jl",
    "scripts/cyax252_step3/runtime_env.jl",
    "scripts/cyax252_step3/step3.jl",
    "scripts/cyax252_step3/superrad.jl",
    "scripts/cyax252_step3/superrad_pycall_harness.jl",
    "test/cyax252_step3.jl")
const A1_ADDITIVE_FILES = (
    "scripts/cyax252_step3/a1_harness.jl",
    "scripts/cyax252_step3/a1_build_qualify.jl",
    "scripts/cyax252_step3/a1_run_checks.jl",
    "test/cyax252_a1_harness.jl")
const A1_BOUND_FILES = (LOCKED_SOURCE_FILES..., A1_ADDITIVE_FILES...)
const BigRational = Rational{BigInt}
const GRANT1_PHASES = (
    "launcher_start", "runtime_load", "pre_entry_checks",
    "input_and_geometry_verification", "table_build_start", "table_build_end",
    "table_digest_freeze", "fixture_and_seam_qualification",
    "evidence_custody_handoff", "exit")
const GRANT2_PHASES = (
    "launcher_start", "runtime_load", "pre_entry_checks",
    "input_and_geometry_verification", "frozen_table_digest_verification",
    "A1-1", "A1-3", "A1-2", "A1-4", "A1-5", "A1-6", "A1-7", "A1-8",
    "NB-4_distinct_coverage_count", "tallies", "verdict_write", "exit")
const A1_CHECK_IDS = ("A1-1", "A1-2", "A1-3", "A1-4", "A1-5", "A1-6", "A1-7", "A1-8")
const A1_DIAGNOSTIC_STATUSES = (
    :DIAGNOSTIC_PASS, :DIAGNOSTIC_FAIL, :DIAGNOSTIC_REFERENCE_LIMITED,
    :DIAGNOSTIC_UNAVAILABLE, :DIAGNOSTIC_UNGATED,
    :DIAGNOSTIC_TECHNICAL_FAILURE, :DIAGNOSTIC_NOT_RUN)
const A1_IDENTITY_FIELDS = (
    "superrad_code", "superrad_data", "y_map", "kernel_config",
    "builder", "recipe", "node_list")
const A1_SPINS = BigRational[
    60//100, 66//100, 72//100, 78//100, 84//100, 90//100, 96//100]
const A1_NODE_ALPHAS = BigRational[
    20//1000, 25//1000, 30//1000, 35//1000, 40//1000, 45//1000,
    50//1000, 55//1000, 60//1000, 65//1000, 70//1000]
const A1_SEAM_ALPHAS = BigRational[50//1000, 60//1000, 70//1000]
const A1_MIDPOINT_SPINS = BigRational[
    63//100, 69//100, 75//100, 81//100, 87//100, 93//100]
const A1_GRID_ALPHAS = BigRational[50//1000, 60//1000, 70//1000,
                                   80//1000, 90//1000, 100//1000]
const A1_HELDOUT_ALPHAS = BigRational[
    225//10000, 275//10000, 325//10000, 375//10000, 425//10000,
    475//10000, 525//10000, 575//10000, 625//10000, 675//10000]
const A1_BLIND_COORDINATE = (BigInt(85)//BigInt(1000), BigInt(9725)//BigInt(10000))

export A1Error, A1Point, A1RateComparison, A1SeamComparison,
       A1GridComparison, A1NodeResidual, A1HeldoutComparison,
       A1CoverageCoordinate, A1CheckResult, PhaseRecorder,
       exact_rational, relative_to_reference, a1_check_1, a1_check_2,
       a1_check_3, a1_check_4, a1_check_5, a1_check_6, a1_check_7,
       a1_check_8, nb4_coverage, joint_verdict, verify_asset_bytes,
       verify_geometry_role, begin_phase_log, record_phase!, with_phase!,
       write_record!, read_verified_bytes, relative_reference,
       table_object_bytes, load_verified_table, validate_cli_args,
       frozen_a1_memberships, grant1_main, grant2_main

struct A1Error <: Exception
    category::Symbol
    detail::String
end
Base.showerror(io::IO, err::A1Error) = print(io, err.category, ": ", err.detail)

function exact_rational(value)
    if value isa Rational
        return BigRational(BigInt(numerator(value)), BigInt(denominator(value)))
    elseif value isa AbstractDict
        Set(keys(value)) == Set(("numerator", "denominator")) ||
            throw(A1Error(:INVALID_RATIONAL, "rational record fields differ"))
        numerator_text = value["numerator"]
        denominator_text = value["denominator"]
        numerator_text isa AbstractString && denominator_text isa AbstractString ||
            throw(A1Error(:INVALID_RATIONAL, "rational record values must be strings"))
        occursin(r"^(?:0|-?[1-9][0-9]*)$", numerator_text) &&
            occursin(r"^[1-9][0-9]*$", denominator_text) ||
            throw(A1Error(:INVALID_RATIONAL, "rational record integers are not canonical"))
        numerator_value = parse(BigInt, numerator_text)
        denominator_value = parse(BigInt, denominator_text)
        gcd(abs(numerator_value), denominator_value) == 1 ||
            throw(A1Error(:INVALID_RATIONAL, "rational record must be reduced"))
        return numerator_value // denominator_value
    elseif value isa Integer
        return BigInt(value) // BigInt(1)
    elseif value isa AbstractString
        text = String(value)
        if occursin('/', text)
            parts = split(text, '/'; keepempty=true)
            length(parts) == 2 && all(part -> occursin(r"^-?(0|[1-9][0-9]*)$", part), parts) ||
                throw(A1Error(:INVALID_RATIONAL, "fraction token is not canonical"))
            denominator_value = parse(BigInt, parts[2])
            denominator_value > 0 ||
                throw(A1Error(:INVALID_RATIONAL, "fraction denominator must be positive"))
            return parse(BigInt, parts[1]) // denominator_value
        end
        matched = match(r"^(-?)(0|[1-9][0-9]*)(?:\.([0-9]+))?$", text)
        isnothing(matched) &&
            throw(A1Error(:INVALID_RATIONAL, "decimal token is not fixed-point"))
        fractional = something(matched.captures[3], "")
        digits = string(matched.captures[2], fractional)
        sign = matched.captures[1] == "-" ? -1 : 1
        return (BigInt(sign) * parse(BigInt, digits)) // (BigInt(10)^length(fractional))
    end
    throw(A1Error(:INVALID_RATIONAL, "value must be an exact rational or fixed-point string"))
end

function _canonical_record_rational(value)
    value isa AbstractDict ||
        throw(A1Error(:INVALID_RATIONAL,
                      "harness rational records require canonical numerator/denominator fields"))
    return exact_rational(value)
end

struct A1Point
    id::String
    alpha::BigRational
    spin::BigRational
    memberships::Vector{String}
    function A1Point(id::AbstractString, alpha, spin, memberships)
        isempty(id) && throw(ArgumentError("A1 point identity must not be empty"))
        a = exact_rational(alpha)
        s = exact_rational(spin)
        a > 0 || throw(ArgumentError("A1 alpha must be positive"))
        0 <= s < 1 || throw(ArgumentError("A1 spin must lie in [0,1)"))
        labels = sort!(unique!(String.(collect(memberships))))
        isempty(labels) && throw(ArgumentError("A1 point must retain at least one membership"))
        new(String(id), a, s, labels)
    end
end

struct A1RateComparison
    id::String
    status::Symbol
    production_w::Any
    reference_w::Any
    membership::String
    diagnosis::Symbol
end
function A1RateComparison(id::AbstractString, status::Symbol, production_w,
                          reference_w, membership::AbstractString;
                          diagnosis::Symbol=(status == :present ? :none : :REFERENCE_LIMITED))
    return A1RateComparison(String(id), status, production_w, reference_w,
                            String(membership), diagnosis)
end

struct A1SeamComparison
    id::String
    status::Symbol
    w_superrad::Any
    w_low_r::Any
    kernel_margin::Any
    diagnosis::Symbol
end
function A1SeamComparison(id::AbstractString, status::Symbol, w_superrad,
                          w_low_r, kernel_margin; diagnosis::Symbol=:none)
    return A1SeamComparison(String(id), status, w_superrad, w_low_r,
                            kernel_margin, diagnosis)
end

struct A1GridComparison
    id::String
    alpha::BigRational
    spin::BigRational
    status::Symbol
    w_production::Any
    w_kernel::Any
    omega_production::Any
    omega_kernel::Any
    high_spin_provenance_ok::Bool
    diagnosis::Symbol
end
function A1GridComparison(id::AbstractString, alpha, spin, status::Symbol,
                          w_production, w_kernel, omega_production,
                          omega_kernel; high_spin_provenance_ok::Bool=true,
                          diagnosis::Symbol=:none)
    return A1GridComparison(String(id), exact_rational(alpha), exact_rational(spin),
        status, w_production, w_kernel, omega_production, omega_kernel,
        high_spin_provenance_ok, diagnosis)
end

struct A1NodeResidual
    id::String
    alpha::BigRational
    spin::BigRational
    status::Symbol
    production_w::Any
    nlo_w::Any
    kernel_margin::Any
    low_side_reconstruction::Any
    low_side_vs_fit::Any
    low_side_vs_nlo::Any
    kernel_w::Any
    gm_omega::Any
    kernel_w_over_mu::Any
    diagnosis::Symbol
end
function A1NodeResidual(id::AbstractString, alpha, spin, status::Symbol,
                        production_w, nlo_w, kernel_margin;
                        low_side_reconstruction=nothing, low_side_vs_fit=nothing,
                        low_side_vs_nlo=nothing, kernel_w=nothing, gm_omega=nothing,
                        kernel_w_over_mu=nothing,
                        diagnosis::Symbol=(status == :QUALIFIED ? :none : :REFERENCE_LIMITED))
    return A1NodeResidual(String(id), exact_rational(alpha), exact_rational(spin),
        status, production_w, nlo_w, kernel_margin, low_side_reconstruction,
        low_side_vs_fit, low_side_vs_nlo, kernel_w, gm_omega, kernel_w_over_mu,
        diagnosis)
end

struct A1HeldoutComparison
    id::String
    alpha::BigRational
    spin::BigRational
    status::Symbol
    interpolated_r::Any
    reference_r::Any
    diagnosis::Symbol
end
function A1HeldoutComparison(id::AbstractString, alpha, spin, status::Symbol,
                             interpolated_r, reference_r;
                             diagnosis::Symbol=(status == :present ? :none : :REFERENCE_LIMITED))
    return A1HeldoutComparison(String(id), exact_rational(alpha), exact_rational(spin),
                               status, interpolated_r, reference_r, diagnosis)
end

struct A1CoverageCoordinate
    id::String
    alpha::BigRational
    spin::BigRational
    memberships::Vector{String}
    presence::Symbol
end
function A1CoverageCoordinate(id::AbstractString, alpha, spin,
                              memberships, presence::Symbol)
    presence in (:present, :reference_limited, :absent) ||
        throw(ArgumentError("coverage presence must be present, reference_limited, or absent"))
    labels = sort!(unique!(String.(collect(memberships))))
    isempty(labels) && throw(ArgumentError("coverage coordinate needs a membership"))
    return A1CoverageCoordinate(String(id), exact_rational(alpha), exact_rational(spin),
                                labels, presence)
end

struct A1CheckResult
    id::String
    status::Symbol
    details::Dict{String,Any}
end

function _check_result(id::AbstractString, status::Symbol; details...)
    status in (:PASS, :FAIL, :UNAVAILABLE, :UNGATED, :NOT_RUN,
               A1_DIAGNOSTIC_STATUSES...) ||
        throw(ArgumentError("invalid A1 check status"))
    return A1CheckResult(String(id), status,
        Dict{String,Any}(String(key) => _json_safe(value) for (key, value) in pairs(details)))
end

function _finite_number(value)
    value === nothing && return false
    value isa Nemo.ArbFieldElem && return Nemo.isfinite(value)
    value isa Nemo.AcbFieldElem && return Nemo.isfinite(value)
    return value isa Real && isfinite(value)
end

function relative_to_reference(observed, reference)
    (_finite_number(observed) && _finite_number(reference) && !iszero(reference)) ||
        return nothing
    return abs(observed / reference - 1)
end

function _relative_difference(left, right)
    (_finite_number(left) && _finite_number(right)) || return nothing
    if left isa Nemo.ArbFieldElem || right isa Nemo.ArbFieldElem
        field = left isa Nemo.ArbFieldElem ? parent(left) : parent(right)
        left_ball, right_ball = S3._arb(field, left), S3._arb(field, right)
        denominator = S3._max_enclosed(abs(left_ball), abs(right_ball))
        (Nemo.isfinite(denominator) && !Nemo.is_zero(denominator)) || return nothing
        return abs(left_ball - right_ball) / denominator
    end
    denominator = max(abs(left), abs(right))
    (isfinite(denominator) && denominator > 0) || return nothing
    return abs(left - right) / denominator
end

function _valid_sha(value)
    value isa AbstractString && occursin(r"^[0-9a-f]{64}$", value)
end

function _json_safe(value)
    value === nothing && return nothing
    value isa Bool && return value
    value isa BigInt && return string(value)
    value isa Integer && return value
    value isa Symbol && return String(value)
    value isa AbstractString && return String(value)
    value isa Rational && return Dict{String,String}(
        "numerator" => string(numerator(value)),
        "denominator" => string(denominator(value)))
    value isa Nemo.ArbFieldElem && return S3.canonical_scalar(value)
    value isa Nemo.AcbFieldElem && return S3.canonical_scalar(value)
    value isa AbstractFloat && return repr(value)
    value isa NamedTuple && return Dict{String,Any}(String(k) => _json_safe(v)
                                                   for (k, v) in pairs(value))
    value isa AbstractDict && return Dict{String,Any}(String(k) => _json_safe(v)
                                                       for (k, v) in value)
    value isa Tuple && return Any[_json_safe(item) for item in value]
    value isa AbstractVector && return Any[_json_safe(item) for item in value]
    throw(A1Error(:UNSERIALIZABLE_RECORD_VALUE, "record contains an unsupported value"))
end

function _assert_path_free(value)
    if value isa AbstractString
        text = String(value)
        (isabspath(text) || occursin(r"^[A-Za-z]:[\\/]", text) || startswith(text, "\\\\")) &&
            throw(A1Error(:PRIVATE_PATH_IN_RECORD, "records must use root-relative references"))
    elseif value isa AbstractDict
        foreach(_assert_path_free, values(value))
    elseif value isa Tuple || value isa AbstractVector
        foreach(_assert_path_free, value)
    end
    return nothing
end

function _sha256_bytes(bytes::AbstractVector{UInt8})
    return bytes2hex(SHA.sha256(bytes))
end

function _sha256_file(path::AbstractString)
    isfile(path) || throw(A1Error(:INPUT_UNAVAILABLE, "required input file is unavailable"))
    open(path, "r") do io
        return bytes2hex(SHA.sha256(io))
    end
end

function _sync_file(io::IO)
    flush(io)
    status = ccall(:fsync, Cint, (Base.RawFD,), Base.fd(io))
    status == 0 || throw(A1Error(:OUTPUT_SYNC_FAILED, "output sync failed"))
    return nothing
end

function _write_exclusive(path::AbstractString, bytes::AbstractVector{UInt8})
    ispath(path) && throw(A1Error(:OUTPUT_EXISTS, "refusing to replace an existing output"))
    mkpath(dirname(path))
    flags = Base.JL_O_WRONLY | Base.JL_O_CREAT | Base.JL_O_EXCL
    fd = ccall(:open, Cint, (Cstring, Cint, Cuint), String(path), Cint(flags), Cuint(0o600))
    fd >= 0 || throw(A1Error(:OUTPUT_CREATE_FAILED, "exclusive output creation failed"))
    io = Base.fdio(String(path), fd, true)
    try
        write(io, bytes)
        _sync_file(io)
    finally
        close(io)
    end
    chmod(String(path), 0o600)
    return nothing
end

function _append_synced(path::AbstractString, bytes::AbstractVector{UInt8})
    mkpath(dirname(path))
    open(path, "a") do io
        write(io, bytes)
        _sync_file(io)
    end
    return nothing
end

function _safe_relative_path(value::AbstractString)
    path = String(value)
    isempty(path) && throw(A1Error(:INVALID_RELATIVE_PATH, "relative path is empty"))
    isabspath(path) && throw(A1Error(:INVALID_RELATIVE_PATH, "absolute input paths are not accepted"))
    normalized = normpath(path)
    (normalized == ".." || startswith(normalized, string("..", Base.Filesystem.path_separator))) &&
        throw(A1Error(:INVALID_RELATIVE_PATH, "relative path escapes its declared root"))
    return normalized
end

function _root_path(root::AbstractString)
    isempty(root) && throw(A1Error(:ROOT_UNAVAILABLE, "runtime root is required"))
    absolute = abspath(normpath(String(root)))
    islink(absolute) && throw(A1Error(:ROOT_SYMLINK, "runtime root must not be a symlink"))
    return absolute
end

function _safe_join(root::AbstractString, relative::AbstractString)
    base = _root_path(root)
    rel = _safe_relative_path(relative)
    path = normpath(joinpath(base, rel))
    relpath(path, base) == ".." || startswith(relpath(path, base), string("..", Base.Filesystem.path_separator)) ?
        throw(A1Error(:INVALID_RELATIVE_PATH, "relative path escapes its declared root")) : nothing
    current = base
    for component in split(rel, Base.Filesystem.path_separator)
        isempty(component) && continue
        current = joinpath(current, component)
        islink(current) && throw(A1Error(:SYMLINK_PATH, "runtime paths must not traverse symlinks"))
    end
    return path
end

function relative_reference(root::AbstractString, path::AbstractString)
    base = _root_path(root)
    target = abspath(normpath(String(path)))
    relative = relpath(target, base)
    (relative == ".." || startswith(relative, string("..", Base.Filesystem.path_separator))) &&
        throw(A1Error(:PATH_OUTSIDE_ROOT, "record reference is outside its declared root"))
    return replace(relative, '\\' => '/')
end

function write_record!(root::AbstractString, relative::AbstractString, value)
    safe = _safe_relative_path(relative)
    safe_value = _json_safe(value)
    _assert_path_free(safe_value)
    bytes = S3._canonical_json_bytes(safe_value)
    _write_exclusive(_safe_join(root, safe), vcat(bytes, UInt8('\n')))
    return _sha256_bytes(vcat(bytes, UInt8('\n')))
end

function read_verified_bytes(path::AbstractString, expected_sha256::AbstractString,
                             label::AbstractString)
    _valid_sha(expected_sha256) || throw(A1Error(:INVALID_IDENTITY, string(label, " digest is invalid")))
    isfile(path) || throw(A1Error(:INPUT_UNAVAILABLE, string(label, " is unavailable")))
    bytes = read(path)
    _sha256_bytes(bytes) == expected_sha256 ||
        throw(A1Error(:IDENTITY_MISMATCH, string(label, " digest differs")))
    return bytes
end

function _utc_string(now_function::Function)
    value = String(now_function())
    occursin(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$", value) ||
        throw(A1Error(:INVALID_TIMESTAMP, "timestamp must be UTC RFC3339 seconds"))
    return value
end

mutable struct PhaseRecorder
    grant::String
    run_id::String
    event_path::String
    now_function::Function
    sequence::Int
    events::Vector{Dict{String,Any}}
    phase_index::Int
    open_phase::Union{Nothing,String}
end

function begin_phase_log(output_root::AbstractString, grant::AbstractString,
                         run_id::AbstractString; now::Function=() ->
        Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SS") * "Z")
    grant in ("grant1", "grant2") || throw(ArgumentError("grant must be grant1 or grant2"))
    occursin(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", run_id) && run_id ∉ (".", "..") ||
        throw(A1Error(:INVALID_RUN_ID, "run identity is invalid"))
    root = _root_path(output_root)
    ispath(root) && throw(A1Error(:OUTPUT_EXISTS, "run output root already exists"))
    mkpath(root)
    recorder = PhaseRecorder(String(grant), String(run_id),
                             joinpath(root, "events", string(grant, ".jsonl")),
                             now, 0, Dict{String,Any}[], 0, nothing)
    return recorder
end

function resume_phase_log(bootstrap; now::Function=() ->
        Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SS") * "Z")
    grant = String(bootstrap.grant)
    run_id = String(bootstrap.run_id)
    phase_order = grant == "grant1" ? GRANT1_PHASES : GRANT2_PHASES
    events = Dict{String,Any}[Dict{String,Any}(String(k) => v for (k, v) in event)
                              for event in bootstrap.events]
    isempty(events) && throw(A1Error(:INVALID_PHASE_LOG, "launcher bootstrap has no events"))
    expected = ("launcher_start", "launcher_start", "runtime_load")
    length(events) == 4 &&
        [event["phase"] for event in events[1:3]] == collect(expected) &&
        events[1]["outcome"] == "STARTED" && events[2]["outcome"] == "COMPLETE" &&
        events[3]["outcome"] == "STARTED" && events[4]["outcome"] == "COMPLETE" ||
        throw(A1Error(:INVALID_PHASE_LOG, "launcher bootstrap phase sequence differs"))
    all(event["grant"] == grant && event["run_id"] == run_id &&
        event["schema"] == HARNESS_SCHEMA for event in events) ||
        throw(A1Error(:INVALID_PHASE_LOG, "launcher bootstrap identity differs"))
    event_path = joinpath(String(bootstrap.output_root), "events", string(grant, ".jsonl"))
    isfile(event_path) || throw(A1Error(:INVALID_PHASE_LOG, "launcher phase log is missing"))
    return PhaseRecorder(grant, run_id, event_path, now, length(events), events,
                         findfirst(==("runtime_load"), phase_order), nothing)
end

function record_phase!(recorder::PhaseRecorder, phase::AbstractString,
                       outcome::Symbol; exit_status=nothing, started_utc=nothing)
    outcome in (:STARTED, :COMPLETE, :FAILED, :REFUSED) ||
        throw(ArgumentError("invalid phase outcome"))
    phase_order = recorder.grant == "grant1" ? GRANT1_PHASES : GRANT2_PHASES
    phase_index = findfirst(==(String(phase)), phase_order)
    isnothing(phase_index) &&
        throw(A1Error(:INVALID_PHASE, "phase is not in the frozen grant sequence"))
    if outcome == :STARTED
        isnothing(recorder.open_phase) ||
            throw(A1Error(:PHASE_ALREADY_OPEN, "a phase is already in progress"))
        phase_index > recorder.phase_index ||
            throw(A1Error(:PHASE_ORDER, "phase is repeated or out of order"))
    else
        recorder.open_phase == String(phase) ||
            throw(A1Error(:PHASE_NOT_OPEN, "terminal outcome does not match the open phase"))
    end
    if phase == "exit" && outcome != :STARTED
        exit_status isa Integer ||
            throw(A1Error(:EXIT_STATUS_REQUIRED, "exit phase requires an integer exit status"))
    elseif !isnothing(exit_status)
        throw(A1Error(:INVALID_EXIT_STATUS, "exit status is valid only on the exit phase"))
    end
    timestamp = _utc_string(recorder.now_function)
    recorder.sequence += 1
    record = Dict{String,Any}(
        "schema" => HARNESS_SCHEMA,
        "sequence" => recorder.sequence,
        "grant" => recorder.grant,
        "run_id" => recorder.run_id,
        "phase" => String(phase),
        "outcome" => String(outcome),
        "timestamp_utc" => timestamp)
    isnothing(started_utc) || (record["started_utc"] = String(started_utc))
    isnothing(exit_status) || (record["exit_status"] = Int(exit_status))
    _assert_path_free(record)
    bytes = vcat(S3._canonical_json_bytes(record), UInt8('\n'))
    _append_synced(recorder.event_path, bytes)
    push!(recorder.events, record)
    if outcome == :STARTED
        recorder.phase_index = phase_index
        recorder.open_phase = String(phase)
    else
        recorder.open_phase = nothing
    end
    return timestamp
end

function with_phase!(action::Function, recorder::PhaseRecorder, phase::AbstractString;
                     exit_status::Union{Nothing,Integer}=nothing,
                     refused_on_error::Bool=false)
    started = record_phase!(recorder, phase, :STARTED)
    try
        value = action()
        terminal_status = phase == "exit" ? something(exit_status, 0) : nothing
        record_phase!(recorder, phase, :COMPLETE; started_utc=started,
                      exit_status=terminal_status)
        return value
    catch err
        terminal_status = phase == "exit" ? 1 : nothing
        outcome = refused_on_error ? :REFUSED : :FAILED
        record_phase!(recorder, phase, outcome; started_utc=started,
                      exit_status=terminal_status)
        rethrow(err)
    end
end

function verify_asset_bytes(role::AbstractString, compressed::AbstractVector{UInt8},
                            expected_compressed_sha256::AbstractString,
                            expected_plain_sha256::AbstractString,
                            decompress::Function; destination=nothing)
    _valid_sha(expected_compressed_sha256) && _valid_sha(expected_plain_sha256) ||
        throw(A1Error(:INVALID_IDENTITY, "asset digests must be lowercase SHA-256"))
    compressed_sha256 = _sha256_bytes(compressed)
    compressed_sha256 == expected_compressed_sha256 ||
        throw(A1Error(:COMPRESSED_IDENTITY_MISMATCH,
                      string(role, " compressed digest differs")))
    plain = decompress(compressed)
    plain isa AbstractVector{UInt8} ||
        throw(A1Error(:INVALID_DECOMPRESSOR_RESULT, "decompressor must return bytes"))
    plain_sha256 = _sha256_bytes(plain)
    plain_sha256 == expected_plain_sha256 ||
        throw(A1Error(:PLAIN_IDENTITY_MISMATCH, string(role, " plain digest differs")))
    if !isnothing(destination)
        path = String(destination)
        _write_exclusive(path, plain)
    end
    return (role=String(role), compressed_sha256, plain_sha256,
            bytes=Vector{UInt8}(plain))
end

const GEOMETRY_ASSETS = (
    wr=(relative_path="team-evidence/superrad-geometry-v1/wr-020fb72302faafc7f24ac66059efc9a90a569294ba4c1d3ccbaf11f11ad3efc0.cyaxt.zst",
        compressed_sha256="50a4c48dae910afb5652711717b159d2d54bc78636f2e849a523e8e419621f93",
        plain_sha256="020fb72302faafc7f24ac66059efc9a90a569294ba4c1d3ccbaf11f11ad3efc0"),
    wi=(relative_path="team-evidence/superrad-geometry-v1/wi-39412e30852dfe5935eacd8eacfb2ad01881cb6bbf9dfa93b71468673e3e7151.cyaxt.zst",
        compressed_sha256="9a1fabc35b82dbf52360d0c2f5634197e276c2acfeffc5263e30955f21edb085",
        plain_sha256="39412e30852dfe5935eacd8eacfb2ad01881cb6bbf9dfa93b71468673e3e7151"))

function _zstd_binary()
    requested = get(ENV, "CYAX252_ZSTD", "")
    executable = isempty(requested) ? Sys.which("zstd") : requested
    (isnothing(executable) || isempty(String(executable)) || !isfile(executable)) &&
        throw(A1Error(:DECOMPRESSOR_UNAVAILABLE, "Zstandard executable is unavailable"))
    return String(executable)
end

function _zstd_decompress(compressed::AbstractVector{UInt8}, scratch_root::AbstractString)
    executable = _zstd_binary()
    scratch = _root_path(scratch_root)
    isdir(scratch) || throw(A1Error(:SCRATCH_UNAVAILABLE, "scratch root is unavailable"))
    mktempdir(scratch) do directory
        input = joinpath(directory, "asset.zst")
        output = joinpath(directory, "asset.cyaxt")
        write(input, compressed)
        command = Cmd([executable, "-q", "-d", "-c", input])
        try
            run(pipeline(command, stdout=output, stderr=devnull))
        catch
            throw(A1Error(:DECOMPRESSION_FAILED, "Zstandard decompression failed"))
        end
        return read(output)
    end
end

function _verify_geometry_asset(role::Symbol, ledger_root::AbstractString,
                                scratch_root::AbstractString, asset;
                                decompress::Function=bytes -> _zstd_decompress(bytes, scratch_root))
    archive_path = _safe_join(ledger_root, asset.relative_path)
    compressed = read(archive_path)
    destination = _safe_join(scratch_root, string("geometry/", role, ".cyaxt"))
    verified = verify_asset_bytes(String(role), compressed, asset.compressed_sha256,
        asset.plain_sha256, decompress; destination)
    return (role=String(role), relative_path=asset.relative_path,
            scratch_reference=string("geometry/", role, ".cyaxt"),
            compressed_sha256=verified.compressed_sha256,
            plain_sha256=verified.plain_sha256, bytes=verified.bytes)
end

function verify_geometry_role(role::Symbol, ledger_root::AbstractString,
                              scratch_root::AbstractString; decompress::Function=
        bytes -> _zstd_decompress(bytes, scratch_root))
    hasproperty(GEOMETRY_ASSETS, role) ||
        throw(A1Error(:INVALID_GEOMETRY_ROLE, "geometry role is not bound"))
    return _verify_geometry_asset(role, ledger_root, scratch_root,
        getproperty(GEOMETRY_ASSETS, role); decompress)
end

function _failed_items(tolerance::Function, items)
    results = Any[]
    failures = 0
    unavailable = 0
    for item in items
        status = hasproperty(item, :status) ? getproperty(item, :status) : :present
        id = hasproperty(item, :id) ? String(getproperty(item, :id)) : string(length(results) + 1)
        diagnosis = hasproperty(item, :diagnosis) ? String(getproperty(item, :diagnosis)) : "none"
        result = tolerance(item)
        if status != :present || isnothing(result)
            unavailable += 1
            push!(results, (id=id, status="UNAVAILABLE", relative_error=result, diagnosis))
        elseif isnothing(result.passed)
            unavailable += 1
            push!(results, (id=id, status="AMBIGUOUS", relative_error=result.error,
                            limit=result.limit, diagnosis=result.diagnosis))
        else
            passed = result.passed
            failures += passed ? 0 : 1
            push!(results, (id=id, status=passed ? "PASS" : "FAIL",
                            relative_error=result.error, limit=result.limit, diagnosis))
        end
    end
    return results, failures, unavailable
end

function a1_check_1(expected::AbstractDict, observed::AbstractDict;
                    expected_table_sha256, recorded_table_sha256,
                    consumed_table_sha256)
    mismatches = String[]
    for key in A1_IDENTITY_FIELDS
        wanted = get(expected, key, nothing)
        actual = get(observed, key, nothing)
        (_valid_sha(wanted) && _valid_sha(actual) && wanted == actual) || push!(mismatches, key)
    end
    table_values = (expected_table_sha256, recorded_table_sha256, consumed_table_sha256)
    all(_valid_sha, table_values) && length(unique(table_values)) == 1 ||
        push!(mismatches, "first_build_table_digest")
    unique!(mismatches)
    return _check_result("A1-1", isempty(mismatches) ? :PASS : :FAIL;
        mismatches, table_sha256=_valid_sha(consumed_table_sha256) ? consumed_table_sha256 : nothing)
end

function a1_check_2(fit_comparisons::AbstractVector,
                     nlo_comparisons::AbstractVector;
                     fit_limit=BigInt(2)//BigInt(100),
                     nlo_limit=BigInt(5)//BigInt(100),
                     expected_fit_count::Union{Nothing,Integer}=1899,
                     expected_nlo_count::Union{Nothing,Integer}=77,
                     census_root_supplementary_comparison::AbstractString="NONE_BOUND")
    allunique([String(item.id) for item in fit_comparisons]) &&
        allunique([String(item.id) for item in nlo_comparisons]) ||
        throw(A1Error(:DUPLICATE_COMPARISON_ID, "A1-2 comparison identities must be unique"))
    fit, fit_fail, fit_unavailable = _failed_items(fit_comparisons) do item
        error_value = relative_to_reference(item.production_w, item.reference_w)
        (isnothing(error_value) ? nothing :
         _bound_decision(error_value, fit_limit))
    end
    nlo, nlo_fail, nlo_unavailable = _failed_items(nlo_comparisons) do item
        error_value = relative_to_reference(item.production_w, item.reference_w)
        (isnothing(error_value) ? nothing :
         _bound_decision(error_value, nlo_limit))
    end
    fit_count_ok = isnothing(expected_fit_count) || length(fit_comparisons) == expected_fit_count
    nlo_count_ok = isnothing(expected_nlo_count) || length(nlo_comparisons) == expected_nlo_count
    status = fit_fail == 0 && nlo_fail == 0 && fit_unavailable == 0 &&
             nlo_unavailable == 0 && fit_count_ok && nlo_count_ok ? :PASS : :FAIL
    return _check_result("A1-2", status;
        superrad_fit=(results=fit, count=length(fit), failed=fit_fail,
                      unavailable=fit_unavailable, expected_count=expected_fit_count),
        nlo=(results=nlo, count=length(nlo), failed=nlo_fail,
             unavailable=nlo_unavailable, expected_count=expected_nlo_count),
        census_root_supplementary_comparison)
end

function a1_check_3(seam_comparisons::AbstractVector;
                    reference_limit=BigInt(1)//BigInt(100),
                    b_int=BigInt(1)//BigInt(1000),
                    expected_count::Union{Nothing,Integer}=39,
                    seam_discrepancy_evaluator::Function=_seam_discrepancy)
    results = Any[]
    failures = 0
    unavailable = 0
    allunique([String(item.id) for item in seam_comparisons]) ||
        throw(A1Error(:DUPLICATE_COMPARISON_ID, "A1-3 seam identities must be unique"))
    for item in seam_comparisons
        error_value = relative_to_reference(item.w_low_r, item.w_superrad)
        margin = item.kernel_margin
        margin_decision = _a1_nonnegative_decision(margin)
        if margin_decision === nothing && _finite_number(margin)
            unavailable += 1
            push!(results, (id=String(item.id), status="AMBIGUOUS",
                reference_status=String(item.status), relative_error=error_value,
                kernel_margin=margin, diagnosis="AMBIGUOUS_KERNEL_MARGIN"))
            continue
        elseif item.status != :present || isnothing(error_value) ||
               !_finite_number(margin) || margin_decision !== true
            unavailable += 1
            push!(results, (id=String(item.id), status="UNAVAILABLE",
                reference_status=String(item.status), relative_error=error_value,
                kernel_margin=margin, diagnosis=String(item.diagnosis)))
            continue
        end
        limit = reference_limit + margin + b_int
        decision = _a1_leq_decision(error_value, limit)
        if isnothing(decision)
            unavailable += 1
            push!(results, (id=String(item.id), status="AMBIGUOUS",
                reference_status=String(item.status), relative_error=error_value,
                kernel_margin=margin, limit, diagnosis="AMBIGUOUS_BOUND_COMPARISON"))
            continue
        end
        failures += decision ? 0 : 1
        push!(results, (id=String(item.id), status=decision ? "PASS" : "FAIL",
            reference_status=String(item.status), relative_error=error_value,
            kernel_margin=margin, limit, diagnosis=String(item.diagnosis)))
    end
    count_ok = isnothing(expected_count) || length(seam_comparisons) == expected_count
    status = !isempty(seam_comparisons) && failures == 0 && unavailable == 0 && count_ok ?
        :PASS : :FAIL
    discrepancy = status == :PASS ?
        seam_discrepancy_evaluator(seam_comparisons) : nothing
    isnothing(discrepancy) && (status = :FAIL)
    return _check_result("A1-3", status; results, failed=failures, unavailable,
        count=length(seam_comparisons), expected_count, count_ok,
        discrepancy_eligible=status == :PASS, D=discrepancy)
end

function a1_check_4(grid_comparisons::AbstractVector;
                    w_limit=BigInt(1)//BigInt(100),
                    omega_limit=BigInt(1)//BigInt(100000),
                    expected_count::Union{Nothing,Integer}=43)
    results = Any[]
    failed = 0
    unavailable = 0
    allunique([String(item.id) for item in grid_comparisons]) ||
        throw(A1Error(:DUPLICATE_COMPARISON_ID, "A1-4 fixture identities must be unique"))
    for item in grid_comparisons
        w_error = relative_to_reference(item.w_production, item.w_kernel)
        omega_error = relative_to_reference(item.omega_production, item.omega_kernel)
        if item.status != :present || isnothing(w_error) || isnothing(omega_error)
            unavailable += 1
            push!(results, (id=item.id, status="UNAVAILABLE", w_error, omega_error,
                reference_status=String(item.status),
                high_spin_provenance_diagnostic=item.high_spin_provenance_ok,
                diagnosis=String(item.diagnosis)))
            continue
        end
        w_decision = _a1_leq_decision(w_error, w_limit)
        omega_decision = _a1_leq_decision(omega_error, omega_limit)
        if isnothing(w_decision) || isnothing(omega_decision)
            unavailable += 1
            push!(results, (id=item.id, status="AMBIGUOUS", w_error, w_limit,
                omega_error, omega_limit,
                reference_status=String(item.status),
                high_spin_provenance_diagnostic=item.high_spin_provenance_ok,
                diagnosis="AMBIGUOUS_BOUND_COMPARISON"))
            continue
        end
        passed = w_decision && omega_decision
        failed += passed ? 0 : 1
        push!(results, (id=item.id, status=passed ? "PASS" : "FAIL",
            w_error, w_limit, omega_error, omega_limit,
            reference_status=String(item.status),
            high_spin_provenance_diagnostic=item.high_spin_provenance_ok,
            diagnosis=String(item.diagnosis)))
    end
    count_ok = isnothing(expected_count) || length(grid_comparisons) == expected_count
    status = !isempty(grid_comparisons) && failed == 0 && unavailable == 0 && count_ok ?
        :PASS : :FAIL
    return _check_result("A1-4", status; results, failed, unavailable,
                         count=length(grid_comparisons), expected_count)
end

function _bound_decision(value, limit)
    decision = _a1_leq_decision(value, limit)
    return (passed=decision, error=value, limit,
            diagnosis=isnothing(decision) ? "AMBIGUOUS_BOUND_COMPARISON" : "none")
end

function a1_check_5(; label::AbstractString="RECON_SATURATION_EDGE_SINGLE_SOURCE")
    label == "RECON_SATURATION_EDGE_SINGLE_SOURCE" ||
        throw(A1Error(:INVALID_LABEL, "A1-5 has a frozen single-source label"))
    return _check_result("A1-5", :UNGATED; label, reason="no scoped second source with a bound")
end

function _node_residual(item)
    item.status == :QUALIFIED || return nothing
    (_finite_number(item.production_w) && _finite_number(item.nlo_w) && !iszero(item.nlo_w)) ||
        return nothing
    return item.production_w / item.nlo_w - 1
end

function _a1_sign(value)
    if value isa Nemo.ArbFieldElem
        Nemo.is_positive(value) && return 1
        Nemo.is_negative(value) && return -1
        Nemo.is_zero(value) && return 0
        return nothing
    elseif value isa Real && isfinite(value)
        return iszero(value) ? 0 : value > 0 ? 1 : -1
    end
    return nothing
end

function _a1_leq_decision(left, right)
    if left isa Nemo.ArbFieldElem || right isa Nemo.ArbFieldElem
        field = left isa Nemo.ArbFieldElem ? parent(left) : parent(right)
        difference = S3._arb(field, right) - S3._arb(field, left)
        Nemo.is_positive(difference) && return true
        Nemo.is_zero(difference) && return true
        Nemo.is_negative(difference) && return false
        return nothing
    elseif left isa Real && right isa Real && isfinite(left) && isfinite(right)
        return left <= right
    end
    return nothing
end

_a1_uncertain_zero(value) = value isa Nemo.ArbFieldElem &&
    Nemo.contains_zero(value) && !Nemo.is_zero(value)

function _a1_nonnegative_decision(value)
    if value isa Nemo.ArbFieldElem
        Nemo.is_negative(value) && return false
        (Nemo.is_positive(value) || Nemo.is_zero(value)) && return true
        return nothing
    end
    return value isa Real && isfinite(value) ? value >= 0 : nothing
end

function a1_check_6(node_residuals::AbstractVector;
                    first_limit=BigInt(5)//BigInt(100), expected_spins::Union{Nothing,Integer}=7,
                    expected_alphas::Union{Nothing,AbstractVector}=A1_NODE_ALPHAS)
    isempty(node_residuals) && return _check_result("A1-6", :FAIL; rows=Any[], reason="no nodes")
    spin_groups = Dict{BigRational,Vector{Any}}()
    for item in node_residuals
        push!(get!(spin_groups, item.spin, Any[]), item)
    end
    row_results = Any[]
    overall_pass = true
    for spin in sort!(collect(keys(spin_groups)))
        row = sort!(spin_groups[spin]; by=item -> item.alpha)
        length(unique(getfield.(row, :alpha))) == length(row) ||
            throw(A1Error(:DUPLICATE_NODE, "A1-6 row has duplicate alpha coordinates"))
        alpha_order_ok = isnothing(expected_alphas) ||
            getfield.(row, :alpha) == exact_rational.(expected_alphas)
        entries = Any[]
        row_pass = alpha_order_ok
        first_item = first(row)
        first_e = _node_residual(first_item)
        first_margin = first_item.status == :REFERENCE_LIMITED ? nothing : first_item.kernel_margin
        first_test = if isnothing(first_e) || _a1_uncertain_zero(first_e)
            row_pass = false
            (status="UNAVAILABLE", error=nothing, limit=first_limit,
             diagnosis=String(first_item.diagnosis), kernel_margin=nothing)
        else
            decision = _a1_leq_decision(abs(first_e), first_limit)
            if isnothing(decision)
                row_pass = false
                (status="UNAVAILABLE", error=abs(first_e), limit=first_limit,
                 diagnosis="AMBIGUOUS_BOUND_COMPARISON", kernel_margin=first_margin)
            else
                row_pass &= decision
                (status=decision ? "PASS" : "FAIL", error=abs(first_e),
                 limit=first_limit, diagnosis=String(first_item.diagnosis),
                 kernel_margin=first_margin)
            end
        end
        for index in 1:(length(row) - 1)
            left, right = row[index], row[index + 1]
            left_e, right_e = _node_residual(left), _node_residual(right)
            left_margin = left.status == :REFERENCE_LIMITED ? nothing : left.kernel_margin
            right_margin = right.status == :REFERENCE_LIMITED ? nothing : right.kernel_margin
            left_margin_ok = isnothing(left_margin) ? nothing : _a1_nonnegative_decision(left_margin)
            right_margin_ok = isnothing(right_margin) ? nothing : _a1_nonnegative_decision(right_margin)
            if isnothing(left_e) || isnothing(right_e) ||
               !_finite_number(left_margin) || !_finite_number(right_margin) ||
               left_margin_ok !== true || right_margin_ok !== true ||
               _a1_uncertain_zero(left_e) || _a1_uncertain_zero(right_e)
                row_pass = false
                push!(entries, (test="adjacent_pair", left=left.id, right=right.id,
                    status="UNAVAILABLE", left_error=left_e, right_error=right_e,
                    left_margin=left_margin, right_margin=right_margin,
                    left_diagnosis=String(left.diagnosis),
                    right_diagnosis=String(right.diagnosis)))
                continue
            end
            left_sign, right_sign = _a1_sign(left_e), _a1_sign(right_e)
            if isnothing(left_sign) || isnothing(right_sign)
                row_pass = false
                push!(entries, (test="adjacent_pair", left=left.id, right=right.id,
                    status="UNAVAILABLE", left_error=left_e, right_error=right_e,
                    left_margin, right_margin, diagnosis="AMBIGUOUS_SIGN"))
                continue
            end
            crossing = left_sign * right_sign == -1
            if crossing
                push!(entries, (test="adjacent_pair", left=left.id, right=right.id,
                    status="EXEMPT_SIGN_CROSSING", left_error=left_e, right_error=right_e,
                    left_margin, right_margin))
                continue
            end
            left_abs, right_abs = abs(left_e), abs(right_e)
            limit = right_abs + left_margin + right_margin
            decision = _a1_leq_decision(left_abs, limit)
            if isnothing(decision)
                row_pass = false
                push!(entries, (test="adjacent_pair", left=left.id, right=right.id,
                    status="UNAVAILABLE", left_error=left_abs, right_error=right_abs,
                    left_margin, right_margin, limit,
                    diagnosis="AMBIGUOUS_BOUND_COMPARISON"))
                continue
            end
            row_pass &= decision
            push!(entries, (test="adjacent_pair", left=left.id, right=right.id,
                status=decision ? "PASS" : "FAIL", left_error=left_abs,
                right_error=right_abs, left_margin, right_margin, limit,
                left_diagnosis=String(left.diagnosis),
                right_diagnosis=String(right.diagnosis)))
        end
        overlap = [(id=item.id, low_side_reconstruction=item.low_side_reconstruction,
                    low_side_vs_fit=item.low_side_vs_fit,
                    low_side_vs_nlo=item.low_side_vs_nlo,
                    kernel_w=item.kernel_w, gm_omega=item.gm_omega,
                    kernel_w_over_mu=item.kernel_w_over_mu)
                   for item in row if !isnothing(item.low_side_reconstruction)]
        overall_pass &= row_pass
        push!(row_results, (; spin, status=row_pass ? "PASS" : "FAIL",
                            alpha_order_ok, first_test, adjacent=entries,
                            low_side_overlap=overlap))
    end
    spin_count_ok = isnothing(expected_spins) || length(spin_groups) == expected_spins
    overall_pass &= spin_count_ok
    return _check_result("A1-6", overall_pass ? :PASS : :FAIL;
        rows=row_results, spin_count=length(spin_groups), expected_spins,
        unavailable_count=sum((result.first_test.status == "UNAVAILABLE" ? 1 : 0) +
            count(entry -> entry.status == "UNAVAILABLE", result.adjacent)
            for result in row_results))
end

function a1_check_7(evidence_rows::AbstractVector{<:S3.RowEvidence};
                    multiplicities::AbstractVector{<:Integer},
                    expected_count::Integer=1838, target::Integer=47,
                    overlap_ids=String[],
                    overlap_diagnostic=(status="NOT_EVALUATED",
                        reason="synthetic-only implementation"),
                    original_status::AbstractString="NOT_SUPPLIED_BY_V4",
                    census_root_supplementary_comparison::AbstractString="NONE_BOUND")
    tally = S3.tally_rows(evidence_rows; multiplicities)
    interval_contains = tally.counts.C <= target <=
                        tally.counts.C + tally.counts.B + tally.counts.U
    passed = tally.total == expected_count && interval_contains
    return _check_result("A1-7", passed ? :PASS : :FAIL;
        tally=(counts=tally.counts, total=tally.total,
               lower=tally.lower_compatible_weight,
               upper=tally.upper_compatible_weight,
               unresolved=tally.unresolved_weight),
        target, interval_contains, overlap_ids, overlap_diagnostic, original_status,
        census_root_supplementary_comparison,
        note="regression check; no census-root nodes are selected")
end

function a1_check_8(heldouts::AbstractVector{<:A1HeldoutComparison};
                    node_coordinates::AbstractSet=Set{Tuple{BigRational,BigRational}}(),
                    expected_count::Integer=60,
                    relative_limit=BigInt(1)//BigInt(1000))
    results = Any[]
    failed = 0
    unavailable = 0
    allunique(getfield.(heldouts, :id)) &&
        allunique([(item.alpha, item.spin) for item in heldouts]) ||
        throw(A1Error(:DUPLICATE_HELDOUT, "A1-8 held-out identities must be unique"))
    for item in heldouts
        (item.alpha, item.spin) in node_coordinates &&
            throw(A1Error(:HELDOUT_IS_NODE, "held-out coordinate is a table node"))
        error_value = relative_to_reference(item.interpolated_r, item.reference_r)
        if item.status != :present || isnothing(error_value)
            unavailable += 1
            push!(results, (id=item.id, status="UNAVAILABLE", relative_error=error_value,
                            diagnosis=String(item.diagnosis)))
            continue
        end
        decision = _a1_leq_decision(error_value, relative_limit)
        if isnothing(decision)
            unavailable += 1
            push!(results, (id=item.id, status="UNAVAILABLE", relative_error=error_value,
                diagnosis="AMBIGUOUS_BOUND_COMPARISON"))
            continue
        end
        failed += decision ? 0 : 1
        push!(results, (id=item.id, status=decision ? "PASS" : "FAIL",
                        relative_error=error_value, limit=relative_limit,
                        diagnosis=String(item.diagnosis)))
    end
    count_ok = length(heldouts) == expected_count
    status = count_ok && failed == 0 && unavailable == 0 ? :PASS : :FAIL
    return _check_result("A1-8", status; results, count=length(heldouts),
                         expected_count, failed, unavailable, relative_limit)
end

function _validate_a1_tally(tally)
    hasproperty(tally, :counts) && hasproperty(tally, :total) ||
        throw(A1Error(:INVALID_TALLY, "per-mu tally is missing counts or total"))
    counts = tally.counts
    all(hasproperty(counts, field) for field in (:C, :X, :B, :U)) ||
        throw(A1Error(:INVALID_TALLY, "per-mu tally count fields differ"))
    total = tally.total
    total isa Integer && !(total isa Bool) && total > 0 ||
        throw(A1Error(:INVALID_TALLY, "per-mu tally total must be a positive integer"))
    values = (counts.C, counts.X, counts.B, counts.U)
    all(value -> value isa Integer && !(value isa Bool) && value >= 0, values) ||
        throw(A1Error(:INVALID_TALLY, "per-mu tally counts must be nonnegative integers"))
    sum(values) == total ||
        throw(A1Error(:INVALID_TALLY, "per-mu tally counts do not sum to total"))
    for field in (:lower_compatible_weight, :upper_compatible_weight, :unresolved_weight)
        hasproperty(tally, field) ||
            throw(A1Error(:INVALID_TALLY, "per-mu tally is missing a compatible weight"))
        getproperty(tally, field) isa Rational ||
            throw(A1Error(:INVALID_TALLY, "per-mu tally weights must be exact rationals"))
    end
    tally.lower_compatible_weight == counts.C // total &&
        tally.upper_compatible_weight == (counts.C + counts.B + counts.U) // total &&
        tally.unresolved_weight == counts.U // total ||
        throw(A1Error(:INVALID_TALLY, "per-mu tally weights differ from its counts"))
    return (counts, total)
end

function nb4_coverage(coordinates::AbstractVector{<:A1CoverageCoordinate};
                      expected_distinct::Integer=177,
                      expected_membership_counts::Union{Nothing,AbstractDict}=nothing)
    grouped = Dict{Tuple{BigRational,BigRational},Vector{A1CoverageCoordinate}}()
    for coordinate in coordinates
        push!(get!(grouped, (coordinate.alpha, coordinate.spin), A1CoverageCoordinate[]), coordinate)
    end
    present = 0
    absent = 0
    limited = 0
    membership_sets = Dict{String,Set{Tuple{BigRational,BigRational}}}()
    for (key, entries) in grouped
        statuses = getfield.(entries, :presence)
        any(==(:absent), statuses) ? (absent += 1) :
            any(==(:reference_limited), statuses) ? (limited += 1) : (present += 1)
        labels = unique(vcat(getfield.(entries, :memberships)...))
        for label in labels
            push!(get!(membership_sets, label, Set{Tuple{BigRational,BigRational}}()), key)
        end
    end
    counts = Dict{String,Int}(label => length(points)
                              for (label, points) in membership_sets)
    membership_ok = if isnothing(expected_membership_counts)
        true
    else
        expected = Dict{String,Int}(String(k) => Int(v)
                                    for (k, v) in expected_membership_counts)
        counts == expected
    end
    passed = length(grouped) == expected_distinct && absent == 0 && membership_ok
    return _check_result("NB-4", passed ? :PASS : :FAIL;
        distinct=length(grouped), expected_distinct, present, reference_limited=limited,
        absent, memberships=counts, membership_counts_verified=!isnothing(expected_membership_counts))
end

function _coordinate_pair(value)
    if value isa Tuple && length(value) == 2
        return (exact_rational(value[1]), exact_rational(value[2]))
    elseif hasproperty(value, :alpha) && hasproperty(value, :spin)
        return (exact_rational(getproperty(value, :alpha)),
                exact_rational(getproperty(value, :spin)))
    end
    throw(A1Error(:INVALID_COORDINATE, "coordinate must provide exact alpha and spin"))
end

function _coordinate_id(coordinate::Tuple{BigRational,BigRational})
    token(value) = string(numerator(value), "-", denominator(value))
    return string("a", token(coordinate[1]), "-s", token(coordinate[2]))
end

"""Build the frozen A1 fixture sets from identity-bound nodes and held-outs.

The two seam families and the high-alpha grid are generated from the exact
decimal rules in the retained selection freeze. Presence must be supplied by
the caller for every coordinate; an omitted coordinate is absent and therefore
fails NB-4.
"""
function frozen_a1_memberships(nodes::AbstractVector, heldouts::AbstractVector;
                               presence_by_coordinate::AbstractDict,
                               expected_nodes::Integer=77,
                               expected_heldouts::Integer=60)
    length(nodes) == expected_nodes ||
        throw(A1Error(:NODE_COUNT_MISMATCH, "frozen node count differs"))
    length(heldouts) == expected_heldouts ||
        throw(A1Error(:HELDOUT_COUNT_MISMATCH, "frozen held-out count differs"))

    node_rows = [(id=String(getproperty(node, :id)),
                  coordinate=_coordinate_pair(node)) for node in nodes]
    heldout_rows = [(id=String(getproperty(point, :id)),
                     coordinate=_coordinate_pair(point)) for point in heldouts]
    length(unique(getfield.(node_rows, :coordinate))) == length(node_rows) ||
        throw(A1Error(:DUPLICATE_NODE, "frozen node coordinates are not unique"))
    allunique(getfield.(node_rows, :id)) ||
        throw(A1Error(:DUPLICATE_NODE_ID, "frozen node identities are not unique"))
    length(unique(getfield.(heldout_rows, :coordinate))) == length(heldout_rows) ||
        throw(A1Error(:DUPLICATE_HELDOUT, "frozen held-out coordinates are not unique"))
    allunique(getfield.(heldout_rows, :id)) ||
        throw(A1Error(:DUPLICATE_HELDOUT_ID, "frozen held-out identities are not unique"))
    expected_node_coordinates = Set((alpha, spin)
                                    for alpha in A1_NODE_ALPHAS for spin in A1_SPINS)
    Set(getfield.(node_rows, :coordinate)) == expected_node_coordinates ||
        throw(A1Error(:NODE_SELECTION_MISMATCH, "node coordinates differ from the frozen tensor"))
    expected_heldout_coordinates = Set((alpha, spin)
                                       for alpha in A1_HELDOUT_ALPHAS
                                       for spin in A1_MIDPOINT_SPINS)
    Set(getfield.(heldout_rows, :coordinate)) == expected_heldout_coordinates ||
        throw(A1Error(:HELDOUT_SELECTION_MISMATCH,
                      "held-out coordinates differ from the frozen tensor midpoints"))

    memberships = Dict{Tuple{BigRational,BigRational},Set{String}}()
    add!(coordinate, label) = push!(get!(memberships, coordinate, Set{String}()), label)
    for row in node_rows
        add!(row.coordinate, "node")
    end

    a1_3_seams = NamedTuple[]
    pr1_seams = NamedTuple[]
    for alpha in A1_SEAM_ALPHAS, spin in A1_SPINS
        coordinate = (alpha, spin)
        id = _coordinate_id(coordinate)
        add!(coordinate, "A1-3-seam")
        push!(a1_3_seams, (; id, alpha, spin))
    end
    for alpha in A1_SEAM_ALPHAS, spin in A1_MIDPOINT_SPINS
        coordinate = (alpha, spin)
        id = _coordinate_id(coordinate)
        add!(coordinate, "PR-1-seam")
        push!(pr1_seams, (; id, alpha, spin))
    end

    a1_4_grid = NamedTuple[]
    higher_alpha_grid = NamedTuple[]
    for alpha in A1_GRID_ALPHAS, spin in A1_SPINS
        coordinate = (alpha, spin)
        id = _coordinate_id(coordinate)
        add!(coordinate, "A1-4-grid")
        if alpha > last(A1_SEAM_ALPHAS)
            add!(coordinate, "A1-4-higher-alpha")
            push!(higher_alpha_grid, (; id, alpha, spin))
        end
        push!(a1_4_grid, (; id, alpha, spin))
    end
    blind_coordinate = (exact_rational(A1_BLIND_COORDINATE[1]),
                        exact_rational(A1_BLIND_COORDINATE[2]))
    blind_id = _coordinate_id(blind_coordinate)
    add!(blind_coordinate, "A1-4-grid")
    add!(blind_coordinate, "blind")
    push!(a1_4_grid, (; id=blind_id, alpha=blind_coordinate[1],
                      spin=blind_coordinate[2]))

    heldout_members = NamedTuple[]
    for row in heldout_rows
        coordinate = row.coordinate
        add!(coordinate, "A1-8-heldout")
        push!(heldout_members, (; row.id, alpha=coordinate[1], spin=coordinate[2]))
    end

    coverage = A1CoverageCoordinate[]
    for coordinate in sort!(collect(keys(memberships)))
        raw_presence = get(presence_by_coordinate, coordinate, :absent)
        presence = raw_presence isa Symbol ? raw_presence : Symbol(raw_presence)
        push!(coverage, A1CoverageCoordinate(_coordinate_id(coordinate),
            coordinate[1], coordinate[2], memberships[coordinate], presence))
    end
    return (nodes=node_rows, a1_3_seams, pr1_seams, a1_4_grid,
            higher_alpha_grid, heldouts=heldout_members, coverage)
end

function _first_nonpass_gating_check(checks::AbstractVector{<:A1CheckResult},
                                     coverage::A1CheckResult)
    for check in checks
        (check.id == "A1-5" || check.status == :PASS ||
         check.status in A1_DIAGNOSTIC_STATUSES) && continue
        return check.id
    end
    if coverage.id == "NB-4" && coverage.status != :PASS &&
       !(coverage.status in A1_DIAGNOSTIC_STATUSES)
        return coverage.id
    end
    return nothing
end

function joint_verdict(checks::AbstractVector{<:A1CheckResult},
                       coverage::A1CheckResult,
                       per_mu_tallies::AbstractVector;
                       expected_mu_count::Integer=111,
                       unresolved_and_band_limit=BigInt(1)//BigInt(100),
                       closing_check::Union{Nothing,AbstractString}=nothing,
                       closure_reason::Union{Nothing,AbstractString}=nothing,
                       tally_diagnostic_failure::Union{Nothing,A1Error}=nothing)
    ids = getfield.(checks, :id)
    length(ids) == length(A1_CHECK_IDS) && Set(ids) == Set(A1_CHECK_IDS) &&
        all(count(==(id), ids) == 1 for id in A1_CHECK_IDS) ||
        throw(A1Error(:CHECK_SET_MISMATCH, "joint verdict requires each A1 check exactly once"))
    only(filter(check -> check.id == "A1-5", checks)).status == :UNGATED ||
        throw(A1Error(:UNGATED_CHECK_MISMATCH, "A1-5 must remain ungated"))
    gating_failures = [check for check in checks
        if check.id != "A1-5" && !(check.status in A1_DIAGNOSTIC_STATUSES) &&
           check.status != :PASS]
    first_failure_index = findfirst(check -> check.id != "A1-5" &&
        !(check.status in A1_DIAGNOSTIC_STATUSES) && check.status != :PASS, checks)
    diagnostic_index = findfirst(check -> check.status in A1_DIAGNOSTIC_STATUSES, checks)
    !isnothing(diagnostic_index) &&
        (isnothing(first_failure_index) || diagnostic_index <= first_failure_index) &&
        throw(A1Error(:INVALID_DIAGNOSTIC_SEQUENCE,
                      "diagnostic checks require a preceding gating failure"))
    if !isnothing(first_failure_index)
        for index in (first_failure_index + 1):length(checks)
            check = checks[index]
            (check.id == "A1-5" || check.status in A1_DIAGNOSTIC_STATUSES) ||
                throw(A1Error(:INVALID_DIAGNOSTIC_SEQUENCE,
                              "checks after closure must be diagnostic"))
        end
    end
    allowed = isempty(gating_failures)
    coverage.id == "NB-4" ||
        throw(A1Error(:CHECK_SET_MISMATCH, "joint verdict requires NB-4 coverage"))
    closure_check = _first_nonpass_gating_check(checks, coverage)
    coverage_pass = coverage.status == :PASS
    tallies = Any[]
    tally_failure = tally_diagnostic_failure
    isnothing(tally_failure) || tally_failure.category in
        (:TALLY_COUNT_MISMATCH, :INVALID_TALLY) ||
        throw(A1Error(:INVALID_TALLY, "post-closure tally failure category is not allowed"))
    !isnothing(tally_failure) && isnothing(closure_check) &&
        throw(A1Error(:INVALID_DIAGNOSTIC_SEQUENCE,
                      "a tally diagnostic failure requires a preceding gating failure"))
    cap_pass = isnothing(tally_failure) && length(per_mu_tallies) == expected_mu_count
    if isnothing(tally_failure)
        for (index, tally) in enumerate(per_mu_tallies)
            try
                counts, total = _validate_a1_tally(tally)
                unresolved_and_band = (counts.B + counts.U) // total
                passed = total == 1838 && unresolved_and_band <= unresolved_and_band_limit
                cap_pass &= passed
                push!(tallies, (ordinal=index, total, band_plus_unresolved=unresolved_and_band,
                                limit=unresolved_and_band_limit,
                                status=passed ? "PASS" : "FAIL"))
            catch err
                if err isa A1Error &&
                   err.category in (:TALLY_COUNT_MISMATCH, :INVALID_TALLY) &&
                   !isnothing(closure_check)
                    tally_failure = err
                    cap_pass = false
                    empty!(tallies)
                    break
                end
                rethrow(err)
            end
        end
    end
    if !isnothing(first_failure_index)
        coverage.status in A1_DIAGNOSTIC_STATUSES ||
            throw(A1Error(:INVALID_DIAGNOSTIC_SEQUENCE,
                          "NB-4 after closure must have a diagnostic status"))
    elseif coverage.status in A1_DIAGNOSTIC_STATUSES
        throw(A1Error(:INVALID_DIAGNOSTIC_SEQUENCE,
                      "NB-4 cannot be diagnostic before a gating failure"))
    end
    passed = allowed && coverage_pass && cap_pass
    observed_closing_check = if !isnothing(closure_check)
        closure_check
    elseif !cap_pass
        "A1-TALLIES"
    else
        nothing
    end
    closing_check_value = isnothing(closing_check) ? observed_closing_check : String(closing_check)
    !isnothing(observed_closing_check) &&
        closing_check_value != observed_closing_check &&
        throw(A1Error(:CLOSING_CHECK_MISMATCH,
                      "recorded closing check differs from the first failing gate"))
    return _check_result("A1-JOINT", passed ? :PASS : :FAIL;
        checks=Dict(check.id => String(check.status) for check in checks),
        coverage=String(coverage.status), per_mu_tallies=tallies,
        expected_mu_count, observed_mu_count=length(per_mu_tallies),
        closing_check=closing_check_value,
        tally_diagnostic_failure=isnothing(tally_failure) ? nothing :
            (status="DIAGNOSTIC_TECHNICAL_FAILURE",
             error_category=String(tally_failure.category), detail=tally_failure.detail),
        closure_reason=isnothing(closure_reason) ? nothing : String(closure_reason),
        owner_disposition="PENDING", harness_result=passed ? "PASS" : "FAIL")
end

struct C2Diagnostics
    canonical_text::String
end

S3._canonical_diagnostics(value::C2Diagnostics) = value.canonical_text

function table_object_bytes(table)
    table isa S3.RTable || throw(A1Error(:INVALID_TABLE, "table object has the wrong type"))
    S3.verify_table(table)
    return copy(table.bytes)
end

function _unescape_c2_field(value::AbstractString)
    return replace(String(value), "%0D" => "\r", "%0A" => "\n",
                   "%09" => "\t", "%25" => "%")
end

function _parse_c2_scalar(value::AbstractString; bits::Integer=402)
    text = String(value)
    text == "null" && return nothing
    startswith(text, "acb(") && return S3.parse_canonical_acb(text; bits)
    occursin("+/-", text) && return S3._parse_canonical_arb(text, Nemo.ArbField(Int(bits)))
    if startswith(text, "f64:")
        bits_text = text[5:end]
        length(bits_text) == 64 && all(c -> c in ('0', '1'), bits_text) ||
            throw(A1Error(:TABLE_OBJECT_INVALID, "Float64 C-2 scalar has invalid bits"))
        return reinterpret(Float64, parse(UInt64, bits_text; base=2))
    end
    if occursin('/', text)
        return exact_rational(text)
    elseif occursin(r"^-?(0|[1-9][0-9]*)$", text)
        return parse(BigInt, text)
    elseif occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", text)
        return Symbol(text)
    end
    throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 scalar is outside the frozen grammar"))
end

function _c2_fields(line::AbstractString, expected::Integer, label::AbstractString)
    fields = split(String(line), '\t'; keepempty=true)
    length(fields) == expected ||
        throw(A1Error(:TABLE_OBJECT_INVALID, string(label, " field count differs")))
    return fields
end

function load_verified_table(c2_bytes::AbstractVector{UInt8},
                             expected_object_sha256::AbstractString,
                             expected_canonical_sha256::AbstractString)
    object_sha = _sha256_bytes(c2_bytes)
    object_sha == expected_object_sha256 ||
        throw(A1Error(:TABLE_OBJECT_IDENTITY_MISMATCH, "canonical table object digest differs"))
    object_sha == expected_canonical_sha256 ||
        throw(A1Error(:TABLE_DIGEST_MISMATCH, "canonical table digest differs"))
    text = String(copy(c2_bytes))
    endswith(text, "\n") ||
        throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 table must end with a newline"))
    lines = split(chop(text; tail=1), '\n'; keepempty=false)
    length(lines) >= 7 && lines[1] == "cyax252-r-table-v1" ||
        throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 table header differs"))
    headers = [_c2_fields(lines[index], 2, "C-2 header") for index in 2:7]
    map(first, headers) == ["builder", "kernel-config", "node-list-content-sha256",
        "node-list-compressed-sha256", "node-list-canonical-sha256", "grid-sha256"] ||
        throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 table identity headers differ"))
    builder_identity, kernel_config_identity = headers[1][2], headers[2][2]
    node_content_sha = headers[3][2]
    node_compressed_token = headers[4][2]
    node_compressed_sha = node_compressed_token == "synthetic" ? nothing : node_compressed_token
    node_canonical_sha, grid_sha = headers[5][2], headers[6][2]
    all(_valid_sha, (builder_identity, kernel_config_identity, node_content_sha,
                     node_canonical_sha, grid_sha)) ||
        throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 table identity digest is invalid"))
    (isnothing(node_compressed_sha) || _valid_sha(node_compressed_sha)) ||
        throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 node compressed digest is invalid"))

    parsed = NamedTuple[]
    current = nothing
    jobs = Any[]
    pairs = Any[]
    expected_row = 1
    for line in lines[8:end]
        startswith(line, "node\t") && begin
            if !isnothing(current)
                length(jobs) == 4 && length(pairs) == 4 ||
                    throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 node job or pair count differs"))
                push!(parsed, (; current..., jobs=copy(jobs), pairs=copy(pairs)))
            end
            empty!(jobs); empty!(pairs)
            f = _c2_fields(line, 12, "C-2 node")
            parse(Int, f[2]) == expected_row ||
                throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 node rows are out of order"))
            current = (id=_unescape_c2_field(f[3]), alpha=exact_rational(f[4]),
                spin=exact_rational(f[5]), mass=_parse_c2_scalar(f[6]),
                mu=_parse_c2_scalar(f[7]), threshold=_parse_c2_scalar(f[8]),
                status=Symbol(f[9]), r_value=_parse_c2_scalar(f[10]),
                margin=_parse_c2_scalar(f[11]), failure=_parse_c2_scalar(f[12]))
            expected_row += 1
            continue
        end
        isnothing(current) &&
            throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 records precede their node"))
        if startswith(line, "job\t")
            f = _c2_fields(line, 7, "C-2 job")
            parse(Int, f[2]) == expected_row - 1 && parse(Int, f[3]) == length(jobs) + 1 ||
                throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 jobs are out of order"))
            push!(jobs, S3.KernelObservation(Symbol(f[4]), _parse_c2_scalar(f[5]),
                _parse_c2_scalar(f[6]); diagnostics=C2Diagnostics(f[7])))
        elseif startswith(line, "pair\t")
            f = _c2_fields(line, 25, "C-2 pair")
            parse(Int, f[2]) == expected_row - 1 && parse(Int, f[3]) == length(pairs) + 1 ||
                throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 pairs are out of order"))
            push!(pairs, S3.PairCheck(parse(Int, f[4]), parse(Int, f[5]),
                Symbol(f[6]), Symbol(f[7]);
                left_omega_r_eV=_parse_c2_scalar(f[8]),
                right_omega_r_eV=_parse_c2_scalar(f[9]),
                left_w_eV=_parse_c2_scalar(f[10]), right_w_eV=_parse_c2_scalar(f[11]),
                real_numerator_eV=_parse_c2_scalar(f[12]),
                real_denominator_eV=_parse_c2_scalar(f[13]),
                relative_real=_parse_c2_scalar(f[14]),
                w_numerator_eV=_parse_c2_scalar(f[15]),
                w_denominator_eV=_parse_c2_scalar(f[16]),
                relative_w=_parse_c2_scalar(f[17]),
                scaled_numerator_eV=_parse_c2_scalar(f[18]),
                scaled_denominator_eV=_parse_c2_scalar(f[19]),
                threshold_scaled=_parse_c2_scalar(f[20]),
                real_limit=_parse_c2_scalar(f[21]),
                w_relative_limit=_parse_c2_scalar(f[22]),
                threshold_scaled_limit=_parse_c2_scalar(f[23]),
                accepted_clause=_parse_c2_scalar(f[24]), detail=Symbol(f[25])))
        else
            throw(A1Error(:TABLE_OBJECT_INVALID, "unknown C-2 table record"))
        end
    end
    if !isnothing(current)
        length(jobs) == 4 && length(pairs) == 4 ||
            throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 node job or pair count differs"))
        push!(parsed, (; current..., jobs=copy(jobs), pairs=copy(pairs)))
    end
    isempty(parsed) && throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 table contains no nodes"))
    nodes = S3.TensorNode[S3.TensorNode(row.id, row.alpha, row.spin) for row in parsed]
    alphas, spins = sort!(unique(getfield.(nodes, :alpha))), sort!(unique(getfield.(nodes, :spin)))
    grid = try
        S3.GridSpec(alphas, spins, length(nodes), grid_sha)
    catch
        throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 grid does not match its nodes"))
    end
    node_list = S3.FrozenNodeList(nodes, node_content_sha, node_compressed_sha,
                                  node_canonical_sha, "canonical-table")
    try
        S3.validate_node_list(node_list, grid; expected_identity_sha256=node_content_sha)
    catch
        throw(A1Error(:TABLE_OBJECT_INVALID, "C-2 node identity does not match its table"))
    end
    rows = S3.NodeBuildResult[]
    for row in parsed
        push!(rows, S3.NodeBuildResult(S3.TensorNode(row.id, row.alpha, row.spin),
            row.mass, row.mu, row.threshold, row.status, row.jobs, row.pairs,
            row.r_value, row.margin, row.failure))
    end
    provisional = S3.RTable(node_list, grid, rows, builder_identity,
                            kernel_config_identity, Vector{UInt8}(c2_bytes), object_sha)
    S3.canonical_table_bytes(provisional) == c2_bytes ||
        throw(A1Error(:TABLE_OBJECT_INVALID, "parsed C-2 table does not round-trip exactly"))
    return provisional
end

function _cell_index(axis, value)
    compare_to(k) = if value isa Nemo.ArbFieldElem
        S3._arb_compare_rational(value, axis[k])
    else
        exact = exact_rational(value)
        exact < axis[k] ? -1 : exact > axis[k] ? 1 : 0
    end
    compare_to(1) >= 0 && compare_to(length(axis)) <= 0 ||
        throw(S3.Step3Error(:OUTSIDE_GRID, "interpolation coordinate lies outside the frozen grid"))
    index = 0
    for k in eachindex(axis)
        comparison = compare_to(k)
        comparison < 0 && break
        index = k
    end
    index == length(axis) && (index -= 1)
    index > 0 || throw(S3.Step3Error(:OUTSIDE_GRID, "interpolation coordinate lies below the frozen grid"))
    return index
end

function _interpolation_projection(table::S3.RTable, alpha, spin::Rational,
                                   cache::AbstractDict)
    ai = _cell_index(table.grid.alpha_axis, alpha)
    si = _cell_index(table.grid.spin_axis, spin)
    key = (ai, si)
    return get!(cache, key) do
        row_map = S3._node_row_map(table)
        nodes = S3.TensorNode[]
        rows = S3.NodeBuildResult[]
        for a in table.grid.alpha_axis[ai:ai+1], s in table.grid.spin_axis[si:si+1]
            row = get(row_map, (a, s), nothing)
            isnothing(row) && throw(S3.Step3Error(:MISSING_NODE,
                                                   "interpolation cell is missing a grid vertex"))
            push!(nodes, row.node)
            push!(rows, row)
        end
        node_list = S3.synthetic_node_list(nodes; source_path="projection")
        grid = S3.GridSpec(table.grid.alpha_axis[ai:ai+1],
                           table.grid.spin_axis[si:si+1], 4,
                           node_list.content_sha256)
        provisional = S3.RTable(node_list, grid, rows, table.builder_identity,
                                table.kernel_config_identity, UInt8[], "")
        bytes = S3.canonical_table_bytes(provisional)
        digest = _sha256_bytes(bytes)
        projection = S3.RTable(node_list, grid, rows, table.builder_identity,
                               table.kernel_config_identity, bytes, digest)
        S3.verify_table(projection)
        projection
    end
end

function _interpolate_r(table::S3.RTable, alpha, spin::Rational;
                        projection_cache=Dict{Tuple{Int,Int},S3.RTable}())
    projection = _interpolation_projection(table, alpha, spin, projection_cache)
    return S3.interpolate_r_preverified(projection, alpha, spin,
                                         S3._node_row_map(projection))
end

function validate_cli_args(args::AbstractVector{<:AbstractString}, grant::Symbol)
    grant in (:grant1, :grant2) || throw(ArgumentError("grant must be grant1 or grant2"))
    common = Set(("--work-id", "--run-id", "--grant-record", "--grant-sha256",
                  "--candidate-file", "--candidate-sha256", "--review-record",
                  "--review-sha256", "--input-manifest", "--input-manifest-sha256",
                  "--ledger-root", "--scratch-root", "--output-dir",
                  "--harness-sha256", "--entrypoint-sha256"))
    required = grant == :grant1 ? common : union(common, Set(("--table-object", "--table-object-sha256",
                           "--table-canonical-sha256", "--build-record",
                           "--build-record-sha256", "--grant1-custody",
                           "--grant1-custody-sha256")))
    options = Dict{String,String}()
    index = 1
    while index <= length(args)
        key = String(args[index])
        key == "--help" && return nothing
        key in required && index < length(args) ||
            throw(A1Error(:INVALID_ARGUMENTS, "unknown, duplicate, or incomplete command-line option"))
        haskey(options, key) && throw(A1Error(:INVALID_ARGUMENTS, "duplicate command-line option"))
        options[key] = String(args[index + 1])
        index += 2
    end
    Set(keys(options)) == required ||
        throw(A1Error(:INVALID_ARGUMENTS, "required command-line option is missing"))
    get(options, "--work-id", "") == WORK_ID ||
        throw(A1Error(:WORK_ID_MISMATCH, "work ID differs from the frozen work ID"))
    occursin(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", options["--run-id"]) &&
        options["--run-id"] ∉ (".", "..") ||
        throw(A1Error(:INVALID_RUN_ID, "run identity is invalid"))
    for key in ("--grant-sha256", "--candidate-sha256", "--review-sha256",
                "--input-manifest-sha256", "--harness-sha256", "--entrypoint-sha256")
        _valid_sha(options[key]) || throw(A1Error(:INVALID_IDENTITY, string(key, " must be SHA-256")))
    end
    if grant == :grant2
        for key in ("--table-object-sha256", "--table-canonical-sha256",
                    "--build-record-sha256", "--grant1-custody-sha256")
            _valid_sha(options[key]) || throw(A1Error(:INVALID_IDENTITY, string(key, " must be SHA-256")))
        end
    end
    return options
end

function _record_object(bytes::AbstractVector{UInt8}, label::AbstractString)
    value = try
        S3.parse_step3_json(bytes)
    catch
        throw(A1Error(:INVALID_RECORD, string(label, " is not valid bounded JSON")))
    end
    value isa AbstractDict && all(key -> key isa AbstractString, keys(value)) ||
        throw(A1Error(:INVALID_RECORD, string(label, " must be a JSON object")))
    record = Dict{String,Any}(String(key) => item for (key, item) in value)
    _assert_path_free(record)
    return record
end

function _record_sha(value, label::AbstractString)
    _valid_sha(value) || throw(A1Error(:INVALID_RECORD, string(label, " must be lowercase SHA-256")))
    return String(value)
end

function _record_text(value, label::AbstractString)
    value isa AbstractString && !isempty(value) ||
        throw(A1Error(:INVALID_RECORD, string(label, " must be a nonempty string")))
    return String(value)
end

function _record_integer(value, label::AbstractString)
    value isa Integer && !(value isa Bool) ||
        throw(A1Error(:INVALID_RECORD, string(label, " must be an integer")))
    return Int(value)
end

function _required_object(value, label::AbstractString)
    value isa AbstractDict && all(key -> key isa AbstractString, keys(value)) ||
        throw(A1Error(:INVALID_RECORD, string(label, " must be a JSON object")))
    return Dict{String,Any}(String(key) => item for (key, item) in value)
end

function _required_string(record::AbstractDict, key::AbstractString, label::AbstractString=key)
    return _record_text(get(record, String(key), nothing), label)
end

function _require_record_keys(record::AbstractDict, required::Tuple, label::AbstractString)
    missing = String[key for key in required if !haskey(record, key)]
    isempty(missing) || throw(A1Error(:INVALID_RECORD,
        string(label, " is missing required fields: ", join(missing, ", "))))
    return record
end

function _parse_utc(value, label::AbstractString)
    text = _record_text(value, label)
    occursin(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$", text) ||
        throw(A1Error(:INVALID_TIMESTAMP, string(label, " must be UTC RFC3339 seconds")))
    return try
        Dates.DateTime(chop(text; tail=1), dateformat"yyyy-mm-ddTHH:MM:SS")
    catch
        throw(A1Error(:INVALID_TIMESTAMP, string(label, " is not a valid UTC timestamp")))
    end
end

function _git_text(repo_root::AbstractString, arguments::Vector{String})
    command = Cmd(vcat(["git", "-C", String(repo_root)], arguments))
    try
        return strip(read(command, String))
    catch
        throw(A1Error(:REPOSITORY_IDENTITY_UNAVAILABLE,
                      "the source commit and tree could not be verified"))
    end
end

function _git_object_id(value, label::AbstractString)
    value isa AbstractString && occursin(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$", value) ||
        throw(A1Error(:INVALID_RECORD, string(label, " must be a lowercase Git object ID")))
    return String(value)
end

function _verify_source_tree(repo_root::AbstractString, grant_record::AbstractDict)
    commit = _git_object_id(get(grant_record, "commit", nothing), "grant commit")
    tree = _git_object_id(get(grant_record, "tree", nothing), "grant tree")
    observed_commit = _git_text(repo_root, ["rev-parse", "HEAD"])
    observed_tree = _git_text(repo_root, ["rev-parse", "HEAD^{tree}"])
    observed_commit == commit && observed_tree == tree ||
        throw(A1Error(:REPOSITORY_IDENTITY_MISMATCH,
                      "current commit or tree differs from the Owner grant"))
    isempty(_git_text(repo_root, ["status", "--porcelain", "--untracked-files=all"])) ||
        throw(A1Error(:DIRTY_SOURCE_TREE, "source tree has changes outside the adopted grant"))
    expected = _required_object(get(grant_record, "file_sha256s", nothing), "grant file identities")
    Set(keys(expected)) == Set(A1_BOUND_FILES) ||
        throw(A1Error(:INVALID_RECORD, "grant must bind exactly the twelve locked and four A1 files"))
    for relative in A1_BOUND_FILES
        digest = _record_sha(expected[relative], string("grant file digest for ", relative))
        path = _safe_join(repo_root, relative)
        _sha256_file(path) == digest ||
            throw(A1Error(:CODE_IDENTITY_MISMATCH, string("bound source differs: ", relative)))
    end
    return (commit, tree, file_sha256s=expected)
end

function _validate_grant_record(bytes::AbstractVector{UInt8}, options::AbstractDict,
                                grant::Symbol, ledger_root::AbstractString;
                                now::Function=() -> Dates.now(Dates.UTC))
    record = _record_object(bytes, "Owner run grant")
    required_keys = String["schema", "work_id", "grant", "run_id", "scope",
        "attempt_limit", "expires_utc", "commit", "tree", "file_sha256s",
        "owner_record", "candidate_sha256", "review_sha256", "input_manifest_sha256"]
    append!(required_keys, grant == :grant1 ?
        String[] :
        ["grant1_table_object_sha256", "grant1_table_canonical_sha256",
         "grant1_build_record_sha256", "grant1_custody_sha256"])
    Set(keys(record)) == Set(required_keys) ||
        throw(A1Error(:INVALID_GRANT, "Owner grant field set differs from the frozen schema"))
    record["schema"] == GRANT_RECORD_SCHEMA ||
        throw(A1Error(:INVALID_GRANT, "Owner grant schema version differs"))
    record["work_id"] == WORK_ID == options["--work-id"] ||
        throw(A1Error(:WORK_ID_MISMATCH, "Owner grant work ID differs"))
    expected_grant = grant == :grant1 ? 1 : 2
    _record_integer(record["grant"], "grant number") == expected_grant ||
        throw(A1Error(:GRANT_MISMATCH, "Owner grant number differs from this launcher"))
    _required_string(record, "run_id") == options["--run-id"] ||
        throw(A1Error(:RUN_ID_MISMATCH, "Owner grant run ID differs"))
    expected_scope = grant == :grant1 ? GRANT1_SCOPE : GRANT2_SCOPE
    _required_string(record, "scope") == expected_scope ||
        throw(A1Error(:GRANT_SCOPE_MISMATCH, "Owner grant scope differs"))
    _record_integer(record["attempt_limit"], "attempt limit") == 1 ||
        throw(A1Error(:INVALID_GRANT, "Owner grant must authorize one attempt"))
    expiry = _parse_utc(record["expires_utc"], "grant expiry")
    ceiling = _parse_utc(GRANT_EXPIRY_CEILING, "frozen expiry ceiling")
    expiry <= ceiling || throw(A1Error(:GRANT_EXPIRY_TOO_LATE,
                                       "grant expiry exceeds the frozen ceiling"))
    now() <= expiry || throw(A1Error(:GRANT_EXPIRED, "Owner grant has expired"))
    _record_sha(record["candidate_sha256"], "grant candidate digest") == options["--candidate-sha256"] ||
        throw(A1Error(:IDENTITY_MISMATCH, "grant candidate digest differs"))
    _record_sha(record["review_sha256"], "grant review digest") == options["--review-sha256"] ||
        throw(A1Error(:IDENTITY_MISMATCH, "grant review digest differs"))
    _record_sha(record["input_manifest_sha256"], "grant input manifest digest") ==
        options["--input-manifest-sha256"] ||
        throw(A1Error(:IDENTITY_MISMATCH, "grant input manifest digest differs"))
    owner = _required_object(record["owner_record"], "Owner decision reference")
    _require_record_keys(owner, ("locator", "sha256"), "Owner decision reference")
    Set(keys(owner)) == Set(("locator", "sha256")) ||
        throw(A1Error(:INVALID_GRANT, "Owner decision reference has unknown fields"))
    owner_path = _safe_join(ledger_root, _safe_relative_path(
        _required_string(owner, "locator", "Owner decision locator")))
    read_verified_bytes(owner_path, _record_sha(owner["sha256"], "Owner decision digest"),
                        "Owner decision record")
    if grant == :grant2
        _require_record_keys(record,
            ("grant1_table_object_sha256", "grant1_table_canonical_sha256",
             "grant1_build_record_sha256", "grant1_custody_sha256"), "grant-2 Owner grant")
        for (record_key, option_key) in (
            ("grant1_table_object_sha256", "--table-object-sha256"),
            ("grant1_table_canonical_sha256", "--table-canonical-sha256"),
            ("grant1_build_record_sha256", "--build-record-sha256"),
            ("grant1_custody_sha256", "--grant1-custody-sha256"))
            _record_sha(record[record_key], record_key) == options[option_key] ||
                throw(A1Error(:IDENTITY_MISMATCH, string(record_key, " differs")))
        end
    end
    return record
end

function _validate_input_manifest(bytes::AbstractVector{UInt8}, options::AbstractDict,
                                  grant::Symbol, ledger_root::AbstractString)
    manifest = _record_object(bytes, "runtime input manifest")
    _require_record_keys(manifest, ("schema", "work_id", "grant", "run_id", "files"),
                         "runtime input manifest")
    Set(keys(manifest)) == Set(("schema", "work_id", "grant", "run_id", "files")) ||
        throw(A1Error(:INVALID_INPUT_MANIFEST, "runtime input manifest has unknown fields"))
    manifest["schema"] == INPUT_MANIFEST_SCHEMA ||
        throw(A1Error(:INVALID_INPUT_MANIFEST, "runtime input manifest schema differs"))
    manifest["work_id"] == WORK_ID ||
        throw(A1Error(:WORK_ID_MISMATCH, "runtime input manifest work ID differs"))
    _record_integer(manifest["grant"], "manifest grant number") == (grant == :grant1 ? 1 : 2) ||
        throw(A1Error(:GRANT_MISMATCH, "runtime input manifest grant differs"))
    _required_string(manifest, "run_id") == options["--run-id"] ||
        throw(A1Error(:RUN_ID_MISMATCH, "runtime input manifest run ID differs"))
    files = _required_object(manifest["files"], "runtime input files")
    required_roles = grant == :grant1 ?
        Set(("selection_identity_zstd", "superrad_fits", "superrad_grid",
             "superrad_source")) :
        Set(("selection_identity_zstd", "superrad_fits", "superrad_grid",
             "superrad_source", "public_sample", "mu_keys_zstd",
             "w_run_record_zstd", "w_results_zstd"))
    Set(keys(files)) == required_roles ||
        throw(A1Error(:INVALID_INPUT_MANIFEST, "runtime input role set differs from the grant"))
    static_digests = Dict(
        "superrad_fits" => S3.SUPERRAD_FITS_SHA256,
        "superrad_grid" => S3.SUPERRAD_GRID_SHA256,
        "superrad_source" => S3.SUPERRAD_SOURCE_SHA256,
        "public_sample" => S3.SUPERRAD_PUBLIC_SAMPLE_SHA256,
        "w_run_record_zstd" => S3.FROZEN_W_IDENTITIES.run_record_compressed_sha256,
        "w_results_zstd" => S3.FROZEN_W_IDENTITIES.results_compressed_sha256)
    plain_digests = Dict(
        "selection_identity_zstd" => S3.FROZEN_IDENTITY_SHA256,
        "mu_keys_zstd" => S3.FROZEN_MU_KEYS_SHA256,
        "w_run_record_zstd" => S3.FROZEN_W_IDENTITIES.run_record_content_sha256,
        "w_results_zstd" => S3.FROZEN_W_IDENTITIES.results_content_sha256)
    resolved = Dict{String,Any}()
    for role in sort!(collect(required_roles))
        entry = _required_object(files[role], string("input ", role))
        compressed = role in ("selection_identity_zstd", "mu_keys_zstd",
                              "w_run_record_zstd", "w_results_zstd")
        expected_keys = compressed ? ("path", "sha256", "content_sha256") : ("path", "sha256")
        _require_record_keys(entry, expected_keys, string("input ", role))
        Set(keys(entry)) == Set(expected_keys) ||
            throw(A1Error(:INVALID_INPUT_MANIFEST, string("input ", role, " has unknown fields")))
        relative = _safe_relative_path(_required_string(entry, "path", string(role, " path")))
        digest = _record_sha(entry["sha256"], string(role, " compressed/source digest"))
        haskey(static_digests, role) && digest != static_digests[role] &&
            throw(A1Error(:IDENTITY_MISMATCH, string(role, " source digest differs from the frozen source")))
        content_digest = if compressed
            value = _record_sha(entry["content_sha256"], string(role, " content digest"))
            value == plain_digests[role] ||
                throw(A1Error(:IDENTITY_MISMATCH, string(role, " content digest differs from the frozen source")))
            value
        else
            nothing
        end
        path = _safe_join(ledger_root, relative)
        resolved[role] = (relative_path=relative, path, sha256=digest,
                          content_sha256=content_digest)
    end
    for role in sort!(collect(required_roles))
        file = resolved[role]
        read_verified_bytes(file.path, file.sha256, role)
    end
    return (document=manifest, files=resolved)
end

function _verify_grant1_custody(options::AbstractDict, grant_record::AbstractDict)
    bytes = read_verified_bytes(options["--grant1-custody"],
                                options["--grant1-custody-sha256"],
                                "grant-1 custody record")
    custody = _record_object(bytes, "grant-1 custody record")
    required = (
        ("schema", "work_id", "run_id", "table_object_sha256",
         "table_canonical_sha256", "build_record_sha256",
         "table_object_reference", "table_canonical_reference", "build_record_reference",
         "qualification_record_reference", "qualification_record_sha256", "identity_sha256s"))
    _require_record_keys(custody, required, "grant-1 custody record")
    Set(keys(custody)) == Set(required) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 custody has unknown fields"))
    custody["schema"] == CUSTODY_RECORD_SCHEMA && custody["work_id"] == WORK_ID ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 custody identity differs"))
    _required_string(custody, "run_id", "grant-1 custody run ID")
    for (key, option_key) in (("table_object_sha256", "--table-object-sha256"),
                              ("table_canonical_sha256", "--table-canonical-sha256"),
                              ("build_record_sha256", "--build-record-sha256"))
        _record_sha(custody[key], string("grant-1 custody ", key)) == options[option_key] ||
            throw(A1Error(:IDENTITY_MISMATCH, string("grant-1 custody ", key, " differs")))
    end
    _record_sha(custody["table_object_sha256"], "custody table object") ==
        grant_record["grant1_table_object_sha256"] ||
        throw(A1Error(:IDENTITY_MISMATCH, "custodied table differs from the Owner grant"))
    _record_sha(custody["build_record_sha256"], "custody build record") ==
        grant_record["grant1_build_record_sha256"] ||
        throw(A1Error(:IDENTITY_MISMATCH, "custodied build record differs from the Owner grant"))
    for key in ("table_object_reference", "table_canonical_reference",
                "build_record_reference", "qualification_record_reference")
        _safe_relative_path(_required_string(custody, key, "grant-1 custody reference"))
    end
    identities = _required_object(custody["identity_sha256s"], "grant-1 identity digests")
    Set(keys(identities)) == Set(A1_IDENTITY_FIELDS) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 identity digest fields differ"))
    all(_valid_sha(value) for value in values(identities)) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 identity digest is invalid"))
    return custody
end

function _load_grant1_qualification(context)
    custody = context.custody
    custody_path = abspath(context.options["--grant1-custody"])
    output_root = dirname(dirname(custody_path))
    relative = _safe_relative_path(_required_string(custody,
        "qualification_record_reference", "grant-1 qualification reference"))
    path = _safe_join(output_root, relative)
    bytes = read_verified_bytes(path,
        _record_sha(custody["qualification_record_sha256"],
                    "grant-1 qualification digest"),
        "grant-1 qualification record")
    qualification = _record_object(bytes, "grant-1 qualification record")
    qualification["schema"] == "cyax-0252-a1-grant1-qualification-v2" &&
        qualification["work_id"] == WORK_ID &&
        qualification["run_id"] == custody["run_id"] ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 qualification identity differs"))
    Set(keys(qualification)) == Set(("schema", "work_id", "run_id", "fixtures")) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 qualification fields differ"))
    fixture_records = qualification["fixtures"]
    fixture_records isa AbstractVector && length(fixture_records) == 100 ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "Grant 1 fixture qualification count differs"))
    fixture_keys = Set{Tuple{BigRational,BigRational}}()
    fixtures = Dict{Tuple{BigRational,BigRational},S3.NodeBuildResult}()
    for item in fixture_records
        fixture = _fixture_from_record(item)
        alpha, spin = fixture.node.alpha, fixture.node.spin
        (alpha, spin) in fixture_keys &&
            throw(A1Error(:INVALID_CUSTODY_RECORD, "fixture coordinate is duplicated"))
        push!(fixture_keys, (alpha, spin))
        fixtures[(alpha, spin)] = fixture
    end
    return (record=qualification, sha256=custody["qualification_record_sha256"], fixtures)
end

function _verify_grant1_build_record(build_record::AbstractDict,
                                    custody::AbstractDict,
                                    options::AbstractDict, table::S3.RTable)
    build_record["table_canonical_sha256"] == options["--table-canonical-sha256"] &&
        build_record["identities"] == custody["identity_sha256s"] ||
        throw(A1Error(:TABLE_DIGEST_MISMATCH, "grant-1 build record does not bind the table"))
    build_record["node_list_content_sha256"] == table.node_list.content_sha256 &&
        build_record["node_list_compressed_sha256"] == table.node_list.compressed_sha256 &&
        build_record["node_list_canonical_sha256"] == table.node_list.canonical_sha256 ||
        throw(A1Error(:NODE_LIST_IDENTITY_MISMATCH,
                      "Grant 1 build record does not bind the table node list"))
    identities = _required_object(build_record["identities"], "grant-1 identities")
    Set(keys(identities)) == Set(A1_IDENTITY_FIELDS) &&
        all(_valid_sha(value) for value in values(identities)) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "Grant 1 identity fields or digests differ"))
    expected_recipe = _r_table_recipe()
    build_record["recipe"] == expected_recipe &&
        identities["recipe"] == _sha256_bytes(S3._canonical_json_bytes(expected_recipe)) ||
        throw(A1Error(:RECIPE_IDENTITY_MISMATCH,
                      "Grant 1 build recipe differs from the frozen recipe"))
    return true
end

function _with_verified_preflight(verified_base, preflight)
    return merge(verified_base, (; preflight))
end

function _verify_before_claim(verify::Function, claim::Function;
                             runtime_identity_check::Function=WP.runtime_identity,
                             prepare::Function=identity)
    try
        runtime_identity_check()
    catch
        throw(A1Error(:RUNTIME_IDENTITY_MISMATCH,
                      "Julia runtime identity check failed before attempt claim"))
    end
    verified = prepare(verify())
    return claim(verified)
end

function _verify_cli_files(options::AbstractDict, grant::Symbol, entrypoint_file;
                           allow_bootstrap_output::Bool=false)
    repo_root = normpath(joinpath(@__DIR__, "..", ".."))
    for key in ("--ledger-root", "--scratch-root", "--output-dir")
        isabspath(options[key]) ||
            throw(A1Error(:INVALID_ARGUMENTS, string(key, " must be an absolute path")))
    end
    ledger_root = _root_path(options["--ledger-root"])
    scratch_root = _root_path(options["--scratch-root"])
    output_root = _root_path(options["--output-dir"])
    isdir(ledger_root) || throw(A1Error(:ROOT_UNAVAILABLE, "ledger root is unavailable"))
    isdir(scratch_root) || throw(A1Error(:SCRATCH_UNAVAILABLE, "scratch root is unavailable"))
    _path_within_root(ledger_root, scratch_root) &&
        throw(A1Error(:PRIVATE_LEDGER_WRITE, "scratch root must be outside the ledger root"))
    _path_within_root(ledger_root, output_root) &&
        throw(A1Error(:PRIVATE_LEDGER_WRITE, "output root must be outside the ledger root"))
    if allow_bootstrap_output
        expected_event = joinpath(output_root, "events", string(grant, ".jsonl"))
        isdir(output_root) && readdir(output_root) == ["events"] &&
            isdir(dirname(expected_event)) && readdir(dirname(expected_event)) ==
                [basename(expected_event)] && isfile(expected_event) ||
            throw(A1Error(:OUTPUT_EXISTS, "bootstrapped output directory has unexpected contents"))
    else
        ispath(output_root) &&
            throw(A1Error(:OUTPUT_EXISTS, "output directory already exists"))
    end
    for (path_key, sha_key, label) in (
        ("--grant-record", "--grant-sha256", "Owner run grant"),
        ("--candidate-file", "--candidate-sha256", "adopted candidate"),
        ("--review-record", "--review-sha256", "independent implementation review"),
        ("--input-manifest", "--input-manifest-sha256", "runtime input manifest"))
        read_verified_bytes(options[path_key], options[sha_key], label)
    end
    harness_path = joinpath(@__DIR__, "a1_harness.jl")
    _sha256_file(harness_path) == options["--harness-sha256"] ||
        throw(A1Error(:CODE_IDENTITY_MISMATCH, "A1 harness source digest differs"))
    _sha256_file(entrypoint_file) == options["--entrypoint-sha256"] ||
        throw(A1Error(:CODE_IDENTITY_MISMATCH, "A1 launcher digest differs"))
    grant_bytes = read_verified_bytes(options["--grant-record"], options["--grant-sha256"],
                                      "Owner run grant")
    grant_record = _validate_grant_record(grant_bytes, options, grant, ledger_root)
    source_identity = _verify_source_tree(repo_root, grant_record)
    code_identity = _computed_code_identities(source_identity)
    manifest_bytes = read_verified_bytes(options["--input-manifest"],
        options["--input-manifest-sha256"], "runtime input manifest")
    manifest = _validate_input_manifest(manifest_bytes, options, grant, ledger_root)
    custody = nothing
    table = nothing
    build_record = nothing
    if grant == :grant2
        custody = _verify_grant1_custody(options, grant_record)
        grant1_root = dirname(dirname(abspath(options["--grant1-custody"])))
        for (option_key, custody_key) in (("--table-object", "table_object_reference"),
                                          ("--build-record", "build_record_reference"))
            expected_path = _safe_join(grant1_root,
                _safe_relative_path(custody[custody_key]))
            abspath(options[option_key]) == expected_path ||
                throw(A1Error(:INVALID_CUSTODY_RECORD,
                    string(option_key, " does not resolve to its grant-1 custody reference")))
        end
        build_bytes = read_verified_bytes(options["--build-record"],
            options["--build-record-sha256"], "grant-1 build record")
        build_record = _record_object(build_bytes, "grant-1 build record")
        build_keys = Set(("schema", "work_id", "run_id", "recipe", "identities",
            "node_list_content_sha256", "node_list_compressed_sha256",
            "node_list_canonical_sha256", "table_canonical_sha256",
            "table_object_sha256", "table_canonical_reference", "table_object_reference",
            "node_status_counts"))
        Set(keys(build_record)) == build_keys ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 build record fields differ"))
        build_record["schema"] == BUILD_RECORD_SCHEMA && build_record["work_id"] == WORK_ID &&
            build_record["run_id"] == custody["run_id"] ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 build identity differs from custody"))
        build_record["table_object_reference"] == custody["table_object_reference"] &&
            build_record["table_canonical_reference"] == custody["table_canonical_reference"] &&
            build_record["table_object_sha256"] == options["--table-object-sha256"] ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 build record does not bind custody"))
        canonical_path = _safe_join(grant1_root,
            _safe_relative_path(custody["table_canonical_reference"]))
        read_verified_bytes(canonical_path, options["--table-canonical-sha256"],
                            "grant-1 canonical table")
        table_bytes = read_verified_bytes(options["--table-object"],
            options["--table-object-sha256"], "grant-1 table object")
        table = load_verified_table(table_bytes, options["--table-object-sha256"],
                                    options["--table-canonical-sha256"])
        _verify_grant1_build_record(build_record, custody, options, table)
    end
    base = (grant=grant_record, source=source_identity, code_identity,
            manifest=manifest,
            ledger_root, scratch_root, output_root,
            options=Dict{String,String}(String(k) => String(v) for (k, v) in options),
            table, build_record, custody)
    qualification = grant == :grant2 ? _load_grant1_qualification(base) : nothing
    verified_base = merge(base, (grant1_qualification=qualification,))
    preflight = _preflight_inputs(manifest, ledger_root, scratch_root,
                                  options["--run-id"], grant)
    return _with_verified_preflight(verified_base, preflight)
end

function _os_build_identity()
    value = try
        if Sys.isapple()
            strip(read(`/usr/bin/sw_vers -buildVersion`, String))
        elseif Sys.islinux()
            strip(read(`uname -r`, String))
        elseif Sys.iswindows()
            strip(read(`cmd /c ver`, String))
        else
            string(Sys.KERNEL)
        end
    catch
        throw(A1Error(:OS_BUILD_UNAVAILABLE, "operating-system build identity is unavailable"))
    end
    isempty(value) && throw(A1Error(:OS_BUILD_UNAVAILABLE,
                                     "operating-system build identity is empty"))
    occursin(r"[\r\n]", value) &&
        throw(A1Error(:OS_BUILD_UNAVAILABLE, "operating-system build identity is malformed"))
    return string(Sys.KERNEL, "-", value)
end

function _runtime_identity(repo_root::AbstractString)
    executable = try
        String(first(Base.julia_cmd().exec))
    catch
        throw(A1Error(:RUNTIME_IDENTITY_UNAVAILABLE, "Julia executable identity is unavailable"))
    end
    isfile(executable) || throw(A1Error(:RUNTIME_IDENTITY_UNAVAILABLE,
                                         "Julia executable is not a readable file"))
    manifest_path = joinpath(repo_root, "Manifest.toml")
    isfile(manifest_path) || throw(A1Error(:RUNTIME_IDENTITY_UNAVAILABLE,
                                           "bound Julia Manifest is unavailable"))
    libm = S3.superrad_libm_identity()
    return Dict{String,Any}(
        "schema" => "cyax-0252-a1-runtime-identity-v1",
        "julia_version" => string(VERSION),
        "julia_binary_sha256" => _sha256_file(executable),
        "manifest_sha256" => _sha256_file(manifest_path),
        "nemo_version" => string(Base.pkgversion(Nemo)),
        "os_build" => _os_build_identity(),
        "architecture" => string(Sys.ARCH),
        "libm" => Dict("library" => basename(libm.path), "symbol" => libm.symbol))
end

function _run_scratch_root(context, grant::Symbol)
    suffix = grant == :grant1 ? "grant1" : "grant2"
    return mktempdir(_root_path(context.scratch_root);
                     prefix=string(context.grant["run_id"], "-", suffix, "-"),
                     cleanup=false)
end

function _path_within_root(root::AbstractString, target::AbstractString)
    relative = relpath(abspath(normpath(target)), _root_path(root))
    return relative == "." ||
        !(relative == ".." || startswith(relative,
            string("..", Base.Filesystem.path_separator)))
end

function _materialize_verified_zstd(file_identity, scratch_root::AbstractString,
                                    relative_output::AbstractString, label::AbstractString)
    compressed = read(file_identity.path)
    _sha256_bytes(compressed) == file_identity.sha256 ||
        throw(A1Error(:IDENTITY_MISMATCH, string(label, " compressed digest differs")))
    plain = _zstd_decompress(compressed, scratch_root)
    _sha256_bytes(plain) == file_identity.content_sha256 ||
        throw(A1Error(:IDENTITY_MISMATCH, string(label, " content digest differs")))
    destination = _safe_join(scratch_root, relative_output)
    _write_exclusive(destination, plain)
    return (path=destination, relative_path=replace(String(relative_output), '\\' => '/'),
            compressed_sha256=file_identity.sha256,
            content_sha256=file_identity.content_sha256)
end

function _preflight_inputs(manifest, ledger_root::AbstractString,
                           scratch_base::AbstractString, run_id::AbstractString,
                           grant::Symbol)
    _zstd_binary()
    scratch_root = _run_scratch_root((grant=Dict("run_id" => String(run_id)),
                                      scratch_root=String(scratch_base)), grant)
    compressed_assets = Dict{String,Any}()
    for role in sort!(collect(keys(manifest.files)))
        role in ("selection_identity_zstd", "mu_keys_zstd",
                 "w_run_record_zstd", "w_results_zstd") || continue
        file = manifest.files[role]
        compressed_assets[role] = _materialize_verified_zstd(file, scratch_root,
            string("preflight/", role, ".plain"), string("pre-entry ", role))
    end
    geometry = Dict{String,Any}()
    for role in (:wr, :wi)
        geometry[String(role)] = verify_geometry_role(role, ledger_root, scratch_root)
    end
    return (run_scratch_root=scratch_root, compressed=compressed_assets, geometry)
end

function _load_selection_inputs(context, scratch_root::AbstractString)
    file = context.manifest.files["selection_identity_zstd"]
    compressed = read(file.path)
    _sha256_bytes(compressed) == file.sha256 ||
        throw(A1Error(:IDENTITY_MISMATCH, "selection identity compressed digest differs"))
    prepared = context.preflight.compressed["selection_identity_zstd"]
    plain = read(prepared.path)
    _sha256_bytes(plain) == S3.FROZEN_IDENTITY_SHA256 ||
        throw(A1Error(:IDENTITY_MISMATCH, "preflight selection identity content digest differs"))
    parsed = try
        S3.parse_step3_json(plain)
    catch
        throw(A1Error(:INVALID_INPUT_MANIFEST, "selection identity is invalid JSON"))
    end
    parsed isa AbstractDict || throw(A1Error(:INVALID_INPUT_MANIFEST,
                                               "selection identity must be an object"))
    node_list = S3.load_frozen_nodes_json(plain;
        source_path=file.relative_path,
        expected_content_sha256=S3.FROZEN_IDENTITY_SHA256,
        expected_projection_sha256=S3.FROZEN_NODE_PROJECTION_SHA256)
    node_list = S3.FrozenNodeList(node_list.nodes, node_list.content_sha256,
        file.sha256, node_list.canonical_sha256, file.relative_path)
    frozen = S3.load_superrad_collision_lists(compressed;
        decompress_zstd=bytes -> begin
            _sha256_bytes(bytes) == file.sha256 ||
                throw(A1Error(:IDENTITY_MISMATCH, "selection identity changed after preflight"))
            copy(plain)
        end)
    frozen.compressed_identity_sha256 == file.sha256 ||
        throw(A1Error(:IDENTITY_MISMATCH, "selection identity compressed source differs"))
    held_raw = get(parsed, "held_out", nothing)
    held_raw isa AbstractVector && length(held_raw) == 60 ||
        throw(A1Error(:INVALID_INPUT_MANIFEST, "selection identity must contain 60 held-outs"))
    heldouts = [merge(S3._superrad_identity_pair(row, "held-out coordinate"),
                      (id=string("heldout-", index),))
                for (index, row) in enumerate(held_raw)]
    blind = S3._superrad_identity_pair(get(parsed, "blind", nothing), "blind coordinate")
    (blind.alpha, blind.spin) == (exact_rational(A1_BLIND_COORDINATE[1]),
                                  exact_rational(A1_BLIND_COORDINATE[2])) ||
        throw(A1Error(:SELECTION_MISMATCH, "blind fixture differs from the frozen coordinate"))
    return (node_list, heldouts=heldouts, blind,
            identity=(relative_path=file.relative_path,
                      compressed_sha256=file.sha256,
                      content_sha256=S3.FROZEN_IDENTITY_SHA256,
                      projection_sha256=S3.FROZEN_NODE_PROJECTION_SHA256),
            collision_lists=frozen)
end

function _load_geometry_and_superrad(context, scratch_root::AbstractString)
    fits_file = context.manifest.files["superrad_fits"]
    grid_file = context.manifest.files["superrad_grid"]
    source_file = context.manifest.files["superrad_source"]
    source_bytes = read_verified_bytes(source_file.path, S3.SUPERRAD_SOURCE_SHA256,
                                       "SuperRad source bytes")
    fits = S3.load_superrad_fits(fits_file.path;
                                  expected_sha256=S3.SUPERRAD_FITS_SHA256)
    grid = S3.load_superrad_grid(grid_file.path;
                                  expected_sha256=S3.SUPERRAD_GRID_SHA256)
    verified = Dict{String,Any}()
    for role in (:wr, :wi)
        asset = context.preflight.geometry[String(role)]
        parsed = S3.load_superrad_triangulation(
            _safe_join(scratch_root, asset.scratch_reference);
            expected_role=role, expected_schema_version=1,
            expected_content_sha256=asset.plain_sha256)
        verified[String(role)] = (asset, parsed)
    end
    wr_bound = S3.bind_superrad_triangulation(verified["wr"][2], grid)
    wi_bound = S3.bind_superrad_triangulation(verified["wi"][2], grid)
    bound = S3.SuperRadTriangulationSet(wr_bound, wi_bound;
                                         boundary_binding=:shared_hull)
    S3.verify_superrad_triangulation_set(bound)
    return (fits, grid, triangulations=bound, superrad_source_bytes=source_bytes,
            superrad_source_sha256=_sha256_bytes(source_bytes),
            geometry=Dict(role => Dict("relative_path" => value[1].relative_path,
                "compressed_sha256" => value[1].compressed_sha256,
                "plain_sha256" => value[1].plain_sha256)
                for (role, value) in verified),
            fit_identity=(relative_path=fits_file.relative_path,
                          source_sha256=fits.source_sha256,
                          coefficients_sha256=fits.coefficients_sha256),
            grid_identity=(relative_path=grid_file.relative_path,
                           source_sha256=grid.source_sha256,
                           ordered_data_sha256=grid.ordered_data_sha256))
end

function _load_grant2_sample_and_w(context, scratch_root::AbstractString)
    sample_file = context.manifest.files["public_sample"]
    sample_bytes = read_verified_bytes(sample_file.path, S3.SUPERRAD_PUBLIC_SAMPLE_SHA256,
                                       "public M33 sample")
    rows = WP.parse_sample_bytes(sample_bytes)
    length(rows) == S3.SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT ||
        throw(A1Error(:SAMPLE_COUNT_MISMATCH, "public sample row count differs"))

    mu_asset = context.preflight.compressed["mu_keys_zstd"]
    mu_keys = S3.load_mu_keys_json(mu_asset.path;
        expected_content_sha256=S3.FROZEN_MU_KEYS_SHA256,
        expected_count=S3.FROZEN_MU_KEY_COUNT)
    mu_points = WP.build_mu_points(rows)
    length(mu_points) == length(mu_keys.entries) ||
        throw(A1Error(:MU_KEY_COUNT_MISMATCH, "runtime and frozen mu-key counts differ"))
    all(mu_points[index].mu25_ev25 == mu_keys.entries[index].mu25_eV25 &&
        mu_points[index].origins == mu_keys.entries[index].origins
        for index in eachindex(mu_points)) ||
        throw(A1Error(:MU_KEY_IDENTITY_MISMATCH,
                      "runtime and frozen mu-key values or origins differ"))

    run_asset = context.preflight.compressed["w_run_record_zstd"]
    results_asset = context.preflight.compressed["w_results_zstd"]
    w_index = S3.load_w_bindings_json(run_asset.path, results_asset.path, mu_keys;
        expected_identity=S3.FROZEN_W_IDENTITIES,
        expected_mu_keys_sha256=S3.FROZEN_MU_KEYS_SHA256,
        expected_count=S3.FROZEN_W_SELECTED_COUNT, field=Nemo.ArbField(402))
    replay_mu = BigInt(27) // BigInt(10)^14
    replay_point = only(filter(point -> point.mu_ev == replay_mu, mu_points))
    replay_key = S3.mu_key_for(mu_keys, replay_mu^25)
    return (rows, mu_keys, mu_points, w_index,
            replay_mu, replay_point, replay_key,
            identities=(sample_sha256=sample_file.sha256,
                sample_row_count=length(rows), mu_key_sha256=mu_keys.content_sha256,
                w_run_record_content_sha256=run_asset.content_sha256,
                w_results_content_sha256=results_asset.content_sha256))
end

function _load_runtime_inputs(context, scratch_root::AbstractString, grant::Symbol)
    selection = _load_selection_inputs(context, scratch_root)
    superrad = _load_geometry_and_superrad(context, scratch_root)
    grant == :grant1 && return merge(selection, superrad,
                                      (scratch_root=String(scratch_root),))
    sample_and_w = _load_grant2_sample_and_w(context, scratch_root)
    return merge(selection, superrad, sample_and_w,
                 (scratch_root=String(scratch_root),))
end

function _record_as_json(value)
    safe = _json_safe(value)
    _assert_path_free(safe)
    return safe
end

struct _A1PointRateFactors
    mass_msun::BigRational
    r_g::BigRational
    r_g25::BigRational
end

function _a1_point_rate_factors(mass::Rational)
    exact_mass = mass isa BigRational ? mass :
        BigRational(BigInt(numerator(mass)), BigInt(denominator(mass)))
    r_g = WP.c13_g_ev_inverse_per_msun() * exact_mass
    return _A1PointRateFactors(exact_mass, r_g, r_g^25)
end

function _point_rate_input(alpha, spin::Rational, mass::Rational;
                           mu_key=nothing, mu_point=nothing, row_id::Integer=1,
                           rate_factors::Union{Nothing,_A1PointRateFactors}=nothing)
    field = Nemo.ArbField(402)
    exact_mass, r_g, r_g25 = if isnothing(rate_factors)
        normalized_mass = mass isa BigRational ? mass :
            BigRational(BigInt(numerator(mass)), BigInt(denominator(mass)))
        (normalized_mass, WP.c13_g_ev_inverse_per_msun() * normalized_mass, nothing)
    else
        rate_factors.mass_msun == mass ||
            throw(ArgumentError("point-rate factors do not match mass_msun"))
        (rate_factors.mass_msun, rate_factors.r_g, rate_factors.r_g25)
    end
    r_g_ball = field(Nemo.QQ(r_g))
    s_ball = field(Nemo.QQ(spin))
    omega_h = s_ball / (2 * r_g_ball * (1 + sqrt(1 - s_ball^2)))
    threshold = S3.pair_threshold_eV(field; mass_msun=exact_mass)
    if isnothing(mu_key)
        alpha_exact = exact_rational(alpha)
        mu_exact = alpha_exact / r_g
        mu = field(Nemo.QQ(mu_exact))
        mu25 = mu_exact^25
        return S3.RateInput(alpha_exact, spin, mu, mu25, row_id,
                            omega_h, threshold; mu_origins=())
    end
    mu = WP.mu_from_mu25(field, mu_key.mu25_eV25;
                          mu_ev=isnothing(mu_point) ? nothing : mu_point.mu_ev)
    alpha25 = mu_key.mu25_eV25 * (isnothing(r_g25) ? r_g^25 : r_g25)
    alpha_ball = r_g_ball * mu
    return S3.rate_input_from_mu_key(alpha_ball, spin, mu, mu_key, row_id,
        omega_h, threshold; mass_msun=exact_mass, alpha25_eV25=alpha25)
end

_a1_production_kernel_evaluator(node, job, context) =
    S3.production_kernel_job(node, job, context)

function _guard_kernel_runtime_identity(result)
    observation = result isa S3.KernelJobResult ? S3.kernel_observation(result) : result
    observation isa S3.KernelObservation ||
        throw(A1Error(:INVALID_KERNEL_CALLBACK,
                      "kernel evaluator returned an invalid observation"))
    diagnostics = observation.diagnostics
    status = diagnostics isa AbstractDict ?
        get(diagnostics, "kernel_status", get(diagnostics, :kernel_status, nothing)) :
        hasproperty(diagnostics, :kernel_status) ?
            getproperty(diagnostics, :kernel_status) : nothing
    status in (:RUNTIME_IDENTITY_MISMATCH, "RUNTIME_IDENTITY_MISMATCH") &&
        throw(A1Error(:RUNTIME_IDENTITY_MISMATCH,
                      "kernel job runtime identity differs from the pre-entry runtime"))
    return result
end

function _direct_kernel(node::S3.TensorNode, mass::Rational;
                        job_runner::Union{Nothing,Function}=nothing,
                        kernel_evaluator::Function=_a1_production_kernel_evaluator)
    field = Nemo.ArbField(402)
    exact_mass = exact_rational(mass)
    mu = S3._node_mu_eV(node, exact_mass, 402)
    threshold = S3.pair_threshold_eV(field; mass_msun=exact_mass)
    input = S3.KernelInput(exact_mass, node.alpha, node.spin)
    observations = Any[]
    for job in S3.KERNEL_JOBS
        result = isnothing(job_runner) ?
            kernel_evaluator(node, job,
                (mass_msun=exact_mass, mu_eV=mu, threshold_eV=threshold)) :
            job_runner(input, job)
        _guard_kernel_runtime_identity(result)
        observation = result isa S3.KernelJobResult ? S3.kernel_observation(result) : result
        observation isa S3.KernelObservation ||
            throw(A1Error(:INVALID_KERNEL_CALLBACK, "fixture job runner returned an invalid observation"))
        push!(observations, observation)
    end
    return S3._node_result(node, exact_mass, mu, threshold, observations, field)
end

function _fixture_coordinates(table, runtime_inputs)
    membership = frozen_a1_memberships(table.node_list.nodes, runtime_inputs.heldouts;
        presence_by_coordinate=Dict((node.alpha, node.spin) => :present
            for node in table.node_list.nodes))
    node_keys = Set((node.alpha, node.spin) for node in table.node_list.nodes)
    by_key = Dict{Tuple{BigRational,BigRational},NamedTuple}()
    for point in (membership.a1_3_seams..., membership.pr1_seams...,
                  membership.a1_4_grid..., membership.heldouts...)
        key = (point.alpha, point.spin)
        key in node_keys && continue
        get!(by_key, key, point)
    end
    return [by_key[key] for key in sort!(collect(keys(by_key)))]
end

function _qualify_fixtures(table, runtime_inputs;
                           job_runner::Union{Nothing,Function}=nothing,
                           kernel_evaluator::Function=_a1_production_kernel_evaluator,
                           mass::Rational=S3.PREREGISTERED_NODE_MASS_MSUN)
    fixtures = Dict{Tuple{BigRational,BigRational},S3.NodeBuildResult}()
    for point in _fixture_coordinates(table, runtime_inputs)
        key = (point.alpha, point.spin)
        node = S3.TensorNode(point.id, point.alpha, point.spin)
        fixtures[key] = _direct_kernel(node, mass; job_runner, kernel_evaluator)
    end
    return fixtures
end

function _fit_rate(alpha, spin, r_g, fits)
    dimensionless = S3.fit_imaginary(Float64(alpha), Float64(spin), fits)
    isfinite(dimensionless) || return nothing
    return dimensionless / Float64(r_g)
end

function _production_result(input, table, runtime_inputs, seam_discrepancy, w_lookup;
                            projection_cache=Dict{Tuple{Int,Int},S3.RTable}())
    table_view = if input.alpha25 < S3.GRID_SWITCH^25
        projected_alpha = input.alpha25 < BigRational(S3.ALPHA_LOW)^25 ?
            S3.ALPHA_LOW : input.alpha
        try
            _interpolation_projection(table, projected_alpha, input.spin, projection_cache)
        catch err
            err isa S3.Step3Error || rethrow()
            return S3.RateResult(:unresolved, :low_table, nothing, nothing, nothing,
                nothing, nothing, nothing, nothing, err.category)
        end
    else
        table
    end
    row_map = S3._node_row_map(table_view)
    return S3.production_rate_preverified(input, table_view, runtime_inputs.grid,
        runtime_inputs.triangulations, runtime_inputs.fits, row_map;
        w_lookup, seam_discrepancy)
end

function _grid_reference(alpha, spin, r_g, runtime_inputs)
    try
        return S3.superrad_grid_point_preverified(Float64(alpha), Float64(spin),
            Float64(r_g), runtime_inputs.grid, runtime_inputs.triangulations)
    catch err
        err isa S3.Step3Error || rethrow()
        return nothing
    end
end

function _fixture_row(table, fixtures, coordinate)
    key = (exact_rational(coordinate.alpha), exact_rational(coordinate.spin))
    node_index = findfirst(row -> (row.node.alpha, row.node.spin) == key, table.rows)
    return isnothing(node_index) ? get(fixtures, key, nothing) : table.rows[node_index]
end

function _seam_comparisons(table, runtime_inputs, fixtures;
                           projection_cache=Dict{Tuple{Int,Int},S3.RTable}(),
                           grid_reference::Function=(alpha, spin, r_g, inputs) ->
                               _grid_reference(alpha, spin, r_g, inputs))
    membership = frozen_a1_memberships(table.node_list.nodes, runtime_inputs.heldouts;
        presence_by_coordinate=Dict((node.alpha, node.spin) => :present
            for node in table.node_list.nodes))
    coordinates = vcat(membership.a1_3_seams, membership.pr1_seams)
    results = A1SeamComparison[]
    mass = S3.PREREGISTERED_NODE_MASS_MSUN
    r_g = WP.c13_g_ev_inverse_per_msun() * mass
    field = Nemo.ArbField(402)
    for coordinate in coordinates
        kernel_row = _fixture_row(table, fixtures, coordinate)
        isnothing(kernel_row) && throw(A1Error(:MISSING_FIXTURE, "seam fixture was not qualified"))
        kernel_qualified = kernel_row.status == :QUALIFIED
        interpolation = try
            _interpolate_r(table, coordinate.alpha, coordinate.spin; projection_cache)
        catch err
            err isa S3.Step3Error || rethrow()
            nothing
        end
        interpolation_diagnosis = isnothing(interpolation) ? :INTERPOLATION_FAILURE : :none
        mu = coordinate.alpha / r_g
        carrier = field(Nemo.QQ(coordinate.spin * mu * coordinate.alpha^8 / 48))
        low = isnothing(interpolation) ? nothing : carrier * interpolation.r
        grid_point = grid_reference(coordinate.alpha, coordinate.spin, r_g, runtime_inputs)
        reference = !isnothing(grid_point) && grid_point.status == :FINITE ?
            grid_point.w_eV : nothing
        diagnosis = if !kernel_qualified
            something(kernel_row.failure, :PAIR_QUALIFICATION_FAILED)
        elseif isnothing(reference)
            isnothing(grid_point) ? :GRID_REFERENCE_UNAVAILABLE : grid_point.detail
        else
            interpolation_diagnosis
        end
        margin = kernel_qualified ? kernel_row.margin : nothing
        comparison_available = kernel_qualified && !isnothing(reference) &&
                               !isnothing(low) && !isnothing(margin)
        push!(results, A1SeamComparison(coordinate.id,
            comparison_available ? :present : :reference_limited,
            reference, low, margin; diagnosis))
    end
    return results
end

function _seam_discrepancy(seams)
    field = Nemo.ArbField(402)
    discrepancies = Any[]
    for row in seams
        (_finite_number(row.w_low_r) && _finite_number(row.w_superrad) &&
         !iszero(row.w_superrad)) || return nothing
        low = S3._arb(field, row.w_low_r)
        reference = S3._arb(field, row.w_superrad)
        push!(discrepancies, abs(low / reference - 1))
    end
    isempty(discrepancies) && return nothing
    return maximum(discrepancies)
end

function _grid_comparisons(table, runtime_inputs, seams, fixtures;
                           w_lookup=(mu25, row) -> nothing, seam_discrepancy=nothing,
                           projection_cache=Dict{Tuple{Int,Int},S3.RTable}(),
                           rate_evaluator::Function=_production_result)
    membership = frozen_a1_memberships(table.node_list.nodes, runtime_inputs.heldouts;
        presence_by_coordinate=Dict((node.alpha, node.spin) => :present
            for node in table.node_list.nodes))
    discrepancy = seam_discrepancy
    if isnothing(discrepancy)
        seam_check = a1_check_3(seams)
        seam_check.status == :PASS && (discrepancy = _seam_discrepancy(seams))
    end
    coordinates = membership.a1_4_grid
    results = A1GridComparison[]
    mass = S3.PREREGISTERED_NODE_MASS_MSUN
    for coordinate in coordinates
        kernel = _fixture_row(table, fixtures, coordinate)
        isnothing(kernel) && throw(A1Error(:MISSING_FIXTURE, "A1-4 fixture was not qualified"))
        kernel_qualified = kernel.status == :QUALIFIED
        selected = kernel.jobs[4]
        rate = if kernel_qualified
            input = _point_rate_input(coordinate.alpha, coordinate.spin, mass)
            rate_evaluator(input, table, runtime_inputs, discrepancy, w_lookup;
                           projection_cache)
        else
            nothing
        end
        provenance_ok = coordinate.spin <= BigInt(95)//BigInt(100) ||
            (kernel_qualified && !isnothing(rate) && rate.status == :finite &&
             rate.source == :superrad_grid && !isnothing(rate.omega_r_eV) &&
             !isnothing(rate.w_eV))
        diagnosis = !kernel_qualified ? something(kernel.failure, :PAIR_QUALIFICATION_FAILED) :
            (isnothing(rate) ? :RATE_NOT_RUN : rate.status == :finite ? :none : rate.detail)
        comparison_available = kernel_qualified && !isnothing(rate) &&
            rate.status == :finite && !isnothing(rate.w_eV) && !isnothing(rate.omega_r_eV)
        push!(results, A1GridComparison(coordinate.id, coordinate.alpha,
            coordinate.spin, comparison_available ? :present : :reference_limited,
            isnothing(rate) ? nothing : rate.w_eV, selected.w_eV,
            isnothing(rate) ? nothing : rate.omega_r_eV, selected.omega_r_eV;
            high_spin_provenance_ok=provenance_ok, diagnosis))
    end
    return (results, discrepancy)
end

function _heldout_comparisons(table, runtime_inputs, fixtures;
                              projection_cache=Dict{Tuple{Int,Int},S3.RTable}())
    results = A1HeldoutComparison[]
    mass = S3.PREREGISTERED_NODE_MASS_MSUN
    for heldout in runtime_inputs.heldouts
        result = _fixture_row(table, fixtures, heldout)
        isnothing(result) && throw(A1Error(:MISSING_FIXTURE, "held-out fixture was not qualified"))
        interpolation = try
            _interpolate_r(table, heldout.alpha, heldout.spin; projection_cache)
        catch err
            err isa S3.Step3Error || rethrow()
            nothing
        end
        if result.status != :QUALIFIED || isnothing(interpolation)
            push!(results, A1HeldoutComparison(heldout.id, heldout.alpha,
                heldout.spin, :reference_limited,
                isnothing(interpolation) ? nothing : interpolation.r, nothing;
                diagnosis=result.status != :QUALIFIED ? something(result.failure,
                    :PAIR_QUALIFICATION_FAILED) : :INTERPOLATION_FAILURE))
            continue
        end
        r_g = WP.c13_g_ev_inverse_per_msun() * mass
        mu = heldout.alpha / r_g
        carrier = Nemo.ArbField(402)(Nemo.QQ(heldout.spin)) *
            Nemo.ArbField(402)(Nemo.QQ(mu)) *
            Nemo.ArbField(402)(Nemo.QQ(heldout.alpha))^8 / 48
        kernel_r = result.jobs[4].w_eV / carrier
        push!(results, A1HeldoutComparison(heldout.id, heldout.alpha,
            heldout.spin, :present, interpolation.r, kernel_r))
    end
    return results
end

function _unique_census_rows(rows::AbstractVector)
    selected = Dict{Tuple{BigRational,BigRational},Any}()
    for row in rows
        key = (row.mass_msun, row.spin)
        get!(selected, key, row)
    end
    result = sort!(collect(values(selected)); by=row -> row.row_id)
    length(result) == 1822 || throw(A1Error(:CENSUS_TUPLE_COUNT_MISMATCH,
                                              "public sample does not contain 1,822 unique tuples"))
    return result
end

function _nlo_node_value(node, mass::Rational)
    field = Nemo.ArbField(402)
    r_g = WP.c13_g_ev_inverse_per_msun() * mass
    mu = field(Nemo.QQ(node.alpha / r_g))
    runtime = WP.Runtime(field, Nemo.AcbField(402), Dict{String,Any}())
    try
        value, _, _ = WP.nlo_imaginary_frequency(runtime; mu,
            mass_msun=BigRational(BigInt(numerator(mass)), BigInt(denominator(mass))),
            spin=node.spin, argument=string("a1-node-", node.id),
            alpha_override=node.alpha)
        return value
    catch err
        err isa WP.Step2aError || rethrow()
        return nothing
    end
end

function _table_low_rate(table, alpha, spin, mass::Rational;
                         projection_cache=Dict{Tuple{Int,Int},S3.RTable}())
    interpolation = try
        _interpolate_r(table, alpha, spin; projection_cache)
    catch err
        err isa S3.Step3Error || rethrow()
        return nothing
    end
    r_g = WP.c13_g_ev_inverse_per_msun() * mass
    mu = alpha / r_g
    field = Nemo.ArbField(402)
    carrier = field(Nemo.QQ(spin * mu * alpha^8 / 48))
    return carrier * interpolation.r
end

const A1_MEMORY_RECLAIM_BATCH_ROWS = 8

function _release_a1_temporary_memory!()
    GC.gc(true)
    # BigInt-backed Arb/FLINT finalizers can make newly unreachable objects
    # reclaimable only after the first full collection has run them.
    GC.gc(true)
    yield()
    return nothing
end

function _a1_fit_and_nodes(context, runtime_inputs, seam_discrepancy;
                           projection_cache=Dict{Tuple{Int,Int},S3.RTable}(),
                           low_side_cache=Dict{Tuple{Int,Int},S3.RTable}(),
                           census_rows=nothing,
                           nlo_evaluator::Function=_nlo_node_value,
                           fit_evaluator::Function=_fit_rate,
                           rate_evaluator::Function=_production_result)
    table = context.table
    options = context.options
    w_lookup = S3.production_w_lookup(runtime_inputs.w_index)
    fit_comparisons = A1RateComparison[]
    nlo_comparisons = A1RateComparison[]
    residuals = A1NodeResidual[]
    mass = S3.PREREGISTERED_NODE_MASS_MSUN

    for (node_index, row) in enumerate(table.rows)
        node = row.node
        input = _point_rate_input(node.alpha, node.spin, mass)
        result = rate_evaluator(input, table, runtime_inputs,
                                seam_discrepancy, w_lookup; projection_cache)
        fit = fit_evaluator(node.alpha, node.spin,
                            WP.c13_g_ev_inverse_per_msun() * mass,
                            runtime_inputs.fits)
        fit_status = result.status == :finite && !isnothing(fit) ? :present : :reference_limited
        fit_diagnosis = result.status != :finite ? result.detail :
            isnothing(fit) ? :FIT_REFERENCE_UNAVAILABLE : :none
        push!(fit_comparisons, A1RateComparison(string("node-", node.id), fit_status,
            result.w_eV, fit, "node"; diagnosis=fit_diagnosis))
        nlo = nlo_evaluator(node, mass)
        nlo_status = result.status == :finite && !isnothing(nlo) ? :present : :reference_limited
        nlo_diagnosis = result.status != :finite ? result.detail :
            isnothing(nlo) ? :NLO_REFERENCE_UNAVAILABLE : :none
        push!(nlo_comparisons, A1RateComparison(string("nlo-", node.id), nlo_status,
            result.w_eV, nlo, "node"; diagnosis=nlo_diagnosis))
        low = nothing
        node.alpha >= first(A1_SEAM_ALPHAS) && node.alpha <= last(A1_SEAM_ALPHAS) &&
            (low = _table_low_rate(table, node.alpha, node.spin, mass;
                                   projection_cache=low_side_cache))
        node_status = row.status == :QUALIFIED && result.status == :finite &&
                      !isnothing(nlo) ? :QUALIFIED : :REFERENCE_LIMITED
        kernel_w = if row.status == :QUALIFIED && length(row.jobs) >= 4
            row.jobs[4].w_eV
        else
            nothing
        end
        omega_h = input.omega_h_eV
        kernel_omega_r = row.status == :QUALIFIED && length(row.jobs) >= 4 ?
            row.jobs[4].omega_r_eV : nothing
        gm_omega = if !isnothing(kernel_omega_r) && _finite_number(kernel_omega_r)
            (WP.c13_g_ev_inverse_per_msun() * mass) * kernel_omega_r
        else
            nothing
        end
        kernel_w_over_mu = if !isnothing(kernel_w) && _finite_number(kernel_w) &&
                              _finite_number(input.mu_eV) && !iszero(input.mu_eV)
            kernel_w / input.mu_eV
        else
            nothing
        end
        low_fit = isnothing(low) || isnothing(fit) ? nothing : _relative_difference(low, fit)
        low_nlo = isnothing(low) || isnothing(nlo) ? nothing : _relative_difference(low, nlo)
        diagnosis = if row.status != :QUALIFIED
            something(row.failure, :PAIR_QUALIFICATION_FAILED)
        elseif result.status != :finite
            result.detail
        elseif isnothing(nlo)
            :NLO_UNAVAILABLE
        else
            :none
        end
        push!(residuals, A1NodeResidual(node.id, node.alpha, node.spin, node_status,
            result.w_eV, nlo, node_status == :QUALIFIED ? row.margin : nothing;
            low_side_reconstruction=low,
            low_side_vs_fit=low_fit, low_side_vs_nlo=low_nlo, kernel_w,
            gm_omega, kernel_w_over_mu, diagnosis))
        node_index % 16 == 0 && _release_a1_temporary_memory!()
    end

    replay_mu = BigInt(27)//BigInt(10)^14
    replay_point = only(filter(point -> point.mu_ev == replay_mu, runtime_inputs.mu_points))
    replay_key = S3.mu_key_for(runtime_inputs.mu_keys, replay_mu^25)
    rows = isnothing(census_rows) ? _unique_census_rows(runtime_inputs.rows) : census_rows
    for (row_index, row) in enumerate(rows)
        input = _point_rate_input(replay_mu, row.spin, row.mass_msun;
            mu_key=replay_key, mu_point=replay_point, row_id=row.row_id)
        result = rate_evaluator(input, table, runtime_inputs,
                                seam_discrepancy, w_lookup; projection_cache)
        r_g = WP.c13_g_ev_inverse_per_msun() * row.mass_msun
        fit = fit_evaluator(input.alpha, row.spin, r_g, runtime_inputs.fits)
        status = result.status == :finite && !isnothing(fit) ? :present : :reference_limited
        push!(fit_comparisons, A1RateComparison(string("census-row-", row.row_id),
            status, result.w_eV, fit, "census";
            diagnosis=status == :present ? :none :
                result.status != :finite ? result.detail : :FIT_REFERENCE_UNAVAILABLE))
        if row_index % A1_MEMORY_RECLAIM_BATCH_ROWS == 0 || row_index == length(rows)
            _release_a1_temporary_memory!()
        end
    end
    fit_check = a1_check_2(fit_comparisons, nlo_comparisons)
    return (check=fit_check, fit_comparisons, nlo_comparisons, residuals,
            replay_mu, replay_key, replay_point)
end

function _arb_positive(value)
    value isa Nemo.ArbFieldElem && return Nemo.is_positive(value)
    return value isa Real && isfinite(value) && value > 0
end

function _registered_domain(alpha, spin)
    alpha_ceiling = alpha isa Nemo.ArbFieldElem ? parent(alpha)(1000) : BigInt(1000)//BigInt(1)
    return _arb_positive(alpha) && _arb_positive(alpha_ceiling - alpha) && 0 < spin < 1
end

function _arb_gt(left, right)
    (left isa Nemo.ArbFieldElem && right isa Nemo.ArbFieldElem) && begin
        difference = left - right
        Nemo.is_positive(difference) && return true
        (Nemo.is_negative(difference) || Nemo.is_zero(difference)) && return false
        return nothing
    end
    (left isa Real && right isa Real && isfinite(left) && isfinite(right)) || return nothing
    return left > right
end

function _rate_row_evidence(row, input, rate;
                            ymap_evaluator::Function=S3.superrad_y)
    mass_ok = row.mass_msun > 0
    spin_ok = 0 < row.spin < 1
    coordinates_ok = mass_ok && spin_ok
    alpha = input.alpha
    input_domain_ok = _registered_domain(alpha, row.spin)
    alpha64 = try
        Float64(alpha)
    catch
        NaN
    end
    spin64 = Float64(row.spin)
    map = try
        ymap_evaluator(alpha64, spin64)
    catch err
        err isa S3.Step3Error || rethrow()
        nothing
    end
    map_ok = !isnothing(map)
    y = map_ok ? map.y : NaN
    grid_domain = isfinite(alpha64) && alpha64 >= 0.05 && 0.6 <= spin64 <= 0.995
    expected_nan = rate.status == :NON_SUPERRADIANT && rate.detail == :expected_y_gt_one_nan
    endpoint_values = rate.status == :finite ?
        _endpoint_compatibility(rate.gamma_low_eV, rate.gamma_high_eV,
                                input.threshold_gamma_eV) : (nothing, nothing)
    return S3.RowEvidence(true, coordinates_ok, input_domain_ok,
        map_ok, grid_domain, y, expected_nan, rate.status == :finite,
        rate.saturation_strip === true, endpoint_values, expected_nan,
        rate.detail)
end

function _endpoint_compatibility(gamma_low, gamma_high, threshold)
    compatible(endpoint) = begin
        comparison = _arb_gt(endpoint, threshold)
        comparison isa Bool ? !comparison : nothing
    end
    return (compatible(gamma_low), compatible(gamma_high))
end

function _unavailable_evidence(row, detail::Symbol)
    coordinates_ok = row.mass_msun > 0 && 0 < row.spin < 1
    return S3.RowEvidence(true, coordinates_ok, false, false, false, NaN,
        false, false, false, (nothing, nothing), false, detail)
end

function _replay_node_overlap_ids(rows, nodes, replay_mu)
    node_coordinates = Set((node.alpha, node.spin) for node in nodes)
    overlap_ids = String[]
    for row in rows
        r_g = WP.c13_g_ev_inverse_per_msun() * row.mass_msun
        alpha = replay_mu * r_g
        (alpha, row.spin) in node_coordinates && push!(overlap_ids, string(row.row_id))
    end
    return unique!(overlap_ids)
end

function _population_evidence(runtime_inputs, table, seam_discrepancy;
                              projection_cache=Dict{Tuple{Int,Int},S3.RTable}(),
                              rate_evaluator::Function=_production_result,
                              ymap_evaluator::Function=S3.superrad_y)
    tallies = Any[]
    replay_evidence = nothing
    replay_key = runtime_inputs.replay_key
    replay_index = findfirst(point -> point.mu25_ev25 == replay_key.mu25_eV25,
                             runtime_inputs.mu_points)
    isnothing(replay_index) && throw(A1Error(:REPLAY_KEY_MISSING,
                                               "frozen 0.27 peV replay is absent"))
    w_lookup = S3.production_w_lookup(runtime_inputs.w_index)
    rate_factors = [_a1_point_rate_factors(row.mass_msun)
                    for row in runtime_inputs.rows]
    for (mu_index, point) in enumerate(runtime_inputs.mu_points)
        key = S3.mu_key_for(runtime_inputs.mu_keys, point.mu25_ev25)
        row_evidence = Vector{S3.RowEvidence}(undef, length(runtime_inputs.rows))
        for (row_index, row) in enumerate(runtime_inputs.rows)
            input = try
                _point_rate_input(point.mu25_ev25, row.spin, row.mass_msun;
                    mu_key=key, mu_point=point, row_id=row.row_id,
                    rate_factors=rate_factors[row_index])
            catch err
                err isa ArgumentError || err isa S3.Step3Error || rethrow()
                row_evidence[row_index] = _unavailable_evidence(row, :input_unavailable)
                continue
            end
            alpha = input.alpha
            if !_registered_domain(alpha, row.spin)
                row_evidence[row_index] = _unavailable_evidence(row, :outside_registered_domain)
                continue
            end
            rate = try
                rate_evaluator(input, table, runtime_inputs, seam_discrepancy,
                               w_lookup; projection_cache)
            catch err
                err isa S3.Step3Error || err isa A1Error || rethrow()
                row_evidence[row_index] = _unavailable_evidence(row, :rate_unavailable)
                continue
            end
            row_evidence[row_index] = _rate_row_evidence(row, input, rate;
                ymap_evaluator)
        end
        mu_index == replay_index && (replay_evidence = row_evidence)
        push!(tallies, S3.tally_rows(row_evidence))
        if mu_index % 8 == 0 || mu_index == length(runtime_inputs.mu_points)
            mu_index == replay_index || empty!(row_evidence)
            _release_a1_temporary_memory!()
        end
    end
    isnothing(replay_evidence) &&
        throw(A1Error(:REPLAY_KEY_MISSING, "frozen 0.27 peV replay evidence is absent"))
    overlap_ids = _replay_node_overlap_ids(runtime_inputs.rows,
        table.node_list.nodes, runtime_inputs.replay_mu)
    overlap_diagnostic = (status="COORDINATE_ONLY", overlap_count=length(overlap_ids),
        replay_row_count=length(runtime_inputs.rows), overlap_ids,
        retained_root_values_read=false,
        interpretation="table-node reuse makes the overlapping replay subset near-tautological")
    replay_check = a1_check_7(replay_evidence; multiplicities=ones(Int, length(replay_evidence)),
        expected_count=1838, target=47,
        overlap_ids, overlap_diagnostic, original_status="NOT_SUPPLIED_BY_V4")
    return (check=replay_check, replay_evidence, tallies,
            projection_cache_entries=length(projection_cache))
end

function _coverage_from_outputs(table, runtime_inputs, seams, grid_rows, heldouts;
                                qualification_fixtures=nothing)
    seed_presence = Dict((node.alpha, node.spin) => :present for node in table.node_list.nodes)
    seed_memberships = frozen_a1_memberships(table.node_list.nodes, runtime_inputs.heldouts;
        presence_by_coordinate=seed_presence)
    seam_coordinates = Dict(coordinate.id => (alpha=coordinate.alpha, spin=coordinate.spin)
        for coordinate in (seed_memberships.a1_3_seams..., seed_memberships.pr1_seams...))
    table_coordinates = Set((row.node.alpha, row.node.spin) for row in table.rows)
    presence = Dict{Tuple{BigRational,BigRational},Symbol}()
    grid_presence = Dict{Tuple{BigRational,BigRational},Symbol}()
    function record!(coordinate, status)
        key = _coordinate_pair(coordinate)
        status in (:present, :reference_limited, :absent) ||
            throw(A1Error(:INVALID_COVERAGE, "coverage status is invalid"))
        old = get(presence, key, :absent)
        rank(value) = value == :present ? 2 : value == :reference_limited ? 1 : 0
        rank(status) > rank(old) && (presence[key] = status)
    end
    for row in table.rows
        record!(row.node, row.status == :QUALIFIED ? :present : :reference_limited)
    end
    for row in seams
        coordinate = get(seam_coordinates, row.id, nothing)
        isnothing(coordinate) &&
            throw(A1Error(:INVALID_COVERAGE, "seam result has no frozen coordinate identity"))
        record!(coordinate, row.status)
    end
    if isnothing(grid_rows)
        # Without D, Grant 1 qualification and the table establish the frozen
        # grid coordinates; their A1-4 comparison status is reference-limited.
        qualification_fixtures isa AbstractDict ||
            throw(A1Error(:INVALID_COVERAGE,
                          "A1-4 comparisons are absent without Grant 1 qualification"))
        for coordinate in seed_memberships.a1_4_grid
            key = (coordinate.alpha, coordinate.spin)
            fixture = get(qualification_fixtures, key, nothing)
            if isnothing(fixture) && !(key in table_coordinates)
                grid_presence[key] = :absent
                record!(coordinate, :absent)
            else
                if !isnothing(fixture)
                    hasproperty(fixture, :status) ||
                        throw(A1Error(:INVALID_COVERAGE,
                                      "Grant 1 qualification fixture has no status"))
                    getproperty(fixture, :status) in (:QUALIFIED, :REFERENCE_LIMITED) ||
                        throw(A1Error(:INVALID_COVERAGE,
                                      "Grant 1 qualification fixture has an invalid status"))
                end
                grid_presence[key] = :reference_limited
                record!(coordinate, :reference_limited)
            end
        end
    else
        for row in grid_rows
            grid_presence[_coordinate_pair(row)] = row.status
            record!((alpha=row.alpha, spin=row.spin), row.status)
        end
    end
    for row in heldouts
        record!((alpha=row.alpha, spin=row.spin), row.status)
    end
    frozen = frozen_a1_memberships(table.node_list.nodes, runtime_inputs.heldouts;
                                   presence_by_coordinate=presence)
    expected = Dict("node" => 77, "A1-3-seam" => 21, "PR-1-seam" => 18,
        "A1-4-grid" => 43, "A1-4-higher-alpha" => 21, "blind" => 1,
        "A1-8-heldout" => 60)
    return (memberships=frozen, grid_presence,
        check=nb4_coverage(frozen.coverage;
        expected_distinct=177, expected_membership_counts=expected))
end

_not_run_check(id::AbstractString; reason="A1-1 did not pass") =
    _check_result(id, :NOT_RUN; reason)

_fixture_scalar(value) = S3.canonical_scalar(value)

function _fixture_job_record(observation, ordinal::Integer)
    job = S3.KERNEL_JOBS[ordinal]
    return Dict{String,Any}(
        "ordinal" => Int(ordinal), "bits" => job.bits, "depth" => job.depth,
        "status" => String(observation.status),
        "omega_r_eV" => _fixture_scalar(observation.omega_r_eV),
        "w_eV" => _fixture_scalar(observation.w_eV),
        "diagnostics" => S3._canonical_diagnostics(observation.diagnostics))
end

function _fixture_pair_record(pair::S3.PairCheck)
    fields = ("left_omega_r_eV", "right_omega_r_eV", "left_w_eV", "right_w_eV",
        "real_numerator_eV", "real_denominator_eV", "relative_real",
        "w_numerator_eV", "w_denominator_eV", "relative_w",
        "scaled_numerator_eV", "scaled_denominator_eV", "threshold_scaled",
        "real_limit", "w_relative_limit", "threshold_scaled_limit", "accepted_clause")
    record = Dict{String,Any}(
        "left_job" => pair.left_job, "right_job" => pair.right_job,
        "kind" => String(pair.kind), "status" => String(pair.status),
        "detail" => String(pair.detail))
    for field in fields
        record[field] = _fixture_scalar(getproperty(pair, Symbol(field)))
    end
    return record
end

function _fixture_qualification_record(key, row::S3.NodeBuildResult)
    (row.node.alpha, row.node.spin) == key && !isempty(row.node.id) ||
        throw(A1Error(:INVALID_FIXTURE_EVIDENCE,
                      "fixture row coordinates or ID are invalid"))
    length(row.jobs) == length(S3.KERNEL_JOBS) && length(row.pairs) == 4 ||
        throw(A1Error(:INVALID_FIXTURE_EVIDENCE, "fixture must retain all four kernel jobs"))
    jobs = [_fixture_job_record(job, ordinal) for (ordinal, job) in enumerate(row.jobs)]
    qualified_component = if row.status == :QUALIFIED
        Dict{String,Any}(jobs[end])
    else
        nothing
    end
    return Dict{String,Any}(
        "id" => row.node.id, "alpha" => key[1], "spin" => key[2],
        "mass_msun" => _fixture_scalar(row.mass_msun),
        "mu_eV" => _fixture_scalar(row.mu_eV),
        "threshold_eV" => _fixture_scalar(row.threshold_eV),
        "status" => String(row.status),
        "failure" => _fixture_scalar(row.failure),
        "r_value" => _fixture_scalar(row.r_value),
        "margin" => _fixture_scalar(row.margin),
        "jobs" => jobs,
        "pairs" => [_fixture_pair_record(pair) for pair in row.pairs],
        "qualified_component" => qualified_component)
end

function _fixture_from_record(value)
    record = _required_object(value, "Grant 1 fixture qualification")
    job_fields = Set(("ordinal", "bits", "depth", "status", "omega_r_eV", "w_eV",
                      "diagnostics"))
    pair_fields = Set(("left_job", "right_job", "kind", "status", "detail",
        "left_omega_r_eV", "right_omega_r_eV", "left_w_eV", "right_w_eV",
        "real_numerator_eV", "real_denominator_eV", "relative_real",
        "w_numerator_eV", "w_denominator_eV", "relative_w",
        "scaled_numerator_eV", "scaled_denominator_eV", "threshold_scaled",
        "real_limit", "w_relative_limit", "threshold_scaled_limit", "accepted_clause"))
    Set(keys(record)) == Set(("id", "alpha", "spin", "mass_msun", "mu_eV",
        "threshold_eV", "status", "failure", "r_value", "margin", "jobs",
        "pairs", "qualified_component")) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "fixture qualification fields differ"))
    alpha = _canonical_record_rational(record["alpha"])
    spin = _canonical_record_rational(record["spin"])
    node = S3.TensorNode(_required_string(record, "id"), alpha, spin)
    record["status"] in ("QUALIFIED", "REFERENCE_LIMITED") ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "fixture status is invalid"))
    job_records, pair_records = record["jobs"], record["pairs"]
    job_records isa AbstractVector && length(job_records) == length(S3.KERNEL_JOBS) &&
        pair_records isa AbstractVector && length(pair_records) == 4 ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "fixture job or pair evidence count differs"))
    jobs = Any[]
    for (ordinal, item) in enumerate(job_records)
        job = _required_object(item, "fixture kernel job")
        Set(keys(job)) == job_fields ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "fixture kernel job fields differ"))
        specification = S3.KERNEL_JOBS[ordinal]
        _record_integer(job["ordinal"], "fixture job ordinal") == ordinal &&
            _record_integer(job["bits"], "fixture job bits") == specification.bits &&
            _record_integer(job["depth"], "fixture job depth") == specification.depth ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "fixture kernel job identity differs"))
        diagnostics = _required_string(job, "diagnostics", "fixture kernel diagnostics")
        push!(jobs, S3.KernelObservation(Symbol(_required_string(job, "status")),
            _parse_c2_scalar(_required_string(job, "omega_r_eV")),
            _parse_c2_scalar(_required_string(job, "w_eV"));
            diagnostics=C2Diagnostics(diagnostics)))
    end
    pairs = Any[]
    for item in pair_records
        pair = _required_object(item, "fixture pair margin")
        Set(keys(pair)) == pair_fields ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "fixture pair fields differ"))
        parsed = Dict{String,Any}(String(key) => _parse_c2_scalar(
            _required_string(pair, String(key), "fixture pair $(key)"))
            for key in pair_fields if key ∉
                ("left_job", "right_job", "kind", "status", "detail"))
        push!(pairs, S3.PairCheck(_record_integer(pair["left_job"], "left job"),
            _record_integer(pair["right_job"], "right job"), Symbol(pair["kind"]),
            Symbol(pair["status"]);
            left_omega_r_eV=parsed["left_omega_r_eV"],
            right_omega_r_eV=parsed["right_omega_r_eV"],
            left_w_eV=parsed["left_w_eV"], right_w_eV=parsed["right_w_eV"],
            real_numerator_eV=parsed["real_numerator_eV"],
            real_denominator_eV=parsed["real_denominator_eV"],
            relative_real=parsed["relative_real"],
            w_numerator_eV=parsed["w_numerator_eV"],
            w_denominator_eV=parsed["w_denominator_eV"],
            relative_w=parsed["relative_w"],
            scaled_numerator_eV=parsed["scaled_numerator_eV"],
            scaled_denominator_eV=parsed["scaled_denominator_eV"],
            threshold_scaled=parsed["threshold_scaled"],
            real_limit=parsed["real_limit"],
            w_relative_limit=parsed["w_relative_limit"],
            threshold_scaled_limit=parsed["threshold_scaled_limit"],
            accepted_clause=parsed["accepted_clause"], detail=Symbol(pair["detail"])))
    end
    component = record["qualified_component"]
    if record["status"] == "QUALIFIED"
        component = _required_object(component, "qualified 402/16000 component")
        Set(keys(component)) == job_fields ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "qualified component fields differ"))
        expected = _fixture_job_record(last(jobs), 4)
        component == expected ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "qualified component differs from job 4"))
    else
        isnothing(component) ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "unqualified fixture has a selected component"))
    end
    return S3.NodeBuildResult(node,
        _parse_c2_scalar(_required_string(record, "mass_msun")),
        _parse_c2_scalar(_required_string(record, "mu_eV")),
        _parse_c2_scalar(_required_string(record, "threshold_eV")),
        Symbol(record["status"]), jobs, pairs,
        _parse_c2_scalar(_required_string(record, "r_value")),
        _parse_c2_scalar(_required_string(record, "margin")),
        _parse_c2_scalar(_required_string(record, "failure")))
end

function _fixture_qualification_records(fixtures)
    return [_fixture_qualification_record(key, row)
            for (key, row) in sort!(collect(fixtures); by=first)]
end

function _verify_fixture_coverage(table, runtime_inputs, fixtures)
    expected = Dict((point.alpha, point.spin) => String(point.id)
        for point in _fixture_coordinates(table, runtime_inputs))
    actual = Set(keys(fixtures))
    Set(keys(expected)) == actual ||
        throw(A1Error(:FIXTURE_IDENTITY_MISMATCH,
                      "Grant 1 fixture coordinates differ from the frozen Grant 2 set"))
    all(fixtures[key].node.id == expected[key] for key in keys(expected)) ||
        throw(A1Error(:FIXTURE_IDENTITY_MISMATCH,
                      "Grant 1 fixture IDs differ from the frozen Grant 2 set"))
    return true
end

function _check_record(check::A1CheckResult; started_utc=nothing, finished_utc=nothing)
    record = Dict{String,Any}("schema" => CHECK_RECORD_SCHEMA,
                              "work_id" => WORK_ID, "id" => check.id,
                              "status" => String(check.status), "details" => check.details)
    isnothing(started_utc) || (record["started_utc"] = String(started_utc))
    isnothing(finished_utc) || (record["finished_utc"] = String(finished_utc))
    return record
end

function _check_from_record(value, expected_id::AbstractString)
    record = _required_object(value, string("Grant 1 ", expected_id, " record"))
    Set(keys(record)) == Set(("schema", "work_id", "id", "status", "details")) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, string(expected_id, " record fields differ")))
    record["schema"] == CHECK_RECORD_SCHEMA &&
        record["work_id"] == WORK_ID && record["id"] == expected_id ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, string(expected_id, " record identity differs")))
    status = Symbol(_required_string(record, "status", string(expected_id, " status")))
    status in (:PASS, :FAIL, :UNAVAILABLE, :UNGATED, :NOT_RUN,
               A1_DIAGNOSTIC_STATUSES...) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, string(expected_id, " status is invalid")))
    details = _required_object(record["details"], string(expected_id, " details"))
    return A1CheckResult(String(expected_id), status,
                         Dict{String,Any}(String(key) => item for (key, item) in details))
end

function _check_with_phase!(recorder, output_root, id::AbstractString,
                            action::Function;
                            before_record::Function=() -> nothing)
    result = with_phase!(action, recorder, id)
    before_record()
    pair = [event for event in recorder.events if event["phase"] == id]
    starts = [event["timestamp_utc"] for event in pair if event["outcome"] == "STARTED"]
    finishes = [event["timestamp_utc"] for event in pair if event["outcome"] != "STARTED"]
    write_record!(output_root, string("checks/", id, ".json"),
        _check_record(result; started_utc=only(starts), finished_utc=only(finishes)))
    return result
end

function _contains_reference_limited(value)
    (value === :REFERENCE_LIMITED ||
     (value isa AbstractString && value == "REFERENCE_LIMITED")) && return true
    if value isa AbstractDict
        return any(_contains_reference_limited, values(value))
    elseif value isa NamedTuple
        return any(_contains_reference_limited, values(value))
    elseif value isa Tuple || value isa AbstractVector
        return any(_contains_reference_limited, value)
    end
    return false
end

function _diagnostic_check(check::A1CheckResult)
    status = check.status == :PASS ? :DIAGNOSTIC_PASS :
        _contains_reference_limited(check.details) ?
            :DIAGNOSTIC_REFERENCE_LIMITED :
        check.status == :FAIL ? :DIAGNOSTIC_FAIL :
        check.status == :UNAVAILABLE ? :DIAGNOSTIC_UNAVAILABLE :
        check.status == :UNGATED ? :DIAGNOSTIC_UNGATED :
        check.status == :NOT_RUN ? :DIAGNOSTIC_NOT_RUN : check.status
    status in A1_DIAGNOSTIC_STATUSES ||
        throw(A1Error(:INVALID_DIAGNOSTIC_STATUS,
                      "post-closure check has an unsupported status"))
    details = copy(check.details)
    details["gating_status"] = String(check.status)
    return A1CheckResult(check.id, status, details)
end

function _evaluate_ordered_result!(recorder, output_root, phase_id::AbstractString,
                                   check_id::AbstractString,
                                   closed_reason::Base.RefValue,
                                   diagnostic_stopped::Base.RefValue{Bool},
                                   action::Function;
                                   before_result_record::Function=() -> nothing)
    result = _check_with_phase!(recorder, output_root, phase_id, () -> begin
        was_closed = !isnothing(closed_reason[])
        check_id == "A1-5" && return _check_result(check_id, :UNGATED)
        if was_closed && diagnostic_stopped[] && check_id != "A1-5"
            return _check_result(check_id, :DIAGNOSTIC_NOT_RUN;
                                 reason="a prior diagnostic had a technical failure")
        end
        raw = try
            result = action()
            result isa A1CheckResult ||
                throw(A1Error(:INVALID_CHECK_RESULT,
                              "check callback returned an invalid result"))
            result.id == check_id ||
                throw(A1Error(:CHECK_ID_MISMATCH,
                              "check callback returned a different ID"))
            was_closed ? _diagnostic_check(result) : result
        catch err
            was_closed || rethrow()
            diagnostic_stopped[] = true
            return _check_result(check_id, :DIAGNOSTIC_TECHNICAL_FAILURE;
                error_category=err isa A1Error ? String(err.category) : "TECHNICAL_FAILURE",
                error_type=string(typeof(err)))
        end
        if was_closed
            return raw
        end
        if raw.status != :PASS
            closed_reason[] = string(check_id,
                " failed; verdict is closed and remaining checks are diagnostic")
        end
        return raw
    end; before_record=before_result_record)
    return result
end

function _evaluate_ordered_check!(checks::AbstractVector{A1CheckResult}, recorder,
                                  output_root, id::AbstractString,
                                  closed_reason::Base.RefValue, action::Function;
                                  diagnostic_stopped::Base.RefValue{Bool}=Ref(false),
                                  before_result_record::Function=() -> nothing)
    result = _evaluate_ordered_result!(recorder, output_root, id, id,
        closed_reason, diagnostic_stopped, action; before_result_record)
    push!(checks, result)
    return result
end

function _r_table_recipe()
    return Dict("schema" => "cyax-0252-a1-r-table-recipe-v1",
        "node_count" => 77, "precision_depth_jobs" => [[269, 8000], [269, 16000],
            [402, 8000], [402, 16000]], "selected_r_job" => [402, 16000],
        "comparison_bits" => 402)
end

function _computed_code_identities(source_identity)
    file_digests = Dict{String,String}(relative =>
        _record_sha(source_identity.file_sha256s[relative], string("bound file ", relative))
        for relative in A1_BOUND_FILES)
    recipe = _r_table_recipe()
    builder_payload = Dict("schema" => "cyax-0252-a1-builder-identity-v1",
        "bound_file_sha256s" => file_digests, "recipe" => recipe)
    kernel_files = ("scripts/cyax252_step2a/w_program.jl",
                    "scripts/cyax252_step3/core.jl",
                    "scripts/cyax252_step3/kernel.jl",
                    "scripts/cyax252_step3/step3.jl")
    kernel_payload = Dict("schema" => "cyax-0252-a1-kernel-config-identity-v1",
        "bound_file_sha256s" => Dict(path => file_digests[path] for path in kernel_files),
        "recipe" => recipe,
        "jobs" => [[job.bits, job.depth] for job in S3.KERNEL_JOBS],
        "selected_job" => [402, 16000], "comparison_bits" => 402,
        "rounding_contract" => S3.KERNEL_ROUNDING_CONTRACT,
        "operation_order" => S3.KERNEL_OPERATION_ORDER)
    return (builder=_sha256_bytes(S3._canonical_json_bytes(builder_payload)),
            kernel_config=_sha256_bytes(S3._canonical_json_bytes(kernel_payload)))
end

function _a1_identity_values(table, runtime_inputs, source_identity)
    data_bytes = S3._canonical_json_bytes(Dict(
        "fits_sha256" => runtime_inputs.fit_identity.source_sha256,
        "grid_sha256" => runtime_inputs.grid_identity.source_sha256,
        "wr_sha256" => runtime_inputs.geometry["wr"]["plain_sha256"],
        "wi_sha256" => runtime_inputs.geometry["wi"]["plain_sha256"]))
    recipe = _r_table_recipe()
    code = _computed_code_identities(source_identity)
    return Dict{String,String}(
        "superrad_code" => _sha256_bytes(runtime_inputs.superrad_source_bytes),
        "superrad_data" => _sha256_bytes(data_bytes),
        "y_map" => _record_sha(source_identity.file_sha256s[
            "scripts/cyax252_step3/superrad.jl"], "verified y-map source digest"),
        "kernel_config" => code.kernel_config,
        "builder" => code.builder,
        "recipe" => _sha256_bytes(S3._canonical_json_bytes(recipe)),
        "node_list" => runtime_inputs.node_list.content_sha256)
end

function _phase!(recorder::PhaseRecorder, phase::AbstractString, action::Function; kwargs...)
    return with_phase!(action, recorder, phase; kwargs...)
end

function _preentry_record(context, grant::Symbol)
    attempt = grant == :grant1 ? 1 : 2
    claim_reference = string("team-evidence/step3/a1/attempts/", WORK_ID,
                             "-grant-", attempt, "-", context.grant["run_id"], ".json")
    return Dict{String,Any}(
        "schema" => "cyax-0252-a1-pre-entry-v1", "work_id" => WORK_ID,
        "grant" => grant == :grant1 ? 1 : 2, "run_id" => context.grant["run_id"],
        "scope" => context.grant["scope"], "commit" => context.source.commit,
        "tree" => context.source.tree,
        "source_file_sha256s" => context.source.file_sha256s,
        "candidate_sha256" => context.grant["candidate_sha256"],
        "review_sha256" => context.grant["review_sha256"],
        "input_manifest_sha256" => context.options["--input-manifest-sha256"],
        "attempt_claim_reference" => claim_reference)
end

function _claim_attempt!(context, grant::Symbol)
    attempt = grant == :grant1 ? 1 : 2
    relative = string("team-evidence/step3/a1/attempts/", WORK_ID,
                      "-grant-", attempt, "-", context.grant["run_id"], ".json")
    record = Dict{String,Any}(
        "schema" => "cyax-0252-a1-attempt-claim-v1", "work_id" => WORK_ID,
        "grant" => attempt, "run_id" => context.grant["run_id"],
        "scope" => context.grant["scope"], "grant_sha256" =>
            context.options["--grant-sha256"], "attempt_limit" => 1,
        "claimed_utc" => Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SS") * "Z")
    digest = write_record!(context.ledger_root, relative, record)
    return merge(context, (attempt_claim=(relative_path=relative, sha256=digest),))
end

function _write_exit_record!(output_root, grant::Symbol, run_id::AbstractString,
                             status::Integer, reason::AbstractString)
    name = grant == :grant1 ? "grant1-exit.json" : "grant2-exit.json"
    return write_record!(output_root, string("records/", name), Dict(
        "schema" => "cyax-0252-a1-exit-v1", "work_id" => WORK_ID,
        "grant" => grant == :grant1 ? 1 : 2, "run_id" => String(run_id),
        "exit_status" => Int(status), "reason" => String(reason)))
end

function _table_job_record(table)
    return _json_safe([Dict("node_id" => row.node.id,
        "alpha" => row.node.alpha, "spin" => row.node.spin,
        "status" => String(row.status), "failure" => row.failure,
        "jobs" => [Dict("precision" => job.diagnostics.precision,
                        "bits" => job.diagnostics.bits,
                        "depth" => job.diagnostics.depth,
                        "status" => String(job.status)) for job in row.jobs],
        "pairs" => [Dict("left_job" => pair.left_job, "right_job" => pair.right_job,
                         "kind" => String(pair.kind), "status" => String(pair.status),
                         "detail" => String(pair.detail)) for pair in row.pairs])
        for row in table.rows])
end

function _grant1_build_and_qualify!(context, recorder::PhaseRecorder, runtime_inputs;
                                   kernel_evaluator::Function=_a1_production_kernel_evaluator,
                                   r_table_grid::S3.GridSpec=S3.FROZEN_GRID)
    options = context.options
    code_identity = context.code_identity
    table_ref = Ref{Any}(nothing)
    identity_ref = Ref{Any}(nothing)
    _phase!(recorder, "table_build_start", () -> begin
        write_record!(context.output_root, "records/grant1-build-start.json", Dict(
            "schema" => "cyax-0252-a1-build-start-v1", "work_id" => WORK_ID,
            "run_id" => context.grant["run_id"], "node_count" => 77,
            "builder_sha256" => code_identity.builder,
            "kernel_config_sha256" => code_identity.kernel_config))
        nothing
    end)
    _phase!(recorder, "table_build_end", () -> begin
        guarded_kernel_evaluator = (node, job, kernel_context) ->
            _guard_kernel_runtime_identity(
                kernel_evaluator(node, job, kernel_context))
        table = S3.build_r_table(runtime_inputs.node_list, r_table_grid;
            expected_identity_sha256=r_table_grid.identity_sha256,
            builder_identity=code_identity.builder,
            kernel_config_identity=code_identity.kernel_config,
            kernel_job=guarded_kernel_evaluator, comparison_bits=402)
        S3.verify_table(table)
        table_ref[] = table
        write_record!(context.output_root, "records/grant1-jobs.json", Dict(
            "schema" => "cyax-0252-a1-jobs-v1", "work_id" => WORK_ID,
            "run_id" => context.grant["run_id"], "nodes" => _table_job_record(table)))
        nothing
    end)
    table = table_ref[]
    isnothing(table) && throw(A1Error(:TABLE_BUILD_FAILED, "table build produced no table"))

    _phase!(recorder, "table_digest_freeze", () -> begin
        canonical_sha = S3.verify_table(table)
        canonical = copy(table.bytes)
        serialized = copy(table.bytes)
        object_sha = _sha256_bytes(serialized)
        canonical_sha == _sha256_bytes(canonical) ||
            throw(A1Error(:TABLE_DIGEST_MISMATCH, "canonical table digest changed"))
        _write_exclusive(_safe_join(context.output_root, "objects/grant1-r-table.canonical"),
                         canonical)
        _write_exclusive(_safe_join(context.output_root, "objects/grant1-r-table.c2"),
                         serialized)
        identities = _a1_identity_values(table, runtime_inputs, context.source)
        identity_ref[] = identities
        build_record = Dict("schema" => BUILD_RECORD_SCHEMA, "work_id" => WORK_ID,
            "run_id" => context.grant["run_id"], "recipe" => _r_table_recipe(),
            "identities" => identities, "node_list_content_sha256" => table.node_list.content_sha256,
            "node_list_compressed_sha256" => table.node_list.compressed_sha256,
            "node_list_canonical_sha256" => table.node_list.canonical_sha256,
            "table_canonical_sha256" => canonical_sha,
            "table_object_sha256" => object_sha,
            "table_canonical_reference" => "objects/grant1-r-table.canonical",
            "table_object_reference" => "objects/grant1-r-table.c2",
            "node_status_counts" => Dict(String(status) => count(row -> row.status == status,
                table.rows) for status in unique(getfield.(table.rows, :status))))
        build_sha = write_record!(context.output_root, "records/grant1-build.json", build_record)
        table_ref[] = (table=table, canonical_sha256=canonical_sha,
            object_sha256=object_sha, build_record_sha256=build_sha,
            build_record=build_record)
        nothing
    end)
    frozen = table_ref[]
    table = frozen.table

    qualification = Ref{Any}(nothing)
    qualification_sha = Ref{String}("")
    _phase!(recorder, "fixture_and_seam_qualification", () -> begin
        fixtures = _qualify_fixtures(table, runtime_inputs; kernel_evaluator)
        record = Dict("schema" => "cyax-0252-a1-grant1-qualification-v2",
            "work_id" => WORK_ID, "run_id" => context.grant["run_id"],
            "fixtures" => _fixture_qualification_records(fixtures))
        qualification[] = (record=record, fixtures=fixtures)
        S3.verify_table(table)
        qualification_sha[] = write_record!(context.output_root,
            "records/grant1-qualification.json", record)
        nothing
    end)
    qualified = qualification[]
    identity_map = identity_ref[]
    custody = Dict("schema" => CUSTODY_RECORD_SCHEMA, "work_id" => WORK_ID,
        "run_id" => context.grant["run_id"],
        "table_object_reference" => "objects/grant1-r-table.c2",
        "table_object_sha256" => frozen.object_sha256,
        "table_canonical_reference" => "objects/grant1-r-table.canonical",
        "table_canonical_sha256" => frozen.canonical_sha256,
        "build_record_reference" => "records/grant1-build.json",
        "build_record_sha256" => frozen.build_record_sha256,
        "qualification_record_reference" => "records/grant1-qualification.json",
        "qualification_record_sha256" => qualification_sha[],
        "identity_sha256s" => identity_map)
    custody_sha = write_record!(context.output_root, "records/grant1-custody.json", custody)
    return (table, frozen, qualified, custody_sha)
end

function _run_grant1!(context;
                      kernel_evaluator::Function=_a1_production_kernel_evaluator,
                      runtime_input_provider::Function=_load_runtime_inputs,
                      r_table_grid::S3.GridSpec=S3.FROZEN_GRID)
    recorder = context.recorder
    scratch = nothing
    state = nothing
    try
        loaded_state = _phase!(recorder, "input_and_geometry_verification", () -> begin
            runtime_identity = hasproperty(context, :runtime_identity) ?
                context.runtime_identity :
                _runtime_identity(normpath(joinpath(@__DIR__, "..", "..")))
            write_record!(context.output_root, "records/runtime-identity.json", runtime_identity)
            scratch = context.preflight.run_scratch_root
            loaded = hasproperty(context, :runtime_inputs) ? context.runtime_inputs :
                runtime_input_provider(context, scratch, :grant1)
            write_record!(context.output_root, "records/grant1-inputs.json", Dict(
                "schema" => "cyax-0252-a1-inputs-v1", "selection" => loaded.identity,
                "fits" => loaded.fit_identity, "grid" => loaded.grid_identity,
                "runtime_identity_sha256" => _sha256_bytes(S3._canonical_json_bytes(runtime_identity))))
            write_record!(context.output_root, "records/grant1-geometry.json", loaded.geometry)
            (runtime_identity=runtime_identity, inputs=loaded)
        end)
        runtime_inputs = loaded_state.inputs
        state = _grant1_build_and_qualify!(context, recorder, runtime_inputs;
            kernel_evaluator, r_table_grid)
        _phase!(recorder, "evidence_custody_handoff", () -> begin
            write_record!(context.output_root, "records/grant1-handoff.json", Dict(
                "schema" => "cyax-0252-a1-grant1-handoff-v1", "work_id" => WORK_ID,
                "run_id" => context.grant["run_id"],
                "custody_reference" => "records/grant1-custody.json",
                "custody_sha256" => state[4]))
            nothing
        end)
        _phase!(recorder, "exit", () -> _write_exit_record!(context.output_root,
            :grant1, context.grant["run_id"], 0, "COMPLETE"); exit_status=0)
        return 0
    catch err
        if isnothing(recorder.open_phase)
            try
                _phase!(recorder, "exit", () -> _write_exit_record!(context.output_root,
                    :grant1, context.grant["run_id"], 1,
                    err isa A1Error ? String(err.category) : "TECHNICAL_FAILURE"); exit_status=1)
            catch
            end
        end
        rethrow(err)
    end
end

function _runtime_inputs_record(runtime_inputs, runtime_identity)
    return Dict("schema" => "cyax-0252-a1-inputs-v1",
        "selection" => runtime_inputs.identity,
        "fits" => runtime_inputs.fit_identity,
        "grid" => runtime_inputs.grid_identity,
        "geometry" => runtime_inputs.geometry,
        "grant2_assets" => hasproperty(runtime_inputs, :identities) ?
            runtime_inputs.identities : nothing,
        "runtime_identity_sha256" => _sha256_bytes(S3._canonical_json_bytes(runtime_identity)))
end

function _tally_record(tally, ordinal::Integer, point)
    return Dict{String,Any}(
        "ordinal" => Int(ordinal),
        "mu25_eV25" => _json_safe(point.mu25_ev25),
        "counts" => Dict("C" => tally.counts.C, "X" => tally.counts.X,
                         "B" => tally.counts.B, "U" => tally.counts.U),
        "total" => tally.total,
        "lower_compatible_weight" => _json_safe(tally.lower_compatible_weight),
        "upper_compatible_weight" => _json_safe(tally.upper_compatible_weight),
        "unresolved_weight" => _json_safe(tally.unresolved_weight))
end

function _verify_projection_binding(table::S3.RTable,
                                    key::Tuple{Int,Int},
                                    projection::S3.RTable,
                                    table_rows::S3.RTableRowMap)
    alpha_index, spin_index = key
    1 <= alpha_index < length(table.grid.alpha_axis) &&
        1 <= spin_index < length(table.grid.spin_axis) ||
        throw(S3.Step3Error(:TABLE_CONTENT_CHANGED,
                            "cached projection key is outside the verified table"))
    projection.grid.alpha_axis == table.grid.alpha_axis[alpha_index:alpha_index+1] &&
        projection.grid.spin_axis == table.grid.spin_axis[spin_index:spin_index+1] ||
        throw(S3.Step3Error(:TABLE_CONTENT_CHANGED,
                            "cached projection does not match its verified table cell"))
    row_index = 0
    for alpha in table.grid.alpha_axis[alpha_index:alpha_index+1],
        spin in table.grid.spin_axis[spin_index:spin_index+1]
        row_index += 1
        table_row = get(table_rows, (alpha, spin), nothing)
        row_index <= length(projection.rows) &&
            projection.rows[row_index] === table_row ||
            throw(S3.Step3Error(:TABLE_CONTENT_CHANGED,
                                "cached projection rows differ from its verified table cell"))
    end
    row_index == length(projection.rows) ||
        throw(S3.Step3Error(:TABLE_CONTENT_CHANGED,
                            "cached projection row count differs from its verified table cell"))
    return nothing
end

function _verify_superrad_grid_bindings(grid, triangulations)
    S3.verify_superrad_grid_data(grid)
    geometries = triangulations.boundary_binding === :separate_triangulations ?
        (triangulations.wr, triangulations.wi,
         triangulations.wr_boundary, triangulations.wi_boundary) :
        (triangulations.wr, triangulations.wi)
    for geometry in geometries
        S3.verify_superrad_ordinate_binding(geometry, grid; verify_integrity=false)
    end
    S3.verify_superrad_triangulation_set(triangulations)
    return grid.ordered_data_sha256
end

function _write_tallies_if_missing!(context, population_state, runtime_inputs;
                                    before_record::Function=() -> nothing)
    relative = "records/per-mu-tallies.json"
    isfile(_safe_join(context.output_root, relative)) && return nothing
    tallies = isnothing(population_state) ? Any[] : population_state.tallies
    points = isnothing(runtime_inputs) ? nothing : runtime_inputs.mu_points
    records = isnothing(points) ? Any[] :
        [_tally_record(tally, index, points[index]) for (index, tally) in enumerate(tallies)]
    before_record()
    write_record!(context.output_root, relative, Dict(
        "schema" => "cyax-0252-a1-per-mu-tallies-v1", "work_id" => WORK_ID,
        "run_id" => context.grant["run_id"],
        "status" => isempty(records) ? "NOT_RUN" : "COMPLETE",
        "tallies" => records))
    return nothing
end

function _run_grant2!(context;
                      nlo_evaluator::Function=_nlo_node_value,
                      fit_evaluator::Function=_fit_rate,
                      rate_evaluator::Function=_production_result,
                      grid_reference::Function=_grid_reference,
                      seam_discrepancy_evaluator::Function=_seam_discrepancy,
                      ymap_evaluator::Function=S3.superrad_y,
                      runtime_input_provider::Function=_load_runtime_inputs,
                      population_evidence_provider::Function=_population_evidence,
                      check_result_stubs::AbstractDict{String,<:Function}=Dict{String,Function}(),
                      check_metric_hook::Union{Nothing,Function}=nothing,
                      low_side_projection_cache::Union{Nothing,
                          Dict{Tuple{Int,Int},S3.RTable}}=nothing)
    recorder = context.recorder
    runtime_inputs_ref = Ref{Any}(hasproperty(context, :runtime_inputs) ?
                                  context.runtime_inputs : nothing)
    population_state = Ref{Any}(nothing)
    projection_cache = Dict{Tuple{Int,Int},S3.RTable}()
    low_side_projection_cache = isnothing(low_side_projection_cache) ?
        Dict{Tuple{Int,Int},S3.RTable}() : low_side_projection_cache
    verify_integrity! = function ()
        S3.verify_table(context.table)
        S3._verify_node_row_map(context.table)
        table_rows = S3._node_row_map(context.table)
        for cache in (projection_cache, low_side_projection_cache)
            for (key, projection) in cache
                S3.verify_table(projection)
                _verify_projection_binding(context.table, key, projection,
                                           table_rows)
                S3._verify_node_row_map(projection)
            end
        end
        runtime_inputs = runtime_inputs_ref[]
        if !isnothing(runtime_inputs)
            _verify_superrad_grid_bindings(runtime_inputs.grid,
                                           runtime_inputs.triangulations)
        end
        return nothing
    end
    record_check_metric! = function (id, started_ns)
        isnothing(check_metric_hook) && return nothing
        elapsed_ns = time_ns() - started_ns
        GC.gc()
        peak_rss_bytes = Sys.maxrss()
        post_gc_heap_bytes = Base.gc_live_bytes()
        check_metric_hook(id, elapsed_ns, peak_rss_bytes, post_gc_heap_bytes)
        return nothing
    end
    try
        loaded_state = _phase!(recorder, "input_and_geometry_verification", () -> begin
            runtime_identity = hasproperty(context, :runtime_identity) ?
                context.runtime_identity :
                _runtime_identity(normpath(joinpath(@__DIR__, "..", "..")))
            write_record!(context.output_root, "records/runtime-identity.json", runtime_identity)
            write_record!(context.output_root, "records/grant2-grant1-custody.json",
                          Dict("schema" => "cyax-0252-a1-grant1-reference-v1",
                            "work_id" => WORK_ID,
                            "grant1_run_id" => context.custody["run_id"],
                            "custody_sha256" => context.options["--grant1-custody-sha256"],
                            "build_record_sha256" => context.options["--build-record-sha256"],
                            "qualification_record_sha256" =>
                                context.custody["qualification_record_sha256"]))
            scratch = context.preflight.run_scratch_root
            loaded = hasproperty(context, :runtime_inputs) ? context.runtime_inputs :
                runtime_input_provider(context, scratch, :grant2)
            _verify_fixture_coverage(context.table, loaded,
                                     context.grant1_qualification.fixtures)
            _verify_superrad_grid_bindings(loaded.grid, loaded.triangulations)
            write_record!(context.output_root, "records/grant2-inputs.json",
                          _runtime_inputs_record(loaded, runtime_identity))
            (runtime_identity=runtime_identity, inputs=loaded)
        end)
        runtime_identity = loaded_state.runtime_identity
        runtime_inputs = loaded_state.inputs
        runtime_inputs_ref[] = runtime_inputs
        table_identity = _phase!(recorder, "frozen_table_digest_verification", () -> begin
            S3.verify_table(context.table)
            canonical_path = _safe_join(dirname(dirname(abspath(context.options["--grant1-custody"]))),
                _safe_relative_path(context.custody["table_canonical_reference"]))
            canonical_bytes = read_verified_bytes(canonical_path,
                context.options["--table-canonical-sha256"], "grant-1 canonical table")
            canonical_sha = context.table.sha256
            object_sha = _sha256_file(context.options["--table-object"])
            canonical_sha == context.options["--table-canonical-sha256"] &&
                canonical_bytes == context.table.bytes &&
                canonical_sha == context.grant["grant1_table_canonical_sha256"] &&
                object_sha == context.options["--table-object-sha256"] &&
                canonical_sha == context.build_record["table_canonical_sha256"] &&
                object_sha == context.build_record["table_object_sha256"] ||
                throw(A1Error(:TABLE_DIGEST_MISMATCH,
                              "frozen Grant 1 table identity changed after preflight"))
            qualification = context.grant1_qualification
            write_record!(context.output_root, "records/grant1-table-consumption.json", Dict(
                "schema" => "cyax-0252-a1-table-consumption-v1", "work_id" => WORK_ID,
                "grant1_run_id" => context.custody["run_id"],
                "table_canonical_sha256" => canonical_sha,
                "table_object_sha256" => object_sha,
                "build_record_sha256" => context.options["--build-record-sha256"],
                "qualification_record_sha256" => qualification.sha256))
            (canonical_sha256=canonical_sha, object_sha256=object_sha)
        end)

        checks = A1CheckResult[]
        closed_reason = Ref{Union{Nothing,String}}(nothing)
        diagnostic_stopped = Ref(false)
        seam_state = Ref{Any}(nothing)
        fit_state = Ref{Any}(nothing)
        grid_state = Ref{Any}(nothing)
        heldout_state = Ref{Any}(nothing)
        tally_diagnostic_failure = Ref{Union{Nothing,A1Error}}(nothing)
        stubbed_action = (id, action) ->
            haskey(check_result_stubs, id) ? check_result_stubs[id]() : action()
        evaluate_check = (id, action) -> begin
            started_ns = isnothing(check_metric_hook) ? 0 : time_ns()
            result = _evaluate_ordered_check!(checks, recorder, context.output_root, id,
                closed_reason, () -> stubbed_action(id, action);
                diagnostic_stopped=diagnostic_stopped,
                before_result_record=() -> begin
                    verify_integrity!()
                    record_check_metric!(id, started_ns)
                end)
            _release_a1_temporary_memory!()
            return result
        end

        evaluate_check("A1-1", () -> begin
            expected = context.build_record["identities"]
            observed = _a1_identity_values(context.table, runtime_inputs, context.source)
            a1_check_1(expected, observed;
                expected_table_sha256=context.grant["grant1_table_canonical_sha256"],
                recorded_table_sha256=context.build_record["table_canonical_sha256"],
                consumed_table_sha256=table_identity.canonical_sha256)
        end)

        evaluate_check("A1-3", () -> begin
                seams = _seam_comparisons(context.table, runtime_inputs,
                    context.grant1_qualification.fixtures; projection_cache, grid_reference)
                check = a1_check_3(seams; seam_discrepancy_evaluator)
                discrepancy = check.status == :PASS ?
                    seam_discrepancy_evaluator(seams) : nothing
                if check.status == :PASS && isnothing(discrepancy)
                    check = _check_result("A1-3", :FAIL;
                        reason="D could not be represented as an exact Arb value")
                end
                seam_state[] = (seams=seams, check, discrepancy)
                check
            end)

        evaluate_check("A1-2", () -> begin
                seam = seam_state[]
                (isnothing(seam) || isnothing(seam.discrepancy)) &&
                    return _check_result("A1-2", :UNAVAILABLE;
                        diagnosis="Grant 2 A1-3 discrepancy is unavailable")
                fit_state[] = _a1_fit_and_nodes(context, runtime_inputs,
                    seam.discrepancy; projection_cache,
                    low_side_cache=low_side_projection_cache, nlo_evaluator,
                    fit_evaluator, rate_evaluator)
                fit_state[].check
            end)

        evaluate_check("A1-4", () -> begin
                seam = seam_state[]
                (isnothing(seam) || isnothing(seam.seams) ||
                 isnothing(seam.discrepancy)) &&
                    return _check_result("A1-4", :UNAVAILABLE;
                        diagnosis="Grant 2 seam evidence is unavailable")
                grid_rows, _ = _grid_comparisons(context.table, runtime_inputs,
                    seam.seams, context.grant1_qualification.fixtures;
                    seam_discrepancy=seam.discrepancy,
                    w_lookup=S3.production_w_lookup(runtime_inputs.w_index),
                    projection_cache, rate_evaluator)
                check = a1_check_4(grid_rows)
                grid_state[] = (rows=grid_rows, check)
                check
            end)

        evaluate_check("A1-5", () -> a1_check_5())

        evaluate_check("A1-6", () -> isnothing(fit_state[]) ?
                _check_result("A1-6", :UNAVAILABLE;
                    diagnosis="Grant 2 fit evidence is unavailable") :
                a1_check_6(fit_state[].residuals))

        evaluate_check("A1-7", () -> begin
                seam = seam_state[]
                (isnothing(seam) || isnothing(seam.discrepancy)) &&
                    return _check_result("A1-7", :UNAVAILABLE;
                        diagnosis="Grant 2 seam discrepancy is unavailable")
                population_state[] = population_evidence_provider(runtime_inputs, context.table,
                    seam.discrepancy; projection_cache, rate_evaluator,
                    ymap_evaluator)
                population_state[].check
            end)

        evaluate_check("A1-8", () -> begin
                held_rows = _heldout_comparisons(context.table, runtime_inputs,
                    context.grant1_qualification.fixtures; projection_cache)
                check = a1_check_8(held_rows;
                    node_coordinates=Set((node.alpha, node.spin)
                                         for node in context.table.node_list.nodes))
                heldout_state[] = (rows=held_rows, check)
                check
            end)

        nb4_started_ns = isnothing(check_metric_hook) ? 0 : time_ns()
        coverage = _evaluate_ordered_result!(recorder, context.output_root,
            "NB-4_distinct_coverage_count", "NB-4", closed_reason,
            diagnostic_stopped, () -> stubbed_action("NB-4", () -> begin
                (isnothing(seam_state[]) || isnothing(heldout_state[])) &&
                    return _check_result("NB-4", :UNAVAILABLE;
                        diagnosis="Grant 2 comparison evidence is incomplete")
                if !isnothing(grid_state[])
                    return _coverage_from_outputs(context.table, runtime_inputs,
                        seam_state[].seams, grid_state[].rows,
                        heldout_state[].rows).check
                end
                if seam_state[].check.status != :PASS &&
                   isnothing(seam_state[].discrepancy)
                    return _coverage_from_outputs(context.table, runtime_inputs,
                        seam_state[].seams, nothing, heldout_state[].rows;
                        qualification_fixtures=context.grant1_qualification.fixtures).check
                end
                return _check_result("NB-4", :UNAVAILABLE;
                    diagnosis="A1-4 comparison evidence is incomplete")
            end); before_result_record=() -> begin
                verify_integrity!()
                record_check_metric!("NB-4", nb4_started_ns)
            end)
        _release_a1_temporary_memory!()

        _phase!(recorder, "tallies", () -> begin
            tallies = isnothing(population_state[]) ? Any[] : population_state[].tallies
            records = Any[]
            tally_status = isnothing(population_state[]) ? "NOT_RUN" : "COMPLETE"
            closure_check = _first_nonpass_gating_check(checks, coverage)
            if !isnothing(population_state[])
                try
                    length(tallies) == length(runtime_inputs.mu_points) == 111 ||
                        throw(A1Error(:TALLY_COUNT_MISMATCH,
                                      "population tally count differs from 111"))
                    for tally in tallies
                        _validate_a1_tally(tally)
                    end
                    records = [_tally_record(tally, index, runtime_inputs.mu_points[index])
                               for (index, tally) in enumerate(tallies)]
                catch err
                    if err isa A1Error &&
                       err.category in (:TALLY_COUNT_MISMATCH, :INVALID_TALLY) &&
                       !isnothing(closure_check)
                        tally_diagnostic_failure[] = err
                        tally_status = "DIAGNOSTIC_TECHNICAL_FAILURE"
                    else
                        rethrow(err)
                    end
                end
            end
            verify_integrity!()
            write_record!(context.output_root, "records/per-mu-tallies.json", Dict(
                "schema" => "cyax-0252-a1-per-mu-tallies-v1", "work_id" => WORK_ID,
                "run_id" => context.grant["run_id"],
                "status" => tally_status, "tallies" => records,
                "technical_failure" => isnothing(tally_diagnostic_failure[]) ? nothing :
                    (error_category=String(tally_diagnostic_failure[].category),
                     detail=tally_diagnostic_failure[].detail)))
            nothing
        end)

        verdict = _phase!(recorder, "verdict_write", () -> begin
            tallies = isnothing(population_state[]) ? Any[] : population_state[].tallies
            result = joint_verdict(checks, coverage, tallies;
                closure_reason=closed_reason[],
                tally_diagnostic_failure=tally_diagnostic_failure[])
            verify_integrity!()
            write_record!(context.output_root, "records/grant2-verdict.json", Dict(
                "schema" => JOINT_VERDICT_SCHEMA, "work_id" => WORK_ID,
                "run_id" => context.grant["run_id"],
                "table_canonical_sha256" => table_identity.canonical_sha256,
                "table_object_sha256" => table_identity.object_sha256,
                "checks" => Dict(check.id => _check_record(check) for check in checks),
                "coverage" => _check_record(coverage),
                "joint" => _check_record(result),
                "harness_result" => String(result.status),
                "owner_disposition" => "PENDING"))
            result
        end)
        _phase!(recorder, "exit", () -> begin
            verify_integrity!()
            _write_exit_record!(context.output_root, :grant2,
                context.grant["run_id"], 0,
                verdict.status == :PASS ? "COMPLETED_PASS" : "COMPLETED_FAIL")
        end;
            exit_status=0)
        return 0
    catch err
        try
            _write_tallies_if_missing!(context, population_state[], runtime_inputs_ref[];
                                       before_record=verify_integrity!)
        catch
        end
        if isnothing(recorder.open_phase)
            try
                _phase!(recorder, "exit", () -> begin
                    verify_integrity!()
                    _write_exit_record!(context.output_root, :grant2,
                        context.grant["run_id"], 1,
                        err isa A1Error ? String(err.category) : "TECHNICAL_FAILURE")
                end;
                    exit_status=1)
            catch
            end
        end
        rethrow(err)
    end
end

function _main(grant::Symbol, args::AbstractVector{<:AbstractString};
               entrypoint_file, recorder=nothing,
               runtime_identity_check::Function=WP.runtime_identity,
               runtime_input_provider::Function=_load_runtime_inputs,
               verified_context_provider::Union{Nothing,Function}=nothing,
               post_claim_runner::Union{Nothing,Function}=nothing)
    if "--help" in args
        println("CYAX-0252 A1 ", grant == :grant1 ? "build/qualify" : "checks/verdict",
                " launcher; provide the exact grant, source, input, and scratch identities")
        return 0
    end
    isnothing(recorder) &&
        throw(A1Error(:PHASE_LOG_REQUIRED, "launcher bootstrap phase log is required"))
    output_root = normpath(joinpath(dirname(recorder.event_path), ".."))
    context = try
        with_phase!(recorder, "pre_entry_checks"; refused_on_error=true) do
            _verify_before_claim(
                () -> begin
                    options = validate_cli_args(args, grant)
                    verified = isnothing(verified_context_provider) ?
                        _verify_cli_files(options, grant, entrypoint_file;
                                          allow_bootstrap_output=true) :
                        verified_context_provider(options, grant)
                    merge(verified, (recorder=recorder,))
                end,
                verified -> begin
                    write_record!(verified.output_root,
                        string("records/", grant, "-pre-entry.json"),
                        _preentry_record(verified, grant))
                    _claim_attempt!(verified, grant)
                end;
                runtime_identity_check,
                prepare=verified -> begin
                    runtime_inputs = runtime_input_provider(verified,
                        verified.preflight.run_scratch_root, grant)
                    runtime_identity = _runtime_identity(
                        normpath(joinpath(@__DIR__, "..", "..")))
                    merge(verified, (; runtime_inputs, runtime_identity))
                end)
        end
    catch err
        reason = err isa A1Error ? String(err.category) : "PRE_ENTRY_REFUSED"
        try
            write_record!(output_root, "records/pre-entry-refusal.json", Dict(
                "schema" => "cyax-0252-a1-pre-entry-refusal-v1", "work_id" => WORK_ID,
                "grant" => grant == :grant1 ? 1 : 2, "run_id" => recorder.run_id,
                "reason" => reason))
        catch
        end
        try
            _phase!(recorder, "exit", () -> _write_exit_record!(output_root,
                grant, recorder.run_id, 2, reason); exit_status=2)
        catch
        end
        showerror(stderr, err)
        println(stderr)
        return 2
    end
    if !isnothing(post_claim_runner)
        return post_claim_runner(context, grant)
    end
    return grant == :grant1 ? _run_grant1!(context) : _run_grant2!(context)
end

grant1_main(args::AbstractVector{<:AbstractString}=ARGS; entrypoint_file=@__FILE__,
            recorder=nothing, runtime_identity_check::Function=WP.runtime_identity,
            runtime_input_provider::Function=_load_runtime_inputs) =
    _main(:grant1, args; entrypoint_file, recorder,
          runtime_identity_check, runtime_input_provider)
grant2_main(args::AbstractVector{<:AbstractString}=ARGS; entrypoint_file=@__FILE__,
            recorder=nothing, runtime_identity_check::Function=WP.runtime_identity,
            runtime_input_provider::Function=_load_runtime_inputs) =
    _main(:grant2, args; entrypoint_file, recorder,
          runtime_identity_check, runtime_input_provider)

end # module Cyax252A1Harness
