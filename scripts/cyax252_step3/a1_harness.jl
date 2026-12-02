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
using Serialization
using ..Cyax252Step3

const S3 = Cyax252Step3
const WP = S3.WP
const WORK_ID = "CYAX-0252-GATE-A1-001"
const HARNESS_SCHEMA = "cyax-0252-a1-harness-v1"
const TABLE_OBJECT_SCHEMA = "cyax-0252-a1-table-object-v1"
const BUILD_RECORD_SCHEMA = "cyax-0252-a1-build-record-v1"
const GRANT_RECORD_SCHEMA = "cyax-0252-a1-run-grant-v1"
const INPUT_MANIFEST_SCHEMA = "cyax-0252-a1-input-manifest-v1"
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
    "launcher_start", "pre_entry_checks", "runtime_load",
    "input_and_geometry_verification", "table_build_start", "table_build_end",
    "table_digest_freeze", "fixture_and_seam_qualification",
    "evidence_custody_handoff", "exit")
const GRANT2_PHASES = (
    "launcher_start", "pre_entry_checks", "runtime_load",
    "input_and_geometry_verification", "frozen_table_digest_verification",
    "A1-1", "A1-2", "A1-3", "A1-4", "A1-5", "A1-6", "A1-7", "A1-8",
    "NB-4_distinct_coverage_count", "tallies", "verdict_write", "exit")
const A1_CHECK_IDS = ("A1-1", "A1-2", "A1-3", "A1-4", "A1-5", "A1-6", "A1-7", "A1-8")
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
end

struct A1SeamComparison
    id::String
    status::Symbol
    w_superrad::Any
    w_low_r::Any
    kernel_margin::Any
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
end
function A1GridComparison(id::AbstractString, alpha, spin, status::Symbol,
                          w_production, w_kernel, omega_production,
                          omega_kernel; high_spin_provenance_ok::Bool=true)
    return A1GridComparison(String(id), exact_rational(alpha), exact_rational(spin),
        status, w_production, w_kernel, omega_production, omega_kernel,
        high_spin_provenance_ok)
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
end
function A1NodeResidual(id::AbstractString, alpha, spin, status::Symbol,
                        production_w, nlo_w, kernel_margin;
                        low_side_reconstruction=nothing)
    return A1NodeResidual(String(id), exact_rational(alpha), exact_rational(spin),
        status, production_w, nlo_w, kernel_margin, low_side_reconstruction)
end

struct A1HeldoutComparison
    id::String
    alpha::BigRational
    spin::BigRational
    status::Symbol
    interpolated_r::Any
    reference_r::Any
end
function A1HeldoutComparison(id::AbstractString, alpha, spin, status::Symbol,
                             interpolated_r, reference_r)
    return A1HeldoutComparison(String(id), exact_rational(alpha), exact_rational(spin),
                               status, interpolated_r, reference_r)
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
    status in (:PASS, :FAIL, :UNAVAILABLE, :UNGATED) ||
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
    denominator = max(abs(left), abs(right))
    (isfinite(denominator) && denominator > 0) || return nothing
    return abs(left - right) / denominator
end

function _within(value, limit)
    _finite_number(value) && value >= 0 && value <= limit
end

function _valid_sha(value)
    value isa AbstractString && occursin(r"^[0-9a-f]{64}$", value)
end

function _json_safe(value)
    value === nothing && return nothing
    value isa Bool && return value
    value isa Integer && return value
    value isa Symbol && return String(value)
    value isa AbstractString && return String(value)
    value isa Rational && return string(numerator(value), "/", denominator(value))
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
                     exit_status::Union{Nothing,Integer}=nothing)
    started = record_phase!(recorder, phase, :STARTED)
    try
        value = action()
        terminal_status = phase == "exit" ? something(exit_status, 0) : nothing
        record_phase!(recorder, phase, :COMPLETE; started_utc=started,
                      exit_status=terminal_status)
        return value
    catch err
        terminal_status = phase == "exit" ? 1 : nothing
        record_phase!(recorder, phase, :FAILED; started_utc=started,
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

function verify_geometry_role(role::Symbol, ledger_root::AbstractString,
                              scratch_root::AbstractString; decompress::Function=
        bytes -> _zstd_decompress(bytes, scratch_root))
    hasproperty(GEOMETRY_ASSETS, role) ||
        throw(A1Error(:INVALID_GEOMETRY_ROLE, "geometry role is not bound"))
    asset = getproperty(GEOMETRY_ASSETS, role)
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

function _failed_items(tolerance::Function, items)
    results = Any[]
    failures = 0
    unavailable = 0
    for item in items
        status = hasproperty(item, :status) ? getproperty(item, :status) : :present
        id = hasproperty(item, :id) ? String(getproperty(item, :id)) : string(length(results) + 1)
        result = tolerance(item)
        if status != :present || isnothing(result)
            unavailable += 1
            push!(results, (id=id, status="UNAVAILABLE", relative_error=result))
        else
            passed = result.passed
            failures += passed ? 0 : 1
            push!(results, (id=id, status=passed ? "PASS" : "FAIL",
                            relative_error=result.error, limit=result.limit))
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
                     expected_nlo_count::Union{Nothing,Integer}=77)
    allunique([String(item.id) for item in fit_comparisons]) &&
        allunique([String(item.id) for item in nlo_comparisons]) ||
        throw(A1Error(:DUPLICATE_COMPARISON_ID, "A1-2 comparison identities must be unique"))
    fit, fit_fail, fit_unavailable = _failed_items(fit_comparisons) do item
        error_value = relative_to_reference(item.production_w, item.reference_w)
        (isnothing(error_value) ? nothing :
         (passed=_within(error_value, fit_limit), error=error_value, limit=fit_limit))
    end
    nlo, nlo_fail, nlo_unavailable = _failed_items(nlo_comparisons) do item
        error_value = relative_to_reference(item.production_w, item.reference_w)
        (isnothing(error_value) ? nothing :
         (passed=_within(error_value, nlo_limit), error=error_value, limit=nlo_limit))
    end
    fit_count_ok = isnothing(expected_fit_count) || length(fit_comparisons) == expected_fit_count
    nlo_count_ok = isnothing(expected_nlo_count) || length(nlo_comparisons) == expected_nlo_count
    status = fit_fail == 0 && nlo_fail == 0 && fit_unavailable == 0 &&
             nlo_unavailable == 0 && fit_count_ok && nlo_count_ok ? :PASS : :FAIL
    return _check_result("A1-2", status;
        superrad_fit=(results=fit, count=length(fit), failed=fit_fail,
                      unavailable=fit_unavailable, expected_count=expected_fit_count),
        nlo=(results=nlo, count=length(nlo), failed=nlo_fail,
             unavailable=nlo_unavailable, expected_count=expected_nlo_count))
end

function a1_check_3(seam_comparisons::AbstractVector;
                    reference_limit=BigInt(1)//BigInt(100),
                    b_int=BigInt(1)//BigInt(1000),
                    expected_count::Union{Nothing,Integer}=39)
    results = Any[]
    discrepancies = Any[]
    failures = 0
    unavailable = 0
    allunique([String(item.id) for item in seam_comparisons]) ||
        throw(A1Error(:DUPLICATE_COMPARISON_ID, "A1-3 seam identities must be unique"))
    for item in seam_comparisons
        error_value = relative_to_reference(item.w_low_r, item.w_superrad)
        margin = item.kernel_margin
        if item.status != :present || isnothing(error_value) ||
           !_finite_number(margin) || margin < 0
            unavailable += 1
            push!(results, (id=String(item.id), status="UNAVAILABLE",
                relative_error=error_value, kernel_margin=margin))
            continue
        end
        limit = reference_limit + margin + b_int
        passed = _within(error_value, limit)
        failures += passed ? 0 : 1
        push!(discrepancies, error_value)
        push!(results, (id=String(item.id), status=passed ? "PASS" : "FAIL",
            relative_error=error_value, kernel_margin=margin, limit))
    end
    count_ok = isnothing(expected_count) || length(seam_comparisons) == expected_count
    status = !isempty(seam_comparisons) && failures == 0 && unavailable == 0 && count_ok ?
        :PASS : :FAIL
    discrepancy = status == :PASS ? maximum(discrepancies) : nothing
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
        high_spin_ok = item.spin <= BigInt(95)//BigInt(100) || item.high_spin_provenance_ok
        if item.status != :present || isnothing(w_error) || isnothing(omega_error)
            unavailable += 1
            push!(results, (id=item.id, status="UNAVAILABLE", w_error, omega_error))
            continue
        end
        passed = _within(w_error, w_limit) && _within(omega_error, omega_limit) && high_spin_ok
        failed += passed ? 0 : 1
        push!(results, (id=item.id, status=passed ? "PASS" : "FAIL",
            w_error, w_limit, omega_error, omega_limit, high_spin_provenance_ok=high_spin_ok))
    end
    count_ok = isnothing(expected_count) || length(grid_comparisons) == expected_count
    status = !isempty(grid_comparisons) && failed == 0 && unavailable == 0 && count_ok ?
        :PASS : :FAIL
    return _check_result("A1-4", status; results, failed, unavailable,
                         count=length(grid_comparisons), expected_count)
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
        first_e = _node_residual(first(row))
        first_test = if isnothing(first_e)
            row_pass = false
            (status="UNAVAILABLE", error=nothing, limit=first_limit)
        else
            passed = _within(abs(first_e), first_limit)
            row_pass &= passed
            (status=passed ? "PASS" : "FAIL", error=abs(first_e), limit=first_limit)
        end
        for index in 1:(length(row) - 1)
            left, right = row[index], row[index + 1]
            left_e, right_e = _node_residual(left), _node_residual(right)
            left_margin, right_margin = left.kernel_margin, right.kernel_margin
            if isnothing(left_e) || isnothing(right_e) ||
               !_finite_number(left_margin) || !_finite_number(right_margin) ||
               left_margin < 0 || right_margin < 0
                row_pass = false
                push!(entries, (test="adjacent_pair", left=left.id, right=right.id,
                    status="UNAVAILABLE", left_error=left_e, right_error=right_e,
                    left_margin=left_margin, right_margin=right_margin))
                continue
            end
            crossing = ((left_e < 0) != (right_e < 0)) &&
                       !iszero(left_e) && !iszero(right_e)
            if crossing
                push!(entries, (test="adjacent_pair", left=left.id, right=right.id,
                    status="EXEMPT_SIGN_CROSSING", left_error=left_e, right_error=right_e,
                    left_margin, right_margin))
                continue
            end
            passed = abs(left_e) <= abs(right_e) + left_margin + right_margin
            row_pass &= passed
            push!(entries, (test="adjacent_pair", left=left.id, right=right.id,
                status=passed ? "PASS" : "FAIL", left_error=abs(left_e),
                right_error=abs(right_e), left_margin, right_margin,
                limit=abs(right_e) + left_margin + right_margin))
        end
        overlap = [(id=item.id, low_side_reconstruction=item.low_side_reconstruction)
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
                    overlap_ids=String[], original_status::AbstractString="NOT_RUN")
    tally = S3.tally_rows(evidence_rows; multiplicities)
    interval_contains = tally.counts.C <= target <=
                        tally.counts.C + tally.counts.B + tally.counts.U
    passed = tally.total == expected_count && interval_contains
    return _check_result("A1-7", passed ? :PASS : :FAIL;
        tally=(counts=tally.counts, total=tally.total,
               lower=tally.lower_compatible_weight,
               upper=tally.upper_compatible_weight,
               unresolved=tally.unresolved_weight),
        target, interval_contains, overlap_ids, original_status,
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
            push!(results, (id=item.id, status="UNAVAILABLE", relative_error=error_value))
            continue
        end
        passed = _within(error_value, relative_limit)
        failed += passed ? 0 : 1
        push!(results, (id=item.id, status=passed ? "PASS" : "FAIL",
                        relative_error=error_value, limit=relative_limit))
    end
    count_ok = length(heldouts) == expected_count
    status = count_ok && failed == 0 && unavailable == 0 ? :PASS : :FAIL
    return _check_result("A1-8", status; results, count=length(heldouts),
                         expected_count, failed, unavailable, relative_limit)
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

function joint_verdict(checks::AbstractVector{<:A1CheckResult},
                       coverage::A1CheckResult,
                       per_mu_tallies::AbstractVector;
                       expected_mu_count::Integer=111,
                       unresolved_and_band_limit=BigInt(1)//BigInt(100))
    ids = getfield.(checks, :id)
    length(ids) == length(A1_CHECK_IDS) && Set(ids) == Set(A1_CHECK_IDS) &&
        all(count(==(id), ids) == 1 for id in A1_CHECK_IDS) ||
        throw(A1Error(:CHECK_SET_MISMATCH, "joint verdict requires each A1 check exactly once"))
    allowed = all(check -> check.id == "A1-5" ? check.status == :UNGATED :
                  check.status == :PASS, checks)
    coverage.id == "NB-4" ||
        throw(A1Error(:CHECK_SET_MISMATCH, "joint verdict requires NB-4 coverage"))
    coverage_pass = coverage.status == :PASS
    tallies = Any[]
    cap_pass = length(per_mu_tallies) == expected_mu_count
    for (index, tally) in enumerate(per_mu_tallies)
        hasproperty(tally, :counts) && hasproperty(tally, :total) ||
            throw(A1Error(:INVALID_TALLY, "per-mu tally is missing required fields"))
        tally.total > 0 || throw(A1Error(:INVALID_TALLY, "per-mu tally total must be positive"))
        unresolved_and_band = (tally.counts.B + tally.counts.U) // tally.total
        passed = tally.total == 1838 && unresolved_and_band <= unresolved_and_band_limit
        cap_pass &= passed
        push!(tallies, (ordinal=index, total=tally.total,
                        band_plus_unresolved=unresolved_and_band,
                        limit=unresolved_and_band_limit, status=passed ? "PASS" : "FAIL"))
    end
    passed = allowed && coverage_pass && cap_pass
    return _check_result("A1-JOINT", passed ? :PASS : :FAIL;
        checks=Dict(check.id => String(check.status) for check in checks),
        coverage=String(coverage.status), per_mu_tallies=tallies,
        expected_mu_count, observed_mu_count=length(per_mu_tallies),
        owner_disposition="PENDING", harness_result=passed ? "PASS" : "FAIL")
end

function table_object_bytes(table)
    table isa S3.RTable || throw(A1Error(:INVALID_TABLE, "table object has the wrong type"))
    S3.verify_table(table)
    io = IOBuffer()
    serialize(io, table)
    return take!(io)
end

function load_verified_table(serialized_bytes::AbstractVector{UInt8},
                             expected_object_sha256::AbstractString,
                             expected_canonical_sha256::AbstractString)
    _sha256_bytes(serialized_bytes) == expected_object_sha256 ||
        throw(A1Error(:TABLE_OBJECT_IDENTITY_MISMATCH, "serialized table digest differs"))
    table = try
        deserialize(IOBuffer(serialized_bytes))
    catch
        throw(A1Error(:TABLE_OBJECT_INVALID, "serialized table could not be read"))
    end
    table isa S3.RTable || throw(A1Error(:TABLE_OBJECT_INVALID, "serialized object is not an R table"))
    observed = S3.verify_table(table)
    observed == expected_canonical_sha256 ||
        throw(A1Error(:TABLE_DIGEST_MISMATCH, "canonical table digest differs"))
    return table
end

function validate_cli_args(args::AbstractVector{<:AbstractString}, grant::Symbol)
    grant in (:grant1, :grant2) || throw(ArgumentError("grant must be grant1 or grant2"))
    common = Set(("--work-id", "--run-id", "--grant-record", "--grant-sha256",
                  "--candidate-file", "--candidate-sha256", "--review-record",
                  "--review-sha256", "--input-manifest", "--input-manifest-sha256",
                  "--ledger-root", "--scratch-root", "--output-dir",
                  "--harness-sha256", "--entrypoint-sha256"))
    required = grant == :grant1 ? union(common, Set(("--builder-sha256", "--kernel-config-sha256"))) :
        union(common, Set(("--table-object", "--table-object-sha256",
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
    if grant == :grant1
        for key in ("--builder-sha256", "--kernel-config-sha256")
            _valid_sha(options[key]) || throw(A1Error(:INVALID_IDENTITY, string(key, " must be SHA-256")))
        end
    else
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
                                grant::Symbol, ledger_root::AbstractString)
    record = _record_object(bytes, "Owner run grant")
    required_keys = String["schema", "work_id", "grant", "run_id", "scope",
        "attempt_limit", "expires_utc", "commit", "tree", "file_sha256s",
        "owner_record", "candidate_sha256", "review_sha256", "input_manifest_sha256"]
    append!(required_keys, grant == :grant1 ?
        ["builder_sha256", "kernel_config_sha256"] :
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
    Dates.now(Dates.UTC) <= expiry || throw(A1Error(:GRANT_EXPIRED, "Owner grant has expired"))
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
    if grant == :grant1
        for (record_key, option_key) in (("builder_sha256", "--builder-sha256"),
                                         ("kernel_config_sha256", "--kernel-config-sha256"))
            _record_sha(get(record, record_key, nothing), record_key) == options[option_key] ||
                throw(A1Error(:CODE_IDENTITY_MISMATCH, string(record_key, " differs")))
        end
    else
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
        Set(("selection_identity_zstd", "superrad_fits", "superrad_grid")) :
        Set(("selection_identity_zstd", "superrad_fits", "superrad_grid", "public_sample",
             "mu_keys_zstd", "w_run_record_zstd", "w_results_zstd"))
    Set(keys(files)) == required_roles ||
        throw(A1Error(:INVALID_INPUT_MANIFEST, "runtime input role set differs from the grant"))
    static_digests = Dict(
        "superrad_fits" => S3.SUPERRAD_FITS_SHA256,
        "superrad_grid" => S3.SUPERRAD_GRID_SHA256,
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
        read_verified_bytes(path, digest, role)
        resolved[role] = (relative_path=relative, path, sha256=digest,
                          content_sha256=content_digest)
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
    qualification["schema"] == "cyax-0252-a1-grant1-qualification-v1" &&
        qualification["work_id"] == WORK_ID &&
        qualification["run_id"] == custody["run_id"] ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 qualification identity differs"))
    Set(keys(qualification)) == Set(("schema", "work_id", "run_id", "checks",
        "seam_discrepancy_upper", "seam_discrepancy_eligible")) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 qualification fields differ"))
    checks = _required_object(qualification["checks"], "grant-1 qualification checks")
    Set(keys(checks)) == Set(("A1-3", "A1-4", "A1-8")) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 qualification check set differs"))
    seam_check = _required_object(checks["A1-3"], "grant-1 A1-3 qualification")
    seam_check["schema"] == "cyax-0252-a1-check-v1" &&
        seam_check["id"] == "A1-3" ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "grant-1 A1-3 check identity differs"))
    seam_upper = get(qualification, "seam_discrepancy_upper", nothing)
    eligibility_value = get(qualification, "seam_discrepancy_eligible", nothing)
    eligibility_value isa Bool ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "seam-bound eligibility must be a Boolean"))
    eligible = eligibility_value
    if eligible
        seam_check["status"] == "PASS" ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "eligible seam bound lacks a passing A1-3 check"))
        seam_upper isa AbstractString ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "qualified seam discrepancy is missing"))
        value = tryparse(Float64, String(seam_upper))
        (!isnothing(value) && isfinite(value) && value >= 0) ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "qualified seam discrepancy is invalid"))
        repr(value) == seam_upper ||
            throw(A1Error(:INVALID_CUSTODY_RECORD, "qualified seam discrepancy token is not canonical"))
        return (record=qualification, sha256=custody["qualification_record_sha256"],
                seam_discrepancy=value, eligible=true)
    end
    seam_check["status"] != "PASS" && isnothing(seam_upper) ||
        throw(A1Error(:INVALID_CUSTODY_RECORD, "unqualified seam record has an inconsistent bound"))
    return (record=qualification, sha256=custody["qualification_record_sha256"],
            seam_discrepancy=nothing, eligible=false)
end

function _verify_cli_files(options::AbstractDict, grant::Symbol, entrypoint_file)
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
    ispath(output_root) &&
        throw(A1Error(:OUTPUT_EXISTS, "output directory already exists"))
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
        expected_recipe = Dict("schema" => "cyax-0252-a1-r-table-recipe-v1",
            "node_count" => 77, "precision_depth_jobs" => [[269, 8000], [269, 16000],
                [402, 8000], [402, 16000]], "selected_r_job" => [402, 16000],
            "comparison_bits" => 402)
        build_record["recipe"] == expected_recipe &&
            identities["recipe"] == _sha256_bytes(S3._canonical_json_bytes(expected_recipe)) ||
            throw(A1Error(:RECIPE_IDENTITY_MISMATCH,
                          "Grant 1 build recipe differs from the frozen recipe"))
    end
    base = (grant=grant_record, source=source_identity, manifest=manifest,
            ledger_root, scratch_root, output_root,
            options=Dict{String,String}(String(k) => String(v) for (k, v) in options),
            table, build_record, custody)
    qualification = grant == :grant2 ? _load_grant1_qualification(base) : nothing
    return merge(base, (grant1_qualification=qualification,))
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
    relative = string(context.grant["run_id"], "-", suffix)
    path = _safe_join(context.scratch_root, relative)
    ispath(path) && throw(A1Error(:SCRATCH_EXISTS, "run scratch directory already exists"))
    mkpath(path)
    return path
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
            content_sha256=file_identity.content_sha256, bytes=plain)
end

function _load_selection_inputs(context, scratch_root::AbstractString)
    file = context.manifest.files["selection_identity_zstd"]
    compressed = read(file.path)
    _sha256_bytes(compressed) == file.sha256 ||
        throw(A1Error(:IDENTITY_MISMATCH, "selection identity compressed digest differs"))
    plain = _zstd_decompress(compressed, scratch_root)
    _sha256_bytes(plain) == S3.FROZEN_IDENTITY_SHA256 ||
        throw(A1Error(:IDENTITY_MISMATCH, "selection identity content digest differs"))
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
        decompress_zstd=bytes -> _zstd_decompress(bytes, scratch_root))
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
    fits = S3.load_superrad_fits(fits_file.path;
                                  expected_sha256=S3.SUPERRAD_FITS_SHA256)
    grid = S3.load_superrad_grid(grid_file.path;
                                  expected_sha256=S3.SUPERRAD_GRID_SHA256)
    verified = Dict{String,Any}()
    for role in (:wr, :wi)
        asset = verify_geometry_role(role, context.ledger_root, scratch_root)
        parsed = S3.load_superrad_triangulation(
            _safe_join(scratch_root, asset.scratch_reference);
            expected_role=role, expected_schema_version=1,
            expected_content_sha256=asset.plain_sha256)
        verified[String(role)] = (asset, parsed)
    end
    set = S3.SuperRadTriangulationSet(verified["wr"][2], verified["wi"][2];
                                       boundary_binding=:shared_hull)
    bound = S3.bind_superrad_triangulation_set(set, grid)
    S3.verify_superrad_triangulation_set(bound)
    return (fits, grid, triangulations=bound,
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

    mu_file = context.manifest.files["mu_keys_zstd"]
    mu_asset = _materialize_verified_zstd(mu_file, scratch_root, "inputs/mu-keys-v1.json",
                                           "frozen mu keys")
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

    run_file = context.manifest.files["w_run_record_zstd"]
    results_file = context.manifest.files["w_results_zstd"]
    run_asset = _materialize_verified_zstd(run_file, scratch_root,
        "inputs/w-run-record.json", "frozen W run record")
    results_asset = _materialize_verified_zstd(results_file, scratch_root,
        "inputs/w-results.jsonl", "frozen W results")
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

function _point_rate_input(alpha, spin::Rational, mass::Rational;
                           mu_key=nothing, mu_point=nothing, row_id::Integer=1)
    field = Nemo.ArbField(402)
    exact_mass = BigRational(BigInt(numerator(mass)), BigInt(denominator(mass)))
    r_g = WP.c13_g_ev_inverse_per_msun() * exact_mass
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
    alpha25 = mu_key.mu25_eV25 * r_g^25
    alpha_ball = r_g_ball * mu
    return S3.rate_input_from_mu_key(alpha_ball, spin, mu, mu_key, row_id,
        omega_h, threshold; mass_msun=exact_mass, alpha25_eV25=alpha25)
end

function _direct_kernel(node::S3.TensorNode, mass::Rational)
    job = only(filter(candidate -> candidate.bits == 402 && candidate.depth == 16000,
                      S3.KERNEL_JOBS))
    result = S3.solve_kernel_job(S3.KernelInput(mass, node.alpha, node.spin), job)
    return result
end

function _fit_rate(alpha, spin, r_g, fits)
    dimensionless = S3.fit_imaginary(Float64(alpha), Float64(spin), fits)
    isfinite(dimensionless) || return nothing
    return dimensionless / Float64(r_g)
end

function _production_result(input, table, runtime_inputs, seam_discrepancy, w_lookup)
    r_g = input.alpha / input.mu_eV
    fits = runtime_inputs.fits
    grid = runtime_inputs.grid
    triangulations = runtime_inputs.triangulations
    superrad_grid = value -> S3.superrad_grid_point(value.alpha, value.spin,
        r_g, grid, triangulations)
    low_real = value -> begin
        real_dimensionless = S3.fit_real(Float64(value.alpha), Float64(value.spin), fits)
        real_dimensionless / Float64(r_g)
    end
    return S3.production_rate(input, table; superrad_grid, low_real_frequency=low_real,
        w_lookup, seam_discrepancy)
end

function _seam_comparisons(table, runtime_inputs)
    membership = frozen_a1_memberships(table.node_list.nodes, runtime_inputs.heldouts;
        presence_by_coordinate=Dict((node.alpha, node.spin) => :present
            for node in table.node_list.nodes))
    coordinates = vcat(membership.a1_3_seams, membership.pr1_seams)
    results = A1SeamComparison[]
    mass = S3.PREREGISTERED_NODE_MASS_MSUN
    r_g = WP.c13_g_ev_inverse_per_msun() * mass
    field = Nemo.ArbField(402)
    for coordinate in coordinates
        interpolation = try
            S3.interpolate_r(table, coordinate.alpha, coordinate.spin)
        catch err
            err isa S3.Step3Error || rethrow()
            push!(results, A1SeamComparison(coordinate.id, :reference_limited,
                nothing, nothing, nothing))
            continue
        end
        mu = coordinate.alpha / r_g
        carrier = field(Nemo.QQ(coordinate.spin * mu * coordinate.alpha^8 / 48))
        low = carrier * interpolation.r
        reference = _fit_rate(coordinate.alpha, coordinate.spin, r_g,
                              runtime_inputs.fits)
        push!(results, A1SeamComparison(coordinate.id,
            isnothing(reference) ? :reference_limited : :present,
            reference, low, interpolation.margin))
    end
    return results
end

function _seam_discrepancy(seams)
    discrepancies = [relative_to_reference(row.w_low_r, row.w_superrad) for row in seams]
    any(isnothing, discrepancies) && return nothing
    isempty(discrepancies) && return nothing
    return maximum(discrepancies)
end

function _grid_comparisons(table, runtime_inputs, seams;
                           w_lookup=(mu25, row) -> nothing, seam_discrepancy=nothing)
    membership = frozen_a1_memberships(table.node_list.nodes, runtime_inputs.heldouts;
        presence_by_coordinate=Dict((node.alpha, node.spin) => :present
            for node in table.node_list.nodes))
    seam_check = a1_check_3(seams)
    discrepancy = isnothing(seam_discrepancy) && seam_check.status == :PASS ?
        _seam_discrepancy(seams) : seam_discrepancy
    coordinates = membership.a1_4_grid
    results = A1GridComparison[]
    mass = S3.PREREGISTERED_NODE_MASS_MSUN
    for coordinate in coordinates
        node = S3.TensorNode(coordinate.id, coordinate.alpha, coordinate.spin)
        kernel = _direct_kernel(node, mass)
        input = _point_rate_input(coordinate.alpha, coordinate.spin, mass)
        rate = _production_result(input, table, runtime_inputs, discrepancy, w_lookup)
        present = kernel.status == :ROOT_QUALIFIED && rate.status == :finite
        provenance_ok = coordinate.spin <= BigInt(95)//BigInt(100) ||
            (kernel.status == :ROOT_QUALIFIED && rate.status == :finite &&
             rate.source == :superrad_grid && !isnothing(rate.omega_r_eV) &&
             !isnothing(rate.w_eV))
        push!(results, A1GridComparison(coordinate.id, coordinate.alpha,
            coordinate.spin, present ? :present : :reference_limited,
            rate.w_eV, kernel.w_eV, rate.omega_r_eV, kernel.omega_r_eV;
            high_spin_provenance_ok=provenance_ok))
    end
    return (results, discrepancy)
end

function _heldout_comparisons(table, runtime_inputs)
    results = A1HeldoutComparison[]
    mass = S3.PREREGISTERED_NODE_MASS_MSUN
    for heldout in runtime_inputs.heldouts
        interpolation = try
            S3.interpolate_r(table, heldout.alpha, heldout.spin)
        catch err
            err isa S3.Step3Error || rethrow()
            push!(results, A1HeldoutComparison(heldout.id, heldout.alpha,
                heldout.spin, :reference_limited, nothing, nothing))
            continue
        end
        result = _direct_kernel(S3.TensorNode(heldout.id, heldout.alpha,
                                               heldout.spin), mass)
        if result.status != :ROOT_QUALIFIED || isnothing(result.w_eV)
            push!(results, A1HeldoutComparison(heldout.id, heldout.alpha,
                heldout.spin, :reference_limited, interpolation.r, nothing))
            continue
        end
        r_g = WP.c13_g_ev_inverse_per_msun() * mass
        mu = heldout.alpha / r_g
        carrier = Nemo.ArbField(402)(Nemo.QQ(heldout.spin)) *
            Nemo.ArbField(402)(Nemo.QQ(mu)) *
            Nemo.ArbField(402)(Nemo.QQ(heldout.alpha))^8 / 48
        kernel_r = result.w_eV / carrier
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

function _table_low_rate(table, alpha, spin, mass::Rational)
    interpolation = try
        S3.interpolate_r(table, alpha, spin)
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

function _a1_fit_and_nodes(context, runtime_inputs, seam_discrepancy)
    table = context.table
    options = context.options
    w_lookup = S3.production_w_lookup(runtime_inputs.w_index)
    fit_comparisons = A1RateComparison[]
    nlo_comparisons = A1RateComparison[]
    residuals = A1NodeResidual[]
    mass = S3.PREREGISTERED_NODE_MASS_MSUN

    for row in table.rows
        node = row.node
        input = _point_rate_input(node.alpha, node.spin, mass)
        result = _production_result(input, table, runtime_inputs,
                                    seam_discrepancy, w_lookup)
        fit = _fit_rate(node.alpha, node.spin,
                        WP.c13_g_ev_inverse_per_msun() * mass, runtime_inputs.fits)
        fit_status = result.status == :finite && !isnothing(fit) ? :present : :reference_limited
        push!(fit_comparisons, A1RateComparison(string("node-", node.id), fit_status,
            result.w_eV, fit, "node"))
        nlo = _nlo_node_value(node, mass)
        nlo_status = result.status == :finite && !isnothing(nlo) ? :present : :reference_limited
        push!(nlo_comparisons, A1RateComparison(string("nlo-", node.id), nlo_status,
            result.w_eV, nlo, "node"))
        low = nothing
        node.alpha >= first(A1_SEAM_ALPHAS) && node.alpha <= last(A1_SEAM_ALPHAS) &&
            (low = _table_low_rate(table, node.alpha, node.spin, mass))
        node_status = row.status == :QUALIFIED && result.status == :finite &&
                      !isnothing(nlo) ? :QUALIFIED : :REFERENCE_LIMITED
        push!(residuals, A1NodeResidual(node.id, node.alpha, node.spin, node_status,
            result.w_eV, nlo, row.margin; low_side_reconstruction=low))
    end

    replay_mu = BigInt(27)//BigInt(10)^14
    replay_point = only(filter(point -> point.mu_ev == replay_mu, runtime_inputs.mu_points))
    replay_key = S3.mu_key_for(runtime_inputs.mu_keys, replay_mu^25)
    for row in _unique_census_rows(runtime_inputs.rows)
        input = _point_rate_input(replay_mu, row.spin, row.mass_msun;
            mu_key=replay_key, mu_point=replay_point, row_id=row.row_id)
        result = _production_result(input, table, runtime_inputs,
                                    seam_discrepancy, w_lookup)
        r_g = WP.c13_g_ev_inverse_per_msun() * row.mass_msun
        fit = _fit_rate(input.alpha, row.spin, r_g, runtime_inputs.fits)
        status = result.status == :finite && !isnothing(fit) ? :present : :reference_limited
        push!(fit_comparisons, A1RateComparison(string("census-row-", row.row_id),
            status, result.w_eV, fit, "census"))
    end
    fit_check = a1_check_2(fit_comparisons, nlo_comparisons)
    return (check=fit_check, fit_comparisons, nlo_comparisons, residuals,
            replay_mu, replay_key, replay_point)
end

function _arb_positive(value)
    value isa Nemo.ArbFieldElem && return Nemo.is_positive(value)
    return value isa Real && isfinite(value) && value > 0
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

function _proved_leq(left, right)
    (left isa Nemo.ArbFieldElem || right isa Nemo.ArbFieldElem) && begin
        field = left isa Nemo.ArbFieldElem ? parent(left) : parent(right)
        left_ball = S3._arb(field, left)
        right_ball = S3._arb(field, right)
        difference = left_ball - right_ball
        return Nemo.is_negative(difference) || Nemo.is_zero(difference)
    end
    (left isa Real && right isa Real && isfinite(left) && isfinite(right)) || return false
    return left <= right
end

function _grant1_bound_check(check::A1CheckResult, seams, recorded_upper)
    discrepancy = _seam_discrepancy(seams)
    details = copy(check.details)
    details["grant1_discrepancy_upper"] = isnothing(recorded_upper) ? nothing : repr(recorded_upper)
    details["observed_discrepancy_upper"] = isnothing(discrepancy) ? nothing :
        _upper_float_token(discrepancy)
    passed = check.status == :PASS && !isnothing(recorded_upper) &&
        !isnothing(discrepancy) && _proved_leq(discrepancy, recorded_upper)
    details["grant1_bound_verified"] = passed
    return A1CheckResult(check.id, passed ? :PASS : :FAIL, details)
end

function _rate_row_evidence(row, input, rate)
    mass_ok = row.mass_msun > 0
    spin_ok = 0 < row.spin < 1
    coordinates_ok = mass_ok && spin_ok
    alpha = input.alpha
    one_fifth = alpha isa Nemo.ArbFieldElem ? parent(alpha)(Nemo.QQ(BigInt(1)//BigInt(5))) : BigInt(1)//BigInt(5)
    input_domain_ok = _arb_positive(alpha) && _arb_positive(one_fifth - alpha) && spin_ok
    alpha64 = try
        Float64(alpha)
    catch
        NaN
    end
    spin64 = Float64(row.spin)
    map = try
        S3.superrad_y(alpha64, spin64)
    catch err
        err isa S3.Step3Error || rethrow()
        nothing
    end
    map_ok = !isnothing(map)
    y = map_ok ? map.y : NaN
    grid_domain = isfinite(alpha64) && alpha64 >= 0.05 && 0.6 <= spin64 <= 0.995
    expected_nan = rate.status == :NON_SUPERRADIANT && rate.detail == :expected_y_gt_one_nan
    endpoint = if rate.status == :finite &&
                  !isnothing(rate.gamma_low_eV) && !isnothing(rate.gamma_high_eV)
        (_arb_gt(rate.gamma_low_eV, input.threshold_gamma_eV),
         _arb_gt(rate.gamma_high_eV, input.threshold_gamma_eV))
    else
        (nothing, nothing)
    end
    endpoint_values = (endpoint[1] isa Bool ? endpoint[1] : nothing,
                       endpoint[2] isa Bool ? endpoint[2] : nothing)
    return S3.RowEvidence(true, coordinates_ok, input_domain_ok,
        map_ok, grid_domain, y, expected_nan, rate.status == :finite,
        rate.saturation_strip === true, endpoint_values, expected_nan,
        rate.detail)
end

function _unavailable_evidence(row, detail::Symbol)
    coordinates_ok = row.mass_msun > 0 && 0 < row.spin < 1
    return S3.RowEvidence(true, coordinates_ok, false, false, false, NaN,
        false, false, false, (nothing, nothing), false, detail)
end

function _population_evidence(runtime_inputs, table, seam_discrepancy)
    evidence_by_mu = Vector{Vector{S3.RowEvidence}}(undef, length(runtime_inputs.mu_points))
    tallies = Any[]
    replay_evidence = nothing
    replay_key = runtime_inputs.replay_key
    replay_index = findfirst(point -> point.mu25_ev25 == replay_key.mu25_eV25,
                             runtime_inputs.mu_points)
    isnothing(replay_index) && throw(A1Error(:REPLAY_KEY_MISSING,
                                               "frozen 0.27 peV replay is absent"))
    w_lookup = S3.production_w_lookup(runtime_inputs.w_index)
    for (mu_index, point) in enumerate(runtime_inputs.mu_points)
        key = S3.mu_key_for(runtime_inputs.mu_keys, point.mu25_ev25)
        row_evidence = Vector{S3.RowEvidence}(undef, length(runtime_inputs.rows))
        for (row_index, row) in enumerate(runtime_inputs.rows)
            input = try
                _point_rate_input(point.mu25_ev25, row.spin, row.mass_msun;
                    mu_key=key, mu_point=point, row_id=row.row_id)
            catch err
                err isa ArgumentError || err isa S3.Step3Error || rethrow()
                row_evidence[row_index] = _unavailable_evidence(row, :input_unavailable)
                continue
            end
            alpha = input.alpha
            one_fifth = parent(alpha)(Nemo.QQ(BigInt(1)//BigInt(5)))
            if !_arb_positive(alpha) || !_arb_positive(one_fifth - alpha) ||
               !(0 < row.spin < 1)
                row_evidence[row_index] = _unavailable_evidence(row, :outside_registered_domain)
                continue
            end
            rate = try
                _production_result(input, table, runtime_inputs, seam_discrepancy, w_lookup)
            catch err
                err isa S3.Step3Error || err isa A1Error || rethrow()
                row_evidence[row_index] = _unavailable_evidence(row, :rate_unavailable)
                continue
            end
            row_evidence[row_index] = _rate_row_evidence(row, input, rate)
        end
        evidence_by_mu[mu_index] = row_evidence
        push!(tallies, S3.tally_rows(row_evidence))
    end
    replay_evidence = evidence_by_mu[replay_index]
    replay_check = a1_check_7(replay_evidence; multiplicities=ones(Int, length(replay_evidence)),
        expected_count=1838, target=47,
        original_status="frozen 0.27 peV replay")
    return (check=replay_check, evidence_by_mu, tallies)
end

function _coverage_from_outputs(table, runtime_inputs, seams, grid_rows, heldouts)
    seed_presence = Dict((node.alpha, node.spin) => :present for node in table.node_list.nodes)
    seed_memberships = frozen_a1_memberships(table.node_list.nodes, runtime_inputs.heldouts;
        presence_by_coordinate=seed_presence)
    seam_coordinates = Dict(coordinate.id => (alpha=coordinate.alpha, spin=coordinate.spin)
        for coordinate in (seed_memberships.a1_3_seams..., seed_memberships.pr1_seams...))
    presence = Dict{Tuple{BigRational,BigRational},Symbol}()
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
    for row in grid_rows
        record!((alpha=row.alpha, spin=row.spin), row.status)
    end
    for row in heldouts
        record!((alpha=row.alpha, spin=row.spin), row.status)
    end
    frozen = frozen_a1_memberships(table.node_list.nodes, runtime_inputs.heldouts;
                                   presence_by_coordinate=presence)
    expected = Dict("node" => 77, "A1-3-seam" => 21, "PR-1-seam" => 18,
        "A1-4-grid" => 43, "A1-4-higher-alpha" => 21, "blind" => 1,
        "A1-8-heldout" => 60)
    return (memberships=frozen, check=nb4_coverage(frozen.coverage;
        expected_distinct=177, expected_membership_counts=expected))
end

function _check_record(check::A1CheckResult; started_utc=nothing, finished_utc=nothing)
    record = Dict{String,Any}("schema" => "cyax-0252-a1-check-v1",
                              "work_id" => WORK_ID, "id" => check.id,
                              "status" => String(check.status), "details" => check.details)
    isnothing(started_utc) || (record["started_utc"] = String(started_utc))
    isnothing(finished_utc) || (record["finished_utc"] = String(finished_utc))
    return record
end

function _check_with_phase!(recorder, output_root, id::AbstractString, action::Function)
    result = with_phase!(recorder, id, action)
    pair = [event for event in recorder.events if event["phase"] == id]
    starts = [event["timestamp_utc"] for event in pair if event["outcome"] == "STARTED"]
    finishes = [event["timestamp_utc"] for event in pair if event["outcome"] != "STARTED"]
    write_record!(output_root, string("checks/", id, ".json"),
        _check_record(result; started_utc=only(starts), finished_utc=only(finishes)))
    return result
end

function _a1_identity_values(table, runtime_inputs, options::AbstractDict)
    data_bytes = S3._canonical_json_bytes(Dict(
        "fits_sha256" => runtime_inputs.fit_identity.source_sha256,
        "grid_sha256" => runtime_inputs.grid_identity.source_sha256,
        "wr_sha256" => runtime_inputs.geometry["wr"]["plain_sha256"],
        "wi_sha256" => runtime_inputs.geometry["wi"]["plain_sha256"]))
    recipe = Dict("schema" => "cyax-0252-a1-r-table-recipe-v1",
        "node_count" => 77, "precision_depth_jobs" => [[269, 8000], [269, 16000],
                                                         [402, 8000], [402, 16000]],
        "selected_r_job" => [402, 16000], "comparison_bits" => 402)
    return Dict{String,String}(
        "superrad_code" => S3.SUPERRAD_SOURCE_SHA256,
        "superrad_data" => _sha256_bytes(data_bytes),
        "y_map" => S3.SUPERRAD_SOURCE_SHA256,
        "kernel_config" => get(options, "--kernel-config-sha256",
                                table.kernel_config_identity),
        "builder" => get(options, "--builder-sha256", table.builder_identity),
        "recipe" => _sha256_bytes(S3._canonical_json_bytes(recipe)),
        "node_list" => table.node_list.content_sha256)
end

function _phase!(recorder::PhaseRecorder, phase::AbstractString, action::Function)
    return with_phase!(action, recorder, phase)
end

function _upper_float_token(value)
    if value isa Nemo.ArbFieldElem
        midpoint = Float64(Nemo.midpoint(value))
        radius = Float64(Nemo.radius(value))
        isfinite(midpoint) && isfinite(radius) && radius >= 0 ||
            throw(A1Error(:INVALID_SEAM_BOUND, "seam bound is not finite"))
        scale = max(abs(midpoint), abs(radius), 1.0)
        upper = nextfloat(midpoint + radius + 4eps(scale))
    elseif value isa Real
        isfinite(value) && value >= 0 ||
            throw(A1Error(:INVALID_SEAM_BOUND, "seam bound is not finite and nonnegative"))
        upper = nextfloat(Float64(value))
    else
        throw(A1Error(:INVALID_SEAM_BOUND, "seam bound has an unsupported type"))
    end
    return repr(upper)
end

function _preentry_record(context, grant::Symbol)
    return Dict{String,Any}(
        "schema" => "cyax-0252-a1-pre-entry-v1", "work_id" => WORK_ID,
        "grant" => grant == :grant1 ? 1 : 2, "run_id" => context.grant["run_id"],
        "scope" => context.grant["scope"], "commit" => context.source.commit,
        "tree" => context.source.tree,
        "source_file_sha256s" => context.source.file_sha256s,
        "candidate_sha256" => context.grant["candidate_sha256"],
        "review_sha256" => context.grant["review_sha256"],
        "input_manifest_sha256" => context.options["--input-manifest-sha256"],
        "attempt_claim_reference" => context.attempt_claim.relative_path,
        "attempt_claim_sha256" => context.attempt_claim.sha256)
end

function _claim_attempt!(context, grant::Symbol)
    attempt = grant == :grant1 ? 1 : 2
    relative = string("team-evidence/step3/a1/attempts/grant-", attempt, "-",
                      context.options["--grant-sha256"], ".json")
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
    return [Dict("node_id" => row.node.id,
        "alpha" => row.node.alpha, "spin" => row.node.spin,
        "status" => String(row.status), "failure" => row.failure,
        "jobs" => [Dict("precision" => job.diagnostics.precision,
                        "bits" => job.diagnostics.bits,
                        "depth" => job.diagnostics.depth,
                        "status" => String(job.status)) for job in row.jobs],
        "pairs" => [Dict("left_job" => pair.left_job, "right_job" => pair.right_job,
                         "kind" => String(pair.kind), "status" => String(pair.status),
                         "detail" => String(pair.detail)) for pair in row.pairs])
        for row in table.rows]
end

function _grant1_build_and_qualify!(context, recorder::PhaseRecorder, runtime_inputs)
    options = context.options
    table_ref = Ref{Any}(nothing)
    identity_ref = Ref{Any}(nothing)
    _phase!(recorder, "table_build_start", () -> begin
        write_record!(context.output_root, "records/grant1-build-start.json", Dict(
            "schema" => "cyax-0252-a1-build-start-v1", "work_id" => WORK_ID,
            "run_id" => context.grant["run_id"], "node_count" => 77,
            "builder_sha256" => options["--builder-sha256"],
            "kernel_config_sha256" => options["--kernel-config-sha256"]))
        nothing
    end)
    _phase!(recorder, "table_build_end", () -> begin
        table = S3.build_production_r_table(runtime_inputs.node_list, S3.FROZEN_GRID;
            builder_identity=options["--builder-sha256"],
            kernel_config_identity=options["--kernel-config-sha256"],
            comparison_bits=402)
        table_ref[] = table
        _write_exclusive(_safe_join(context.output_root, "records/grant1-jobs.json"),
            vcat(S3._canonical_json_bytes(Dict("schema" => "cyax-0252-a1-jobs-v1",
                "work_id" => WORK_ID, "run_id" => context.grant["run_id"],
                "nodes" => _table_job_record(table))), UInt8('\n')))
        nothing
    end)
    table = table_ref[]
    isnothing(table) && throw(A1Error(:TABLE_BUILD_FAILED, "table build produced no table"))

    _phase!(recorder, "table_digest_freeze", () -> begin
        canonical = S3.canonical_table_bytes(table)
        canonical_sha = S3.verify_table(table)
        serialized = table_object_bytes(table)
        object_sha = _sha256_bytes(serialized)
        canonical_sha == _sha256_bytes(canonical) ||
            throw(A1Error(:TABLE_DIGEST_MISMATCH, "canonical table digest changed"))
        _write_exclusive(_safe_join(context.output_root, "objects/grant1-r-table.canonical"),
                         canonical)
        _write_exclusive(_safe_join(context.output_root, "objects/grant1-r-table.jls"),
                         serialized)
        identities = _a1_identity_values(table, runtime_inputs, options)
        identity_ref[] = identities
        build_record = Dict("schema" => BUILD_RECORD_SCHEMA, "work_id" => WORK_ID,
            "run_id" => context.grant["run_id"], "recipe" => Dict(
                "node_count" => 77, "precision_depth_jobs" => [[269, 8000], [269, 16000],
                    [402, 8000], [402, 16000]], "selected_r_job" => [402, 16000],
                "comparison_bits" => 402),
            "identities" => identities, "node_list_content_sha256" => table.node_list.content_sha256,
            "node_list_compressed_sha256" => table.node_list.compressed_sha256,
            "node_list_canonical_sha256" => table.node_list.canonical_sha256,
            "table_canonical_sha256" => canonical_sha,
            "table_object_sha256" => object_sha,
            "table_canonical_reference" => "objects/grant1-r-table.canonical",
            "table_object_reference" => "objects/grant1-r-table.jls",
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
        seams = _seam_comparisons(table, runtime_inputs)
        seam_check = a1_check_3(seams)
        discrepancy = seam_check.status == :PASS ? _seam_discrepancy(seams) : nothing
        grid_rows, _ = _grid_comparisons(table, runtime_inputs, seams;
                                         seam_discrepancy=discrepancy)
        grid_check = a1_check_4(grid_rows)
        held_rows = _heldout_comparisons(table, runtime_inputs)
        held_check = a1_check_8(held_rows;
            node_coordinates=Set((node.alpha, node.spin) for node in table.node_list.nodes))
        seam_eligible = seam_check.status == :PASS && !isnothing(discrepancy)
        seam_upper = seam_eligible ?
            _upper_float_token(discrepancy) : nothing
        record = Dict("schema" => "cyax-0252-a1-grant1-qualification-v1",
            "work_id" => WORK_ID, "run_id" => context.grant["run_id"],
            "checks" => Dict("A1-3" => _check_record(seam_check),
                             "A1-4" => _check_record(grid_check),
                             "A1-8" => _check_record(held_check)),
            "seam_discrepancy_upper" => seam_upper,
            "seam_discrepancy_eligible" => seam_eligible)
        qualification[] = (record=record, seams=seams, seam_check=seam_check,
                           grid_check=grid_check, held_check=held_check)
        qualification_sha[] = write_record!(context.output_root,
            "records/grant1-qualification.json", record)
        nothing
    end)
    qualified = qualification[]
    identity_map = identity_ref[]
    custody = Dict("schema" => CUSTODY_RECORD_SCHEMA, "work_id" => WORK_ID,
        "run_id" => context.grant["run_id"],
        "table_object_reference" => "objects/grant1-r-table.jls",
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

function _run_grant1!(context)
    recorder = begin_phase_log(context.output_root, "grant1", context.grant["run_id"])
    scratch = nothing
    state = nothing
    try
        _phase!(recorder, "launcher_start", () -> Dict("mode" => GRANT1_SCOPE,
            "run_id" => context.grant["run_id"]))
        _phase!(recorder, "pre_entry_checks", () -> begin
            write_record!(context.output_root, "records/grant1-pre-entry.json",
                          _preentry_record(context, :grant1))
            nothing
        end)
        runtime = _phase!(recorder, "runtime_load", () -> begin
            identity = _runtime_identity(normpath(joinpath(@__DIR__, "..", "..")))
            write_record!(context.output_root, "records/runtime-identity.json", identity)
            identity
        end)
        runtime_inputs = _phase!(recorder, "input_and_geometry_verification", () -> begin
            scratch = _run_scratch_root(context, :grant1)
            loaded = _load_runtime_inputs(context, scratch, :grant1)
            write_record!(context.output_root, "records/grant1-inputs.json", Dict(
                "schema" => "cyax-0252-a1-inputs-v1", "selection" => loaded.identity,
                "fits" => loaded.fit_identity, "grid" => loaded.grid_identity,
                "runtime_identity_sha256" => _sha256_bytes(S3._canonical_json_bytes(runtime))))
            write_record!(context.output_root, "records/grant1-geometry.json", loaded.geometry)
            loaded
        end)
        state = _grant1_build_and_qualify!(context, recorder, runtime_inputs)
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
        "mu25_eV25" => string(numerator(point.mu25_ev25), "/", denominator(point.mu25_ev25)),
        "counts" => Dict("C" => tally.counts.C, "X" => tally.counts.X,
                         "B" => tally.counts.B, "U" => tally.counts.U),
        "total" => tally.total,
        "lower_compatible_weight" => string(tally.lower_compatible_weight),
        "upper_compatible_weight" => string(tally.upper_compatible_weight),
        "unresolved_weight" => string(tally.unresolved_weight))
end

function _run_grant2!(context)
    recorder = begin_phase_log(context.output_root, "grant2", context.grant["run_id"])
    try
        _phase!(recorder, "launcher_start", () -> Dict("mode" => GRANT2_SCOPE,
            "run_id" => context.grant["run_id"]))
        _phase!(recorder, "pre_entry_checks", () -> begin
            write_record!(context.output_root, "records/grant2-pre-entry.json",
                          _preentry_record(context, :grant2))
            write_record!(context.output_root, "records/grant2-grant1-custody.json",
                          Dict("schema" => "cyax-0252-a1-grant1-reference-v1",
                            "work_id" => WORK_ID,
                            "grant1_run_id" => context.custody["run_id"],
                            "custody_sha256" => context.options["--grant1-custody-sha256"],
                            "build_record_sha256" => context.options["--build-record-sha256"],
                            "qualification_record_sha256" =>
                                context.custody["qualification_record_sha256"]))
            nothing
        end)
        runtime_identity = _phase!(recorder, "runtime_load", () -> begin
            identity = _runtime_identity(normpath(joinpath(@__DIR__, "..", "..")))
            write_record!(context.output_root, "records/runtime-identity.json", identity)
            identity
        end)
        runtime_inputs = _phase!(recorder, "input_and_geometry_verification", () -> begin
            scratch = _run_scratch_root(context, :grant2)
            loaded = _load_runtime_inputs(context, scratch, :grant2)
            write_record!(context.output_root, "records/grant2-inputs.json",
                          _runtime_inputs_record(loaded, runtime_identity))
            loaded
        end)
        table_identity = _phase!(recorder, "frozen_table_digest_verification", () -> begin
            canonical_sha = S3.verify_table(context.table)
            object_sha = _sha256_file(context.options["--table-object"])
            canonical_sha == context.options["--table-canonical-sha256"] &&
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
                "qualification_record_sha256" => qualification.sha256,
                "seam_discrepancy_upper" => isnothing(qualification.seam_discrepancy) ?
                    nothing : repr(qualification.seam_discrepancy),
                "seam_discrepancy_eligible" => qualification.eligible))
            (canonical_sha256=canonical_sha, object_sha256=object_sha)
        end)

        checks = A1CheckResult[]
        check1 = _check_with_phase!(recorder, context.output_root, "A1-1", () -> begin
            expected = context.build_record["identities"]
            observed = _a1_identity_values(context.table, runtime_inputs, context.options)
            a1_check_1(expected, observed;
                expected_table_sha256=context.grant["grant1_table_canonical_sha256"],
                recorded_table_sha256=context.build_record["table_canonical_sha256"],
                consumed_table_sha256=table_identity.canonical_sha256)
        end)
        push!(checks, check1)

        fit_state = Ref{Any}(nothing)
        check2 = _check_with_phase!(recorder, context.output_root, "A1-2", () -> begin
            fit_state[] = _a1_fit_and_nodes(context, runtime_inputs,
                context.grant1_qualification.seam_discrepancy)
            fit_state[].check
        end)
        push!(checks, check2)

        seam_state = Ref{Any}(nothing)
        check3 = _check_with_phase!(recorder, context.output_root, "A1-3", () -> begin
            seams = _seam_comparisons(context.table, runtime_inputs)
            raw = a1_check_3(seams)
            bound = _grant1_bound_check(raw, seams,
                context.grant1_qualification.seam_discrepancy)
            seam_state[] = (rows=seams, check=bound)
            bound
        end)
        push!(checks, check3)

        grid_state = Ref{Any}(nothing)
        check4 = _check_with_phase!(recorder, context.output_root, "A1-4", () -> begin
            rows, _ = _grid_comparisons(context.table, runtime_inputs, seam_state[].rows;
                seam_discrepancy=context.grant1_qualification.seam_discrepancy)
            result = a1_check_4(rows)
            grid_state[] = rows
            result
        end)
        push!(checks, check4)

        check5 = _check_with_phase!(recorder, context.output_root, "A1-5",
                                    () -> a1_check_5())
        push!(checks, check5)

        check6 = _check_with_phase!(recorder, context.output_root, "A1-6", () ->
            a1_check_6(fit_state[].residuals))
        push!(checks, check6)

        population_state = Ref{Any}(nothing)
        check7 = _check_with_phase!(recorder, context.output_root, "A1-7", () -> begin
            population_state[] = _population_evidence(runtime_inputs, context.table,
                context.grant1_qualification.seam_discrepancy)
            population_state[].check
        end)
        push!(checks, check7)

        heldout_state = Ref{Any}(nothing)
        check8 = _check_with_phase!(recorder, context.output_root, "A1-8", () -> begin
            rows = _heldout_comparisons(context.table, runtime_inputs)
            result = a1_check_8(rows;
                node_coordinates=Set((node.alpha, node.spin)
                                     for node in context.table.node_list.nodes))
            heldout_state[] = rows
            result
        end)
        push!(checks, check8)

        coverage = _check_with_phase!(recorder, context.output_root,
            "NB-4_distinct_coverage_count", () -> begin
                _coverage_from_outputs(context.table, runtime_inputs, seam_state[].rows,
                                       grid_state[], heldout_state[]).check
            end)

        _phase!(recorder, "tallies", () -> begin
            tallies = population_state[].tallies
            length(tallies) == length(runtime_inputs.mu_points) == 111 ||
                throw(A1Error(:TALLY_COUNT_MISMATCH, "population tally count differs from 111"))
            records = [_tally_record(tally, index, runtime_inputs.mu_points[index])
                       for (index, tally) in enumerate(tallies)]
            write_record!(context.output_root, "records/per-mu-tallies.json", Dict(
                "schema" => "cyax-0252-a1-per-mu-tallies-v1", "work_id" => WORK_ID,
                "run_id" => context.grant["run_id"], "tallies" => records))
            nothing
        end)

        verdict = _phase!(recorder, "verdict_write", () -> begin
            result = joint_verdict(checks, coverage, population_state[].tallies)
            write_record!(context.output_root, "records/grant2-verdict.json", Dict(
                "schema" => "cyax-0252-a1-joint-verdict-v1", "work_id" => WORK_ID,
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
        _phase!(recorder, "exit", () -> _write_exit_record!(context.output_root,
            :grant2, context.grant["run_id"], 0,
            verdict.status == :PASS ? "COMPLETED_PASS" : "COMPLETED_FAIL");
            exit_status=0)
        return 0
    catch err
        if isnothing(recorder.open_phase)
            try
                _phase!(recorder, "exit", () -> _write_exit_record!(context.output_root,
                    :grant2, context.grant["run_id"], 1,
                    err isa A1Error ? String(err.category) : "TECHNICAL_FAILURE");
                    exit_status=1)
            catch
            end
        end
        rethrow(err)
    end
end

function _main(grant::Symbol, args::AbstractVector{<:AbstractString}; entrypoint_file)
    options = validate_cli_args(args, grant)
    if isnothing(options)
        println("CYAX-0252 A1 ", grant == :grant1 ? "build/qualify" : "checks/verdict",
                " launcher; provide the exact grant, source, input, and scratch identities")
        return 0
    end
    context = _verify_cli_files(options, grant, entrypoint_file)
    context = _claim_attempt!(context, grant)
    return grant == :grant1 ? _run_grant1!(context) : _run_grant2!(context)
end

grant1_main(args::AbstractVector{<:AbstractString}=ARGS; entrypoint_file=@__FILE__) =
    _main(:grant1, args; entrypoint_file)
grant2_main(args::AbstractVector{<:AbstractString}=ARGS; entrypoint_file=@__FILE__) =
    _main(:grant2, args; entrypoint_file)

end # module Cyax252A1Harness
