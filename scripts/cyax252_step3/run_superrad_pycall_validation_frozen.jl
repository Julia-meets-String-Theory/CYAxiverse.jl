# Frozen one-session entry point for the bounded SuperRad comparison.
#
# Exact invocation:
#   JULIA_LOAD_PATH='@:@v#.#:@stdlib' JULIA_DEPOT_PATH='<explicit depot>' \
#   PATH='<PATH containing zstd and unzip>' \
#   julia --startup-file=no --compiled-modules=strict --project=. \
#     scripts/cyax252_step3/run_superrad_pycall_validation_frozen.jl
#
# The four CYAX252_* input variables below are mandatory. This file fixes the
# boundary binding, evidence text and decompressor callback so the operator
# does not provide scientific callbacks or free-text claims at launch.

const _CYAX252_FROZEN_REQUIRED_ENV = (
    "CYAX252_STEP3_TMPDIR",
    "CYAX252_SUPERRAD_WHEEL_PATH",
    "CYAX252_SUPERRAD_SELECTION_IDENTITY_PATH",
    "CYAX252_SUPERRAD_PUBLIC_SAMPLE_PATH",
    "JULIA_LOAD_PATH",
    "JULIA_DEPOT_PATH",
    "PATH")
for name in _CYAX252_FROZEN_REQUIRED_ENV
    isempty(strip(get(ENV, name, ""))) &&
        error(string("set ", name, " explicitly before loading step3.jl"))
end

const _CYAX252_FROZEN_JULIA_LOAD_PATH = "@:@v#.#:@stdlib"
get(ENV, "JULIA_LOAD_PATH", "") == _CYAX252_FROZEN_JULIA_LOAD_PATH ||
    error("JULIA_LOAD_PATH must be @:@v#.#:@stdlib")
isempty(strip(get(ENV, "JULIA_DEPOT_PATH", ""))) &&
    error("JULIA_DEPOT_PATH must be explicitly set")
for command in ("zstd", "unzip")
    isnothing(Sys.which(command)) &&
        error(string("PATH must resolve ", command))
end
for name in ("CYAX252_SUPERRAD_WHEEL_PATH",
             "CYAX252_SUPERRAD_SELECTION_IDENTITY_PATH",
             "CYAX252_SUPERRAD_PUBLIC_SAMPLE_PATH")
    isfile(ENV[name]) || error(string(name, " must name an existing file"))
end

function _cyax252_resolved_candidate(path::AbstractString)
    candidate = abspath(normpath(String(path)))
    suffix = String[]
    ancestor = candidate
    while !ispath(ancestor)
        parent, component = splitdir(ancestor)
        parent == ancestor && error("could not resolve the scratch path ancestor")
        push!(suffix, component)
        ancestor = parent
    end
    resolved = realpath(ancestor)
    for component in Iterators.reverse(suffix)
        resolved = joinpath(resolved, component)
    end
    return normpath(resolved)
end

function _cyax252_is_within(path::AbstractString, root::AbstractString)
    return path == root || startswith(path,
        String(root) * string(Base.Filesystem.path_separator))
end

const _CYAX252_FROZEN_REPOSITORY_ROOT =
    realpath(normpath(joinpath(@__DIR__, "..", "..")))
const _CYAX252_FROZEN_SCRATCH_CANDIDATE =
    _cyax252_resolved_candidate(ENV["CYAX252_STEP3_TMPDIR"])
_cyax252_is_within(_CYAX252_FROZEN_SCRATCH_CANDIDATE,
    _CYAX252_FROZEN_REPOSITORY_ROOT) &&
    error("CYAX252_STEP3_TMPDIR must be outside the repository")
mkpath(_CYAX252_FROZEN_SCRATCH_CANDIDATE)
isempty(readdir(_CYAX252_FROZEN_SCRATCH_CANDIDATE)) ||
    error("CYAX252_STEP3_TMPDIR must name a fresh empty scratch directory")
const _CYAX252_FROZEN_SCRATCH_ROOT =
    realpath(_CYAX252_FROZEN_SCRATCH_CANDIDATE)
_cyax252_is_within(_CYAX252_FROZEN_SCRATCH_ROOT,
    _CYAX252_FROZEN_REPOSITORY_ROOT) &&
    error("CYAX252_STEP3_TMPDIR must be outside the repository")

include("prepare_pycall_validation.jl")

const CYAX252_FROZEN_SELECTION_IDENTITY_PATH =
    realpath(ENV["CYAX252_SUPERRAD_SELECTION_IDENTITY_PATH"])
const CYAX252_FROZEN_PUBLIC_SAMPLE_PATH =
    realpath(ENV["CYAX252_SUPERRAD_PUBLIC_SAMPLE_PATH"])
const CYAX252_FROZEN_BOUNDARY_EVIDENCE = string(
    "INFERENCE — rel_sca_cloud.py SHA-256 ",
    Cyax252Step3.SUPERRAD_SOURCE_SHA256,
    "; source lines 24–30 load the shared m=1 (y,a) points and construct both ",
    "LinearNDInterpolator instances from those points; lines 140 and 176 use ",
    "the corresponding _f1wr and _f1wi objects. Binding=:shared_hull.")

function _cyax252_frozen_zstd_decompress(bytes::AbstractVector{UInt8})
    zstd_path = Sys.which("zstd")
    isnothing(zstd_path) && throw(Cyax252Step3.Step3Error(
        :INVALID_VALIDATION_ENVIRONMENT, "the frozen zstd command is unavailable"))
    digest = bytes2hex(SHA.sha256(bytes))
    directory = joinpath(_CYAX252_FROZEN_SCRATCH_ROOT,
                          string("selection-decompress-", digest))
    mkpath(directory)
    compressed_path = joinpath(directory, "selection-identity.zst")
    plain_path = joinpath(directory, "selection-identity.json")
    if isfile(compressed_path)
        read(compressed_path) == bytes || throw(Cyax252Step3.Step3Error(
            :SUPERRAD_IDENTITY_MISMATCH,
            "existing frozen selection staging bytes differ from the current input"))
    else
        ispath(compressed_path) && throw(Cyax252Step3.Step3Error(
            :SUPERRAD_RESOURCE_UNAVAILABLE,
            "frozen selection staging path already exists without a regular file"))
        open(compressed_path, "w") do io
            write(io, bytes)
            flush(io)
        end
    end
    if !isfile(plain_path)
        command = Cmd([String(zstd_path), "-q", "-d", "-c", compressed_path])
        run(pipeline(command; stdout=plain_path))
    end
    return read(plain_path)
end

function run_frozen_superrad_pycall_validation!()
    session_directory = mktempdir(_CYAX252_FROZEN_SCRATCH_ROOT;
        prefix="superrad-validation-session-", cleanup=false)
    writers = superrad_pycall_scratch_writers(session_directory)
    recorder = Cyax252Step3._superrad_stage_recorder(writers.stage_writer)
    manifest_stage = Cyax252Step3._superrad_perform_session_stage!(
        recorder, :manifest_preparation,
        () -> prepare_superrad_pycall_validation_manifest(
            CYAX252_FROZEN_SELECTION_IDENTITY_PATH,
            CYAX252_FROZEN_PUBLIC_SAMPLE_PATH;
            decompress_zstd=_cyax252_frozen_zstd_decompress),
        manifest -> (sha256=manifest.sha256,
                     point_count=length(manifest.coordinates),
                     byte_count=length(manifest.bytes)))
    result = if !isnothing(manifest_stage.failure)
        (status=:FAILED, failed_stage=manifest_stage.failure.stage,
         failure=manifest_stage.failure, stage_records=Tuple(recorder.records),
         session_consumed=false,
         final_stage_sha256=recorder.predecessor_sha256,
         synthetic_manifest_sha256=nothing,
         session_directory=realpath(session_directory))
    else
        run_superrad_pycall_validation!(manifest_stage.value;
            selection_identity_path=CYAX252_FROZEN_SELECTION_IDENTITY_PATH,
            public_sample_path=CYAX252_FROZEN_PUBLIC_SAMPLE_PATH,
            decompress_zstd=_cyax252_frozen_zstd_decompress,
            boundary_binding=:shared_hull,
            boundary_evidence=CYAX252_FROZEN_BOUNDARY_EVIDENCE,
            session_directory, writers, stage_recorder=recorder)
    end
    return merge(result, (frozen_launcher=(
        selection_identity_sha256=bytes2hex(SHA.sha256(
            read(CYAX252_FROZEN_SELECTION_IDENTITY_PATH))),
        public_sample_sha256=bytes2hex(SHA.sha256(
            read(CYAX252_FROZEN_PUBLIC_SAMPLE_PATH))),
        boundary_binding="shared_hull",
        boundary_evidence=CYAX252_FROZEN_BOUNDARY_EVIDENCE),))
end

function _cyax252_frozen_source_identity(result)
    hasproperty(result, :stage_records) || return nothing
    for record in result.stage_records
        record.stage == "julia_preflight" || continue
        preflight = record.payload.source_preflight
        hasproperty(preflight, :julia_environment) || return nothing
        environment = preflight.julia_environment
        hasproperty(environment, :source_identity) || return nothing
        return environment.source_identity
    end
    return nothing
end

function _cyax252_frozen_geometry_summary(result)
    hasproperty(result, :verified_geometry) || return ()
    geometry = result.verified_geometry
    hasproperty(geometry, :identities) || return ()
    identities = geometry.identities
    return Tuple((role=String(role),
                  content_sha256=value.content_sha256,
                  point_count=value.point_count,
                  simplex_count=value.simplex_count,
                  inventory_sha256=value.inventory_sha256)
                 for (role, value) in sort!(collect(identities);
                                           by=pair -> String(pair.first)))
end

function _cyax252_frozen_result_summary(result)
    return (schema="cyax252-superrad-frozen-launch-summary-v1",
        status=String(result.status),
        failed_stage=hasproperty(result, :failed_stage) ? result.failed_stage : nothing,
        failure=hasproperty(result, :failure) ? result.failure : nothing,
        session_consumed=hasproperty(result, :session_consumed) ?
            result.session_consumed :
            any(record -> record.stage == "comparison_start", result.stage_records),
        point_count=hasproperty(result, :point_count) ? result.point_count : 0,
        comparison_failure_count=hasproperty(result, :failure_count) ?
            result.failure_count : nothing,
        stage_count=length(result.stage_records),
        final_stage_sha256=result.final_stage_sha256,
        synthetic_manifest_sha256=result.synthetic_manifest_sha256,
        wheel_sha256=hasproperty(result, :wheel_sha256) ? result.wheel_sha256 :
            CYAX252_SUPERRAD_LAUNCH.identity.wheel_sha256,
        source_identity=_cyax252_frozen_source_identity(result),
        geometry=_cyax252_frozen_geometry_summary(result),
        frozen_inputs=hasproperty(result, :frozen_launcher) ? result.frozen_launcher : nothing)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    const CYAX252_FROZEN_VALIDATION_RESULT =
        run_frozen_superrad_pycall_validation!()
    summary = _cyax252_frozen_result_summary(CYAX252_FROZEN_VALIDATION_RESULT)
    write(stdout, Cyax252Step3._canonical_json_bytes(
        Cyax252Step3._superrad_json_safe(summary)))
    println(stdout)
    summary.status == "FAILED" && exit(1)
end
