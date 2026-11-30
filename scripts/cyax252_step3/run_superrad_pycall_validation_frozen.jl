# Frozen one-session entry point for the bounded SuperRad comparison.
#
# Exact invocation:
#   julia --project=. scripts/cyax252_step3/run_superrad_pycall_validation_frozen.jl
#
# The four CYAX252_* input variables below are mandatory. This file fixes the
# boundary binding, evidence text and decompressor callback so the operator
# does not provide scientific callbacks or free-text claims at launch.

const _CYAX252_FROZEN_REQUIRED_ENV = (
    "CYAX252_STEP3_TMPDIR",
    "CYAX252_SUPERRAD_WHEEL_PATH",
    "CYAX252_SUPERRAD_SELECTION_IDENTITY_PATH",
    "CYAX252_SUPERRAD_PUBLIC_SAMPLE_PATH")
for name in _CYAX252_FROZEN_REQUIRED_ENV
    isempty(strip(get(ENV, name, ""))) &&
        error(string("set ", name, " explicitly before loading step3.jl"))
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
    manifest = prepare_superrad_pycall_validation_manifest(
        CYAX252_FROZEN_SELECTION_IDENTITY_PATH,
        CYAX252_FROZEN_PUBLIC_SAMPLE_PATH;
        decompress_zstd=_cyax252_frozen_zstd_decompress)
    result = run_superrad_pycall_validation!(manifest;
        selection_identity_path=CYAX252_FROZEN_SELECTION_IDENTITY_PATH,
        public_sample_path=CYAX252_FROZEN_PUBLIC_SAMPLE_PATH,
        decompress_zstd=_cyax252_frozen_zstd_decompress,
        boundary_binding=:shared_hull,
        boundary_evidence=CYAX252_FROZEN_BOUNDARY_EVIDENCE,
        scratch_root=_CYAX252_FROZEN_SCRATCH_ROOT)
    return merge(result, (frozen_launcher=(
        selection_identity_sha256=bytes2hex(SHA.sha256(
            read(CYAX252_FROZEN_SELECTION_IDENTITY_PATH))),
        public_sample_sha256=bytes2hex(SHA.sha256(
            read(CYAX252_FROZEN_PUBLIC_SAMPLE_PATH))),
        boundary_binding="shared_hull",
        boundary_evidence=CYAX252_FROZEN_BOUNDARY_EVIDENCE),))
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    const CYAX252_FROZEN_VALIDATION_RESULT =
        run_frozen_superrad_pycall_validation!()
    show(stdout, MIME("text/plain"), CYAX252_FROZEN_VALIDATION_RESULT)
    println(stdout)
end
