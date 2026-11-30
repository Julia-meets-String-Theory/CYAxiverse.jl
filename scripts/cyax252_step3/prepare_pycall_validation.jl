const _CYAX252_EXPLICIT_SCRATCH = get(ENV, "CYAX252_STEP3_TMPDIR", "")
isempty(strip(_CYAX252_EXPLICIT_SCRATCH)) &&
    error("set CYAX252_STEP3_TMPDIR explicitly before loading step3.jl")

if !isdefined(@__MODULE__, :Cyax252Step3)
    include("step3.jl")
end

using SHA

function _cyax252_sha256_file(path::AbstractString)
    isfile(path) || error("pinned validation input is missing")
    return bytes2hex(SHA.sha256(read(path)))
end

"""Verify and unpack the pinned wheel before any PyCall import can start Python."""
function prepare_pycall_validation!(;
        wheel_path::AbstractString=get(ENV, "CYAX252_SUPERRAD_WHEEL_PATH", ""),
        scratch_root::AbstractString=get(ENV, "CYAX252_STEP3_TMPDIR", ""))
    isempty(wheel_path) && error("set CYAX252_SUPERRAD_WHEEL_PATH to the pinned wheel")
    isempty(scratch_root) && error("set CYAX252_STEP3_TMPDIR to the private scratch directory")
    normalized_scratch = abspath(normpath(String(scratch_root)))
    mkpath(normalized_scratch)
    Cyax252Step3Runtime.prepare_validation_environment!(tmpdir=normalized_scratch)
    resolved_wheel = realpath(String(wheel_path))
    wheel_sha256 = _cyax252_sha256_file(resolved_wheel)
    wheel_sha256 == Cyax252Step3.SUPERRAD_WHEEL_SHA256 ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
            "SuperRad wheel digest differs from the frozen package identity"))

    wheel_root = joinpath(normalized_scratch,
                          string("superrad-wheel-", first(wheel_sha256, 16)))
    package_root = joinpath(wheel_root, "superrad")
    if !isdir(package_root)
        ispath(wheel_root) && rm(wheel_root; recursive=true, force=true)
        mkpath(wheel_root)
        try
            run(`unzip -q $resolved_wheel -d $wheel_root`)
        catch
            rm(wheel_root; recursive=true, force=true)
            rethrow()
        end
    end
    isdir(package_root) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
            "pinned wheel did not unpack the SuperRad package root"))
    resolved_package_root = realpath(package_root)
    for (relative_path, expected_sha256) in Cyax252Step3.SUPERRAD_RUNTIME_FILE_SHA256
        path = joinpath(resolved_package_root, split(relative_path, '/')...)
        _cyax252_sha256_file(path) == expected_sha256 ||
            throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                string("unpacked pinned wheel resource digest differs for ", relative_path)))
    end

    path_before = get(ENV, "PYTHONPATH", "")
    delimiter = Sys.iswindows() ? ';' : ':'
    prior_entries = filter(!isempty, split(path_before, delimiter))
    normalized_root = normpath(realpath(wheel_root))
    retained_entries = filter(prior_entries) do entry
        normpath(abspath(entry)) != normalized_root
    end
    path_after = join((normalized_root, retained_entries...), delimiter)
    ENV["PYTHONPATH"] = path_after
    ENV["CYAX252_SUPERRAD_WHEEL_PATH"] = resolved_wheel
    identity = (
        wheel_sha256,
        wheel_path=resolved_wheel,
        package_root=resolved_package_root,
        pythonpath_before_sha256=bytes2hex(SHA.sha256(codeunits(path_before))),
        pythonpath_after_sha256=bytes2hex(SHA.sha256(codeunits(path_after))),
        pythonpath_prepend=normalized_root)
    return (; identity, wheel_root=normalized_root,
            package_root=resolved_package_root,
            scratch_root=realpath(normalized_scratch))
end

if isdefined(@__MODULE__, :PyCall)
    error("prepare_pycall_validation.jl must run before PyCall is imported")
end

const CYAX252_SUPERRAD_LAUNCH = prepare_pycall_validation!()
const CYAX252_SUPERRAD_LAUNCHER_IDENTITY = CYAX252_SUPERRAD_LAUNCH.identity
include("superrad_pycall_harness.jl")

"""Create the manifest only after the pinned collision inputs pass the guard."""
function prepare_superrad_pycall_validation_manifest(
        selection_identity_path::AbstractString,
        public_sample_path::AbstractString;
        decompress_zstd::Function)
    return Cyax252Step3.superrad_validation_manifest(
        collision_guard=coordinates -> begin
            record = superrad_pycall_preentry_guard(coordinates;
                selection_identity_path, public_sample_path, decompress_zstd)
            record.status == "PASSED"
        end)
end

"""Run the pinned comparison callbacks and persist only in private scratch."""
function run_superrad_pycall_validation!(manifest::NamedTuple;
        selection_identity_path::AbstractString,
        public_sample_path::AbstractString,
        decompress_zstd::Function,
        boundary_binding::Symbol,
        boundary_evidence::AbstractString,
        boundary_interpolators=nothing,
        scratch_root::AbstractString=CYAX252_SUPERRAD_LAUNCH.scratch_root)
    package_root = CYAX252_SUPERRAD_LAUNCH.package_root
    grid_path = joinpath(package_root, "data", "m1_sc_mds.npz")
    fits_path = joinpath(package_root, "data", "sc_fits.npz")
    grid = Cyax252Step3.load_superrad_grid(grid_path;
        expected_sha256=Cyax252Step3.SUPERRAD_GRID_SHA256)
    fits = Cyax252Step3.load_superrad_fits(fits_path;
        expected_sha256=Cyax252Step3.SUPERRAD_FITS_SHA256)
    session_directory = mktempdir(abspath(normpath(String(scratch_root)));
                                  prefix="superrad-validation-session-")
    julia_preflight = () -> begin
        julia_environment = superrad_pycall_julia_manifest_identity()
        preflight = Cyax252Step3.preflight_superrad_archives(
            fits_path, grid_path;
            fits_sha256=Cyax252Step3.SUPERRAD_FITS_SHA256,
            grid_sha256=Cyax252Step3.SUPERRAD_GRID_SHA256)
        (julia_environment,
         fits_source_sha256=preflight.fits.source_sha256,
         grid_source_sha256=preflight.grid.source_sha256,
         fits_member_names=Tuple(sort!(collect(keys(preflight.fits.members)))),
         grid_member_names=Tuple(sort!(collect(keys(preflight.grid.members)))),
         duplicate_grid_coordinates=preflight.duplicate_points.count,
         duplicate_grid_rows_sha256=preflight.duplicate_points.sha256)
    end
    result = run_superrad_pycall_validation_session(
        grid, fits, manifest; selection_identity_path, public_sample_path,
        boundary_binding, boundary_evidence, boundary_interpolators,
        decompress_zstd, session_directory, julia_preflight)
    return merge(result, (session_directory=realpath(session_directory),
                          wheel_sha256=CYAX252_SUPERRAD_LAUNCH.identity.wheel_sha256))
end
