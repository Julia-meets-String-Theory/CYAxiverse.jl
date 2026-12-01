const _CYAX252_EXPLICIT_SCRATCH = get(ENV, "CYAX252_STEP3_TMPDIR", "")
isempty(strip(_CYAX252_EXPLICIT_SCRATCH)) &&
    error("set CYAX252_STEP3_TMPDIR explicitly before loading step3.jl")

if !isdefined(@__MODULE__, :Cyax252Step3)
    include("step3.jl")
end

using SHA

const _CYAX252_FROZEN_JULIA_LOAD_PATH = "@:@v#.#:@stdlib"
get(ENV, "JULIA_LOAD_PATH", "") == _CYAX252_FROZEN_JULIA_LOAD_PATH ||
    throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
        "set JULIA_LOAD_PATH=@:@v#.#:@stdlib so the pinned PyCall environment resolves"))
isempty(strip(get(ENV, "JULIA_DEPOT_PATH", ""))) &&
    throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
        "set JULIA_DEPOT_PATH explicitly for the frozen PyCall environment"))
const _CYAX252_RESOLVED_PYCALL_PATH = Base.find_package("PyCall")
isnothing(_CYAX252_RESOLVED_PYCALL_PATH) &&
    throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
        "PyCall is not resolvable through the frozen Julia load path"))
const _CYAX252_PYCALL_PROJECT_PATH = joinpath(
    dirname(dirname(_CYAX252_RESOLVED_PYCALL_PATH)), "Project.toml")
const _CYAX252_PYCALL_PROJECT = Cyax252Step3.TOML.parsefile(
    _CYAX252_PYCALL_PROJECT_PATH)
String(get(_CYAX252_PYCALL_PROJECT, "version", "")) == "1.96.4" ||
    throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
        "the frozen Julia load path must resolve PyCall 1.96.4"))
for command in ("zstd", "unzip")
    isnothing(Sys.which(command)) &&
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
            string("the frozen PATH does not resolve ", command)))
end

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
        ispath(wheel_root) && throw(Cyax252Step3.Step3Error(
            :INVALID_REFERENCE_IDENTITY,
            "a partial wheel unpack exists; use a fresh empty validation scratch root"))
        mkpath(wheel_root)
        try
            run(`unzip -q $resolved_wheel -d $wheel_root`)
        catch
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
        session_directory::Union{Nothing,AbstractString}=nothing,
        writers::Union{Nothing,NamedTuple}=nothing,
        stage_recorder::Union{Nothing,Cyax252Step3.SuperRadSessionStageRecorder}=nothing,
        scratch_root::AbstractString=CYAX252_SUPERRAD_LAUNCH.scratch_root)
    package_root = CYAX252_SUPERRAD_LAUNCH.package_root
    grid_path = joinpath(package_root, "data", "m1_sc_mds.npz")
    fits_path = joinpath(package_root, "data", "sc_fits.npz")
    directory = isnothing(session_directory) ?
        mktempdir(abspath(normpath(String(scratch_root)));
                  prefix="superrad-validation-session-", cleanup=false) :
        realpath(String(session_directory))
    session_writers = isnothing(writers) ?
        superrad_pycall_scratch_writers(directory) : writers
    recorder = isnothing(stage_recorder) ?
        Cyax252Step3._superrad_stage_recorder(session_writers.stage_writer) :
        stage_recorder
    failed_result = function (failure)
        return (status=:FAILED, failed_stage=failure.stage, failure,
            stage_records=Tuple(recorder.records),
            session_consumed=any(record -> record.stage == "comparison_start",
                                 recorder.records),
            final_stage_sha256=recorder.predecessor_sha256,
            synthetic_manifest_sha256=hasproperty(manifest, :sha256) ?
                manifest.sha256 : nothing,
            session_directory=realpath(directory),
            wheel_sha256=CYAX252_SUPERRAD_LAUNCH.identity.wheel_sha256)
    end
    grid_stage = Cyax252Step3._superrad_perform_session_stage!(
        recorder, :grid_load,
        () -> Cyax252Step3.load_superrad_grid(grid_path;
            expected_sha256=Cyax252Step3.SUPERRAD_GRID_SHA256),
        grid -> (source_sha256=grid.source_sha256,
                 ordered_data_sha256=grid.ordered_data_sha256,
                 shape=grid.shape, value_count=length(grid.wr),
                 expected_archive_sha256=Cyax252Step3.SUPERRAD_GRID_SHA256))
    isnothing(grid_stage.failure) || return failed_result(grid_stage.failure)
    grid = grid_stage.value

    fits_stage = Cyax252Step3._superrad_perform_session_stage!(
        recorder, :fits_load,
        () -> Cyax252Step3.load_superrad_fits(fits_path;
            expected_sha256=Cyax252Step3.SUPERRAD_FITS_SHA256),
        fits -> (source_sha256=fits.source_sha256,
                 coefficients_sha256=fits.coefficients_sha256,
                 expected_archive_sha256=Cyax252Step3.SUPERRAD_FITS_SHA256,
                 shapes=(amat1=size(fits.fits.amat1),
                         bmat1=size(fits.fits.bmat1),
                         cmat1=size(fits.fits.cmat1))))
    isnothing(fits_stage.failure) || return failed_result(fits_stage.failure)
    fits = fits_stage.value
    fits_verification = Cyax252Step3._superrad_perform_session_stage!(
        recorder, :fits_verification,
        () -> Cyax252Step3.verify_superrad_fits_data(fits),
        _ -> (coefficients_sha256=fits.coefficients_sha256,
              status="PASSED"))
    isnothing(fits_verification.failure) ||
        return failed_result(fits_verification.failure)

    julia_preflight = () -> begin
        julia_environment = superrad_pycall_julia_manifest_identity()
        preflight = Cyax252Step3.preflight_superrad_archives(
            fits_path, grid_path;
            fits_sha256=Cyax252Step3.SUPERRAD_FITS_SHA256,
            grid_sha256=Cyax252Step3.SUPERRAD_GRID_SHA256)
        (julia_environment,
         launch_context=superrad_pycall_launch_context(),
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
        decompress_zstd, session_directory=directory, writers=session_writers,
        stage_recorder=recorder, julia_preflight)
    return merge(result, (session_directory=realpath(directory),
                          wheel_sha256=CYAX252_SUPERRAD_LAUNCH.identity.wheel_sha256))
end
