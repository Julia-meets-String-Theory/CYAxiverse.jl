# Optional, one-time SuperRad comparison bridge.
#
# Load the Julia implementation before evaluating any constants that refer to
# Cyax252Step3. This file does not import SuperRad or construct a model at load.
if !isdefined(@__MODULE__, :Cyax252Step3)
    include("step3.jl")
end

using CYAxiverse
using SHA

if !isdefined(@__MODULE__, :PyCall)
    @eval import PyCall
end

const SUPERRAD_VALIDATION_ENVIRONMENT =
    Cyax252Step3Runtime.prepare_validation_environment!()
const SUPERRAD_VALIDATION_TMPDIR = SUPERRAD_VALIDATION_ENVIRONMENT.tmpdir
const SUPERRAD_VALIDATION_DEPOT_LAYER = SUPERRAD_VALIDATION_ENVIRONMENT.depot

const SUPERRAD_VALIDATION_OUTPUT_FIELDS =
    Cyax252Step3.SUPERRAD_VALIDATION_OUTPUT_FIELDS
const SUPERRAD_PYCALL_LAUNCHER_IDENTITY =
    isdefined(@__MODULE__, :CYAX252_SUPERRAD_LAUNCHER_IDENTITY) ?
        getfield(@__MODULE__, :CYAX252_SUPERRAD_LAUNCHER_IDENTITY) : nothing

_superrad_py_attr(object::PyCall.PyObject, name::AbstractString) =
    getproperty(object, String(name))

"""Check the existing optional PyCall extension without importing SuperRad."""
function _superrad_pycall_load_environment()
    for entry in Base.LOAD_PATH
        expanded = Base.load_path_expand(entry)
        project_path = basename(expanded) == "Project.toml" ? expanded :
                       joinpath(expanded, "Project.toml")
        manifest_path = joinpath(dirname(project_path), "Manifest.toml")
        (isfile(project_path) && isfile(manifest_path)) || continue
        manifest = Cyax252Step3.TOML.parsefile(manifest_path)
        dependencies = get(manifest, "deps", nothing)
        dependencies isa AbstractDict || continue
        package = get(dependencies, "PyCall", nothing)
        package isa AbstractVector && length(package) == 1 &&
            (package = only(package))
        package isa AbstractDict || continue
        String(get(package, "uuid", "")) ==
            "438e738f-606a-5dbb-bf0a-cddfbfd45ab0" || continue
        String(get(package, "version", "")) == "1.96.4" || continue
        return (load_path_entry=String(entry),
                project_path=realpath(project_path),
                project_sha256=bytes2hex(SHA.sha256(read(project_path))),
                manifest_path=realpath(manifest_path),
                manifest_sha256=bytes2hex(SHA.sha256(read(manifest_path))),
                package_tree_sha1=String(get(package, "git-tree-sha1", "")))
    end
    throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
        "no Julia load-path environment supplies the pinned PyCall 1.96.4 manifest"))
end

function superrad_pycall_package_identity()
    pycall_path = pathof(PyCall)
    isnothing(pycall_path) && throw(Cyax252Step3.Step3Error(
        :INVALID_VALIDATION_ENVIRONMENT, "PyCall module path is unavailable"))
    project_path = joinpath(dirname(dirname(realpath(pycall_path))), "Project.toml")
    isfile(project_path) || throw(Cyax252Step3.Step3Error(
        :INVALID_VALIDATION_ENVIRONMENT, "PyCall source package has no Project.toml"))
    project = Cyax252Step3.TOML.parsefile(project_path)
    version = string(Base.pkgversion(PyCall))
    version == "1.96.4" && String(get(project, "version", "")) == version ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
            "loaded PyCall identity is not the pinned 1.96.4 release"))
    supplier = _superrad_pycall_load_environment()
    supplier.load_path_entry == "@v#.#" ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
            "PyCall 1.96.4 must resolve from the explicitly loaded Julia version environment"))
    libpython = isdefined(PyCall, :libpython) ? getfield(PyCall, :libpython) : nothing
    current_python = isdefined(PyCall, :current_python) ? PyCall.current_python() : nothing
    return (; version, module_path=realpath(pycall_path),
            project_sha256=bytes2hex(SHA.sha256(read(project_path))), supplier,
            libpython=isnothing(libpython) ? nothing : string(libpython),
            current_python=isnothing(current_python) ? nothing : string(current_python),
            julia_load_path=Tuple(String.(Base.LOAD_PATH)),
            julia_depot_path=Tuple(String.(Base.DEPOT_PATH)))
end

function superrad_pycall_preflight()
    normpath(first(Base.DEPOT_PATH)) == normpath(SUPERRAD_VALIDATION_DEPOT_LAYER) ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
                                     "launch the reference session through prepare_pycall_validation.jl so its depot is local"))
    normpath(get(ENV, "CYAX252_STEP3_TMPDIR", "")) ==
        normpath(SUPERRAD_VALIDATION_TMPDIR) ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
                                     "the reference session must use its bound validation scratch directory"))
    extension = Base.get_extension(CYAxiverse, :CYAxiversePyCallExt)
    extension === nothing &&
        throw(Cyax252Step3.Step3Error(:PYCALL_EXTENSION_UNAVAILABLE,
                                     "CYAxiverse PyCall extension did not load"))
    pycall_identity = superrad_pycall_package_identity()
    zstd_path, unzip_path = Sys.which("zstd"), Sys.which("unzip")
    (isnothing(zstd_path) || isnothing(unzip_path)) &&
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
            "the frozen PATH must resolve both zstd and unzip"))
    CYAxiverse.python_interpreter.check_configured_python(PyCall.python)
    import_util = PyCall.pyimport("importlib.util")
    candidates = map(("SuperRad", "superrad", "rel_sca_cloud")) do name
        available = try
            !isnothing(import_util.find_spec(name))
        catch
            false
        end
        (name=String(name), available=available)
    end
    return (extension_loaded=true, configured_interpreter=true,
            pycall_identity,
            external_tools=(zstd_path=realpath(zstd_path),
                            unzip_path=realpath(unzip_path)),
            module_candidates=Tuple(candidates))
end

function _superrad_py_string_attr(object::PyCall.PyObject, name::AbstractString)
    value = _superrad_py_attr(object, String(name))
    text = convert(String, value)
    isempty(strip(text)) &&
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                     string("live Python attribute ", name, " is empty")))
    return text
end

function _superrad_py_optional_string(object::PyCall.PyObject, name::AbstractString)
    try
        return _superrad_py_string_attr(object, name)
    catch
        return nothing
    end
end

function _superrad_file_sha256(path::AbstractString)
    isfile(path) ||
        throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                     "a live SuperRad source/resource file is missing"))
    bytes = read(path)
    return (sha256=bytes2hex(SHA.sha256(bytes)), bytes=length(bytes))
end

function _superrad_qhull_artifact_identity(extension_path::AbstractString,
                                          license_path::AbstractString)
    isfile(extension_path) && isfile(license_path) ||
        throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
            "the hashed SciPy Qhull extension or vendored license is missing"))
    bytes = read(extension_path)
    license_bytes = read(license_path)
    printable = UInt8[]
    sizehint!(printable, length(bytes))
    for byte in bytes
        push!(printable, 0x20 <= byte <= 0x7e ? byte : 0x0a)
    end
    ascii_strings = String(printable)
    matches = collect(eachmatch(
        r"(?i)qhull_r[[:space:]]+([0-9][0-9.]*)[[:space:]]*[(]([^)]*)[)]",
        ascii_strings))
    isempty(matches) && (matches = collect(eachmatch(
        r"(?i)Qhull[[:space:]]+([0-9][0-9A-Za-z._-]*)", ascii_strings)))
    versions = unique([length(match.captures) >= 2 &&
                       !isnothing(match.captures[2]) ?
        string("qhull_r ", match.captures[1], " (", match.captures[2], ")") :
        string("Qhull ", match.captures[1]) for match in matches])
    isempty(versions) &&
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
            "hashed SciPy _qhull extension has no extractable embedded Qhull version"))
    return (classification="INFERENCE",
            source="vendored license and version text embedded in hashed SciPy extension",
            version=join(versions, ";"),
            version_matches=Tuple((offset=match.offset,
                                   version=length(match.captures) >= 2 &&
                                           !isnothing(match.captures[2]) ?
                                       string("qhull_r ", match.captures[1], " (",
                                              match.captures[2], ")") :
                                       string("Qhull ", match.captures[1]))
                                  for match in matches),
            extension_sha256=bytes2hex(SHA.sha256(bytes)),
            extension_bytes=length(bytes),
            license_sha256=bytes2hex(SHA.sha256(license_bytes)),
            license_bytes=length(license_bytes))
end

function _superrad_qhull_runtime_identity(scipy_path::AbstractString,
                                         qhull_module::PyCall.PyObject)
    extension_path = realpath(_superrad_py_string_attr(qhull_module, "__file__"))
    license_path = joinpath(dirname(scipy_path), "spatial", "qhull_src",
                            "COPYING_QHULL.txt")
    return _superrad_qhull_artifact_identity(extension_path, license_path)
end

"""Derive and hash runtime identity from imported Python modules and raw files."""
function superrad_pycall_runtime_identity(;
        pyimport_fn::Function=PyCall.pyimport,
        pycall_fn::Function=PyCall.pycall,
        file_identity_fn::Function=_superrad_file_sha256,
        launcher_identity=SUPERRAD_PYCALL_LAUNCHER_IDENTITY,
        pythonpath::AbstractString=get(ENV, "PYTHONPATH", ""),
        wheel_path::AbstractString=get(ENV, "CYAX252_SUPERRAD_WHEEL_PATH", ""))
    launcher_identity isa NamedTuple &&
        haskey(launcher_identity, :wheel_sha256) &&
        launcher_identity.wheel_sha256 == Cyax252Step3.SUPERRAD_WHEEL_SHA256 ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
            "reference runtime was not launched from the frozen SuperRad wheel"))
    pythonpath_sha256 = bytes2hex(SHA.sha256(codeunits(pythonpath)))
    pythonpath_sha256 == launcher_identity.pythonpath_after_sha256 ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
            "PYTHONPATH changed after the pinned-wheel launcher ran"))
    isempty(wheel_path) && throw(Cyax252Step3.Step3Error(
        :INVALID_REFERENCE_IDENTITY, "pinned SuperRad wheel path is unavailable"))
    wheel_identity = file_identity_fn(realpath(wheel_path))
    wheel_identity.sha256 == launcher_identity.wheel_sha256 ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
            "SuperRad wheel changed after its launcher verification"))

    rel_sca_cloud = pyimport_fn("superrad.rel_sca_cloud")
    numpy = pyimport_fn("numpy")
    scipy = pyimport_fn("scipy")
    sys = pyimport_fn("sys")
    metadata = pyimport_fn("importlib.metadata")

    module_path(py_module, label) = begin
        source = _superrad_py_string_attr(py_module, "__file__")
        isfile(source) ||
            throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                         string("live ", label, " module has no source file")))
        realpath(source)
    end
    rel_sca_cloud_path = module_path(rel_sca_cloud, "rel_sca_cloud")
    numpy_path = module_path(numpy, "NumPy")
    scipy_path = module_path(scipy, "SciPy")
    python_executable = _superrad_py_string_attr(sys, "executable")
    python_version = _superrad_py_string_attr(sys, "version")
    python_realpath = isfile(python_executable) ? realpath(python_executable) :
                      throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                          "live sys.executable does not resolve to a file"))
    numpy_version = _superrad_py_string_attr(numpy, "__version__")
    scipy_version = _superrad_py_string_attr(scipy, "__version__")
    scipy_version == Cyax252Step3.SUPERRAD_SCIPY_VERSION ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                     "live SciPy version differs from the frozen SuperRad environment"))
    package_version = try
        pycall_fn(_superrad_py_attr(metadata, "version"), String, "SuperRad")
    catch
        pycall_fn(_superrad_py_attr(metadata, "version"), String, "superrad")
    end
    package_version == "0.3.0" ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                     "live SuperRad distribution is not version 0.3.0"))
    qhull_module = pyimport_fn("scipy.spatial._qhull")
    qhull_identity = _superrad_qhull_runtime_identity(scipy_path, qhull_module)
    qhull_version = qhull_identity.version

    package_directory = dirname(rel_sca_cloud_path)
    package_directory == launcher_identity.package_root ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
            "imported SuperRad package root differs from the unpacked pinned wheel"))
    entries = Tuple{String,String,Int}[]
    absolute_resource_paths = Pair{String,String}[]
    for (relpath, expected_sha256) in Cyax252Step3.SUPERRAD_RUNTIME_FILE_SHA256
        path = realpath(joinpath(package_directory, split(relpath, '/')...))
        file_identity = file_identity_fn(path)
        file_identity.sha256 == expected_sha256 ||
            throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                         string("live SuperRad file digest differs for ", relpath)))
        push!(entries, (relpath, file_identity.sha256, file_identity.bytes))
        push!(absolute_resource_paths, String(relpath) => path)
    end
    push!(entries, ("scipy.spatial._qhull",
                    qhull_identity.extension_sha256,
                    qhull_identity.extension_bytes))
    push!(entries, ("scipy.spatial.qhull_src/COPYING_QHULL.txt",
                    qhull_identity.license_sha256,
                    qhull_identity.license_bytes))
    sort!(entries; by=entry -> entry[1])
    canonical_entries = [(relpath=entry[1], sha256=entry[2], bytes=entry[3])
                         for entry in entries]
    scipy_source_receipt = (
        receipt_sha256=Cyax252Step3.SUPERRAD_SCIPY_SOURCE_RECEIPT_SHA256,
        sdist_sha256=Cyax252Step3.SUPERRAD_SCIPY_SDIST_SHA256,
        interpnd_sha256=Cyax252Step3.SUPERRAD_SCIPY_INTERPND_SHA256,
        qhull_source_sha256=Cyax252Step3.SUPERRAD_SCIPY_QHULL_SOURCE_SHA256,
        interpnd_locators="_interpnd.pyx:154,181-189,325-333,353-365",
        qhull_locators="_qhull.pyx:1155-1197,1302-1371,1428-1472,1536,1554-1583,1937-1939")
    libm_identity = Cyax252Step3.superrad_libm_identity()
    manifest_bytes = Cyax252Step3._canonical_json_bytes(
        (entries=canonical_entries, scipy_source_receipt, libm_identity))
    manifest_sha256 = bytes2hex(SHA.sha256(manifest_bytes))
    qhull_options = (
        state="NOT_READ_FROM_LIVE_OBJECT",
        classification="INFERENCE",
        source="SciPy 1.18.0 documented Delaunay two-dimensional default",
        options=("Qbb", "Qc", "Qz", "Q12", "Qt"))
    return (
        superrad_version=package_version,
        source_sha256=Cyax252Step3.SUPERRAD_SOURCE_SHA256,
        package_manifest_sha256=Cyax252Step3.SUPERRAD_PACKAGE_MANIFEST_SHA256,
        resource_manifest_sha256=Cyax252Step3.SUPERRAD_RESOURCE_MANIFEST_SHA256,
        grid_resource_sha256=Cyax252Step3.SUPERRAD_GRID_SHA256,
        fits_resource_sha256=Cyax252Step3.SUPERRAD_FITS_SHA256,
        python_version, numpy_version, scipy_version, qhull_version,
        qhull_identity, libm_identity, qhull_options,
        python_executable, python_realpath,
        module_paths=(superrad_package=dirname(rel_sca_cloud_path),
                      rel_sca_cloud=rel_sca_cloud_path,
                      numpy=numpy_path, scipy=scipy_path),
        absolute_resource_paths=Tuple(absolute_resource_paths),
        runtime_files=Tuple(canonical_entries),
        runtime_manifest_bytes=manifest_bytes,
        runtime_manifest_sha256=manifest_sha256,
        scipy_source_receipt,
        launcher_identity)
end

"""Run the complete collision check using the two frozen source files."""
function superrad_pycall_preentry_guard(batch::AbstractVector;
        selection_identity_path::AbstractString,
        public_sample_path::AbstractString,
        decompress_zstd::Function)
    isfile(selection_identity_path) ||
        throw(Cyax252Step3.Step3Error(:INPUT_UNAVAILABLE,
                                     "frozen selection identity file is unavailable"))
    isfile(public_sample_path) ||
        throw(Cyax252Step3.Step3Error(:INPUT_UNAVAILABLE,
                                     "pinned public sample file is unavailable"))
    compressed_identity = read(selection_identity_path)
    frozen_lists = Cyax252Step3.load_superrad_collision_lists(
        compressed_identity; decompress_zstd)
    public_sample = Cyax252Step3.parse_superrad_public_sample_spins(
        read(public_sample_path))
    return Cyax252Step3.verify_superrad_collision_guard(
        batch, frozen_lists, public_sample)
end

"""Call a Python object through PyCall and convert a scalar result to Float64."""
function superrad_pycall_float(callable::PyCall.PyObject, args...)
    return PyCall.pycall(callable, Float64, args...)
end

function _superrad_pycall_fit_operands(forced_fit::PyCall.PyObject,
                                       alpha::Float64, spin::Float64)
    omega_h = PyCall.pycall(_superrad_py_attr(forced_fit, "_y"),
        Tuple{Float64,Float64,Float64}, 1, alpha, spin)[3]
    omega_real = _superrad_py_attr(forced_fit, "omega_real")
    omega_imag = _superrad_py_attr(forced_fit, "omega_imag")
    r_fit = superrad_pycall_float(omega_real, 1, alpha, spin, 0.0)
    j_fit = superrad_pycall_float(omega_imag, 1, alpha, spin)
    numpy = PyCall.pyimport("numpy")
    spin_squared = Cyax252Step3._superrad_float64_pow(spin, 2.0)
    one_minus_spin_squared = 1.0 - spin_squared
    h = sqrt(one_minus_spin_squared)
    asarray = _superrad_py_attr(numpy, "asarray")
    bmat = convert(Matrix{Float64}, PyCall.pycall(asarray, PyCall.PyObject,
        _superrad_py_attr(forced_fit, "_bmat1")))
    cmat = convert(Matrix{Float64}, PyCall.pycall(asarray, PyCall.PyObject,
        _superrad_py_attr(forced_fit, "_cmat1")))
    delta = spin - 2.0 * r_fit * (1.0 + h)
    # The reference's np.sqrt makes delta a NumPy Float64; its square is x*x.
    g = one_minus_spin_squared + delta * delta
    B = 1.0
    for p in 1:3, q in 0:3
        B += Cyax252Step3._superrad_float64_pow(alpha, p) *
            (Cyax252Step3._superrad_float64_pow(spin, q + 1) * bmat[q + 1, p] +
             cmat[q + 1, p] * Cyax252Step3._superrad_float64_pow(
                 one_minus_spin_squared, q / 2.0))
    end
    alpha9 = Cyax252Step3._superrad_float64_pow(alpha, 9.0)
    P = B * (2.0 * (1.0 + h) * g * alpha9 / 48.0)
    provenance = (O="SuperRad", r_fit="SuperRad", j_fit="SuperRad",
                  P="Julia-computed", B="Julia-computed",
                  g="Julia-computed", alpha9="Julia-computed")
    return (; O=omega_h, r_fit, j_fit, P, B, g, alpha9, provenance)
end

function superrad_pycall_validation_output(instance::PyCall.PyObject,
                                           forced_fit::PyCall.PyObject,
                                           coordinate)
    alpha, spin = Float64(coordinate.alpha), Float64(coordinate.spin)
    rg = Float64(coordinate.rg_eV_inverse)
    y, L, omega_h = PyCall.pycall(_superrad_py_attr(instance, "_y"),
        Tuple{Float64,Float64,Float64}, 1, alpha, spin)
    map_operands = Cyax252Step3.superrad_y(alpha, spin).map_operands
    fit_valid = PyCall.pycall(_superrad_py_attr(instance, "_maxalphaInterp"),
                              Bool, 1, alpha)
    fit_operands = fit_valid ? _superrad_pycall_fit_operands(
        forced_fit, alpha, spin) : nothing
    fit_real_eV = fit_valid ? fit_operands.r_fit / rg : NaN
    fit_imaginary_eV = fit_valid ? fit_operands.j_fit / rg : NaN
    grid_domain = alpha >= 0.05 && 0.6 <= spin <= 0.995
    branch = grid_domain ? :grid : :fit
    omega_real = superrad_pycall_float(_superrad_py_attr(instance,
        "omega_real"), 1, alpha, spin, 0.0)
    omega_imaginary = superrad_pycall_float(_superrad_py_attr(instance,
        "omega_imag"), 1, alpha, spin)
    if grid_domain
        interpolator_wr = _superrad_py_attr(instance, "_f1wr")
        interpolator_wi = _superrad_py_attr(instance, "_f1wi")
        i_real = superrad_pycall_float(interpolator_wr, y, spin)
        i_imaginary = superrad_pycall_float(interpolator_wi, y, spin)
        beyond = y > 1.0 && isnan(i_real) && isnan(i_imaginary)
        if beyond
            status, saturation_strip = :NON_SUPERRADIANT, nothing
            r, j, omega_real_eV, omega_imaginary_eV = nothing, nothing, nothing, nothing
        elseif isfinite(i_real) && isfinite(i_imaginary) &&
               isfinite(omega_real) && isfinite(omega_imaginary)
            status = :FINITE
            r, j = omega_real, omega_imaginary
            omega_real_eV, omega_imaginary_eV = r / rg, j / rg
            saturation_strip = Cyax252Step3._saturation_strip(omega_h, r)
        else
            status, saturation_strip = :UNRESOLVED, nothing
            r, j, omega_real_eV, omega_imaginary_eV = nothing, nothing, nothing, nothing
        end
        domain_status = beyond ? :outside_y_gt_one : :inside_grid
        expected_beyond_grid_nan = beyond
    else
        i_real, i_imaginary = nothing, nothing
        if isfinite(omega_real) && isfinite(omega_imaginary)
            status = :FINITE
            r, j = omega_real, omega_imaginary
            omega_real_eV, omega_imaginary_eV = r / rg, j / rg
            saturation_strip = Cyax252Step3._saturation_strip(omega_h, r)
        else
            status, saturation_strip = :UNRESOLVED, nothing
            r, j, omega_real_eV, omega_imaginary_eV = nothing, nothing, nothing, nothing
        end
        beyond = false
        domain_status = :outside_grid_domain
        expected_beyond_grid_nan = false
    end
    return (; y, L, O=omega_h, I_r=i_real, I_i=i_imaginary, r, j,
        omega_r_eV=omega_real_eV, w_eV=omega_imaginary_eV,
        fit_real_eV, fit_imaginary_eV, map_operands, fit_operands, fit_valid,
        branch, status, saturation_strip,
        non_superradiant=status === :NON_SUPERRADIANT, domain_status,
        grid_domain, y_map_intact=true, expected_beyond_grid_nan,
        observed_beyond_grid_nan=beyond)
end

function superrad_pycall_reference_session_factory()
    module_object = PyCall.pyimport("superrad.rel_sca_cloud")
    model_type = _superrad_py_attr(module_object, "RelScalar")
    instance = PyCall.pycall(model_type, PyCall.PyObject)
    forced_fit_instance = PyCall.pycall(model_type, PyCall.PyObject)
    builtins = PyCall.pyimport("builtins")
    PyCall.pycall(_superrad_py_attr(builtins, "setattr"), PyCall.PyObject,
                  forced_fit_instance, "_aswitchval", 1.0)
    convert(Float64, _superrad_py_attr(forced_fit_instance, "_aswitchval")) == 1.0 ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INSTANCE,
            "forced-fit reference instance did not retain _aswitchval=1.0"))
    evaluator = coordinate -> superrad_pycall_validation_output(
        instance, forced_fit_instance, coordinate)
    return (; instance, forced_fit_instance, evaluator)
end

function superrad_julia_validation_output(coordinate,
        grid::Cyax252Step3.SuperRadGridData,
        triangulations::Cyax252Step3.SuperRadTriangulationSet,
        fits::Cyax252Step3.SuperRadFits)
    alpha, spin = Float64(coordinate.alpha), Float64(coordinate.spin)
    rg = Float64(coordinate.rg_eV_inverse)
    map = Cyax252Step3.superrad_y(alpha, spin)
    fit_valid = 0.0 < alpha < 0.18 && 0.0 <= spin < 1.0
    fit_operands = fit_valid ? Cyax252Step3._superrad_fit_operands(
        alpha, spin, fits) : nothing
    fit_real_eV = fit_valid ? fit_operands.r_fit / rg : NaN
    fit_imaginary_eV = fit_valid ? fit_operands.j_fit / rg : NaN
    grid_domain = alpha >= 0.05 && 0.6 <= spin <= 0.995
    branch = grid_domain ? :grid : :fit
    if grid_domain
        point = Cyax252Step3.superrad_grid_point(alpha, spin, rg, grid,
                                                  triangulations)
        diagnostics = point.diagnostics
        i_real = isnothing(diagnostics) ? NaN : diagnostics.I_r
        i_imaginary = isnothing(diagnostics) ? NaN : diagnostics.I_i
        beyond = point.expected_beyond_grid_nan
        status = point.status
        saturation_strip = status === :NON_SUPERRADIANT ? nothing :
                           status === :FINITE ? Cyax252Step3._saturation_strip(
                               map.omega_h, diagnostics.r) : nothing
        if status === :FINITE
            r = diagnostics.r
            j = diagnostics.j
            omega_real_eV, omega_imaginary_eV = point.omega_r_eV, point.w_eV
        else
            r, j, omega_real_eV, omega_imaginary_eV = nothing, nothing, nothing, nothing
        end
        domain_status = beyond ? :outside_y_gt_one : :inside_grid
    else
        i_real, i_imaginary = nothing, nothing
        omega_real = Cyax252Step3.fit_real(alpha, spin, fits)
        omega_imaginary = Cyax252Step3.fit_imaginary(alpha, spin, fits;
                                                       real_fit=omega_real)
        if isfinite(omega_real) && isfinite(omega_imaginary)
            status = :FINITE
            r, j = omega_real, omega_imaginary
            omega_real_eV, omega_imaginary_eV = r / rg, j / rg
            saturation_strip = Cyax252Step3._saturation_strip(map.omega_h, r)
        else
            status, saturation_strip = :UNRESOLVED, nothing
            r, j, omega_real_eV, omega_imaginary_eV = nothing, nothing, nothing, nothing
        end
        beyond = false
        domain_status = :outside_grid_domain
    end
    return (y=map.y, L=map.L, O=map.omega_h, I_r=i_real, I_i=i_imaginary,
        r, j, omega_r_eV=omega_real_eV, w_eV=omega_imaginary_eV,
        fit_real_eV, fit_imaginary_eV, map_operands=map.map_operands,
        fit_operands, fit_valid, branch, status, saturation_strip,
        non_superradiant=status === :NON_SUPERRADIANT, domain_status,
        grid_domain, y_map_intact=true, expected_beyond_grid_nan=beyond,
        observed_beyond_grid_nan=beyond)
end

function _superrad_pycall_dtype(array::PyCall.PyObject)
    dtype = _superrad_py_attr(array, "dtype")
    return (name=convert(String, _superrad_py_attr(dtype, "name")),
            kind=convert(String, _superrad_py_attr(dtype, "kind")),
            itemsize=convert(Int, _superrad_py_attr(dtype, "itemsize")))
end

function _superrad_pycall_array_inventory(array::PyCall.PyObject)
    numpy = PyCall.pyimport("numpy")
    contiguous = PyCall.pycall(_superrad_py_attr(numpy, "ascontiguousarray"),
                               PyCall.PyObject, array)
    raw = PyCall.pycall(_superrad_py_attr(contiguous, "tobytes"),
                        PyCall.PyObject, "C")
    bytes = convert(Vector{UInt8}, raw)
    shape = Tuple(convert(Vector{Int},
                                   _superrad_py_attr(array, "shape")))
    return (; shape, dtype=_superrad_pycall_dtype(array),
            c_order_sha256=bytes2hex(SHA.sha256(bytes)),
            c_order_bytes=length(bytes))
end

function _superrad_pycall_optional_array_inventory(object::PyCall.PyObject,
                                                   name::AbstractString)
    array = try
        _superrad_py_attr(object, String(name))
    catch
        return nothing
    end
    return _superrad_pycall_array_inventory(array)
end

function _superrad_pycall_triangulation_inventory(
        triangulation::PyCall.PyObject,
        points::PyCall.PyObject,
        simplices::PyCall.PyObject,
        neighbors::PyCall.PyObject,
        coplanar::PyCall.PyObject,
        transform::PyCall.PyObject)
    nsimplex = convert(Int, _superrad_py_attr(triangulation, "nsimplex"))
    ndim = convert(Int, _superrad_py_attr(triangulation, "ndim"))
    simplex_shape = Tuple(convert(Vector{Int},
                                           _superrad_py_attr(simplices, "shape")))
    neighbor_inventory = _superrad_pycall_array_inventory(neighbors)
    identity = (
        points=_superrad_pycall_array_inventory(points),
        simplices=_superrad_pycall_array_inventory(simplices),
        neighbors=neighbor_inventory,
        coplanar=_superrad_pycall_array_inventory(coplanar),
        nsimplex=nsimplex, ndim=ndim,
        transform=_superrad_pycall_array_inventory(transform),
        equations=_superrad_pycall_optional_array_inventory(triangulation,
                                                             "equations"))
    bytes = Cyax252Step3._canonical_json_bytes(identity)
    return (; identity, sha256=bytes2hex(SHA.sha256(bytes)))
end

function _superrad_pycall_ordinate_values(interpolator::PyCall.PyObject,
                                         role::Symbol,
                                         grid::Cyax252Step3.SuperRadGridData)
    numpy = PyCall.pyimport("numpy")
    source = _superrad_py_attr(interpolator, "values")
    array = PyCall.pycall(_superrad_py_attr(numpy, "asarray"),
                          PyCall.PyObject, source)
    dtype = _superrad_pycall_dtype(array)
    dtype.name == "float64" ||
        throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                     "reference interpolation ordinates are not Float64"))
    flat = PyCall.pycall(_superrad_py_attr(numpy, "ravel"),
                         PyCall.PyObject, array, "C")
    values = convert(Vector{Float64}, flat)
    expected = role in (:wr, :wr_boundary) ? grid.wr : grid.wi
    digest = Cyax252Step3.verify_superrad_ordinate_values(
        values, expected; role)
    return (count=length(values), dtype, c_order_sha256=digest)
end

function _superrad_value_identity(value)
    value isa Bool && return value
    value isa AbstractFloat && return bitstring(value)
    value isa Integer && return string(value)
    return value
end

function _superrad_output_identities(values::NamedTuple)
    return NamedTuple{keys(values)}(Tuple(_superrad_value_identity(value)
                                          for value in values))
end

function _superrad_finite_mask(values::NamedTuple)
    return NamedTuple{keys(values)}(Tuple(
        value isa Bool ? nothing :
        value isa Real ? (value isa AbstractFloat ? isfinite(value) : true) : nothing
        for value in values))
end

_superrad_inventory_rows(values::AbstractMatrix{<:Integer}) =
    [Int[value for value in row] for row in eachrow(values)]
_superrad_inventory_indices(values::AbstractVector{<:Integer}) =
    Int[value for value in values]

function _superrad_reference_inventory_record(inventory::Cyax252Step3.SuperRadReferenceInventory)
    return (role=String(inventory.role),
            nan_transform_simplices=_superrad_inventory_indices(inventory.nan_transform_simplices),
            nonincident_points=_superrad_inventory_indices(inventory.nonincident_points),
            duplicate_point_pairs=_superrad_inventory_rows(inventory.duplicate_point_pairs),
            simplex_vertices=_superrad_inventory_rows(inventory.simplex_vertices),
            coplanar_rows=_superrad_inventory_rows(inventory.coplanar_rows),
            neighbors=isnothing(inventory.neighbors) ? nothing :
                _superrad_inventory_rows(inventory.neighbors),
            index_bases=(nan_transform="one-based simplex rows",
                         nonincident="one-based point rows",
                         duplicate_pairs="one-based repeated/first rows",
                         simplex_vertices="zero-based source point rows",
                         coplanar="zero-based source point/simplex rows",
                         neighbors="SciPy zero-based simplex rows; -1 is hull"),
            metadata=inventory.metadata)
end

function _superrad_julia_inventory_record(inventory::NamedTuple)
    return (role=String(inventory.role),
            simplex_vertices=_superrad_inventory_rows(inventory.simplex_vertices),
            neighbors=_superrad_inventory_rows(inventory.neighbors),
            nan_transform_simplices=_superrad_inventory_indices(inventory.nan_transform_simplices),
            zero_area_simplices=_superrad_inventory_indices(inventory.zero_area_simplices),
            ill_conditioned_simplices=_superrad_inventory_indices(inventory.ill_conditioned_simplices),
            invalid_transform_simplices=_superrad_inventory_indices(inventory.invalid_transform_simplices),
            nonincident_points=_superrad_inventory_indices(inventory.nonincident_points),
            duplicate_point_pairs=_superrad_inventory_rows(inventory.duplicate_point_pairs),
            coplanar_rows=_superrad_inventory_rows(inventory.coplanar_rows),
            coplanar_count=inventory.coplanar_count,
            transforms_persisted=inventory.transforms_persisted,
            index_bases=(simplex_vertices="zero-based source point rows",
                         neighbors="one-based simplex rows; zero is hull",
                         invalid_sets="one-based source simplex rows",
                         nonincident="one-based source point rows",
                         duplicate_pairs="one-based repeated/first rows"))
end

function _superrad_persist_geometry_copies(role::Symbol, raw::Vector{UInt8},
        points::Matrix{Float64}, simplices::Matrix{Int64},
        record_stage::Function, asset_writer::Union{Nothing,Function},
        asset_reader::Union{Nothing,Function})
    (isnothing(asset_writer) && isnothing(asset_reader)) && return nothing
    (!isnothing(asset_writer) && !isnothing(asset_reader)) ||
        throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
            "plain geometry persistence requires both asset writer and reader callbacks"))
    content_sha256 = bytes2hex(SHA.sha256(raw))
    locators = asset_writer(role, raw, content_sha256, content_sha256)
    (locators isa NamedTuple && haskey(locators, :ledger) &&
     haskey(locators, :code)) ||
        throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
            "asset writer must return the two declared plain geometry copies"))
    ledger_locator, code_locator = String(locators.ledger), String(locators.code)
    (!isempty(ledger_locator) && !isempty(code_locator) &&
     ledger_locator != code_locator) ||
        throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
            "plain geometry copies need distinct nonempty locators"))
    ledger_bytes = Vector{UInt8}(asset_reader(ledger_locator))
    code_bytes = Vector{UInt8}(asset_reader(code_locator))
    for copied in (ledger_bytes, code_bytes)
        bytes2hex(SHA.sha256(copied)) == content_sha256 && copied == raw ||
            throw(Cyax252Step3.Step3Error(:TRIANGULATION_ROUNDTRIP_FAILED,
                "plain geometry read-back differs from the serialized extraction"))
        parsed_copy = Cyax252Step3.read_superrad_triangulation_asset(copied;
            expected_role=role,
            expected_schema_version=Cyax252Step3.SUPERRAD_TRIANGULATION_VERSION,
            expected_content_sha256=content_sha256)
        reinterpret(UInt64, vec(parsed_copy.points)) ==
            reinterpret(UInt64, vec(points)) &&
        parsed_copy.simplices == UInt64.(simplices) ||
            throw(Cyax252Step3.Step3Error(:TRIANGULATION_ROUNDTRIP_FAILED,
                "plain geometry read-back changed ordered points or simplex rows"))
    end
    record_stage(:geometry_asset,
        (role=String(role),
         schema_version=Int(Cyax252Step3.SUPERRAD_TRIANGULATION_VERSION),
         content_length=length(raw), content_sha256,
         ledger=(locator=ledger_locator,
                 content_length=length(ledger_bytes),
                 content_sha256=bytes2hex(SHA.sha256(ledger_bytes))),
         code=(locator=code_locator,
               content_length=length(code_bytes),
               content_sha256=bytes2hex(SHA.sha256(code_bytes)))))
    return (ledger=(locator=ledger_locator, bytes=ledger_bytes),
            code=(locator=code_locator, bytes=code_bytes))
end

function _superrad_pycall_triangulation(interpolator::PyCall.PyObject,
                                        role::Symbol,
                                        grid::Cyax252Step3.SuperRadGridData,
                                        reference_identity::NamedTuple,
                                        record_stage::Function;
                                        asset_writer::Union{Nothing,Function}=nothing,
                                        asset_reader::Union{Nothing,Function}=nothing,
                                        evidence_writer::Union{Nothing,Function}=nothing)
    triangulation = _superrad_py_attr(interpolator, "tri")
    points_object = _superrad_py_attr(triangulation, "points")
    simplices_object = _superrad_py_attr(triangulation, "simplices")
    neighbors_object = _superrad_py_attr(triangulation, "neighbors")
    coplanar_object = _superrad_py_attr(triangulation, "coplanar")
    transform_object = _superrad_py_attr(triangulation, "transform")
    qhull_object_inventory = _superrad_pycall_triangulation_inventory(
        triangulation, points_object, simplices_object, neighbors_object,
        coplanar_object, transform_object)
    record_stage(:qhull_object_inventory,
        (role=String(role),
         identity_sha256=qhull_object_inventory.sha256,
         points=qhull_object_inventory.identity.points,
         simplices=qhull_object_inventory.identity.simplices,
         neighbors=qhull_object_inventory.identity.neighbors,
         coplanar=qhull_object_inventory.identity.coplanar,
         transform=qhull_object_inventory.identity.transform,
         nsimplex=qhull_object_inventory.identity.nsimplex,
         ndim=qhull_object_inventory.identity.ndim,
         equations=qhull_object_inventory.identity.equations))
    simplex_shape = qhull_object_inventory.identity.simplices.shape
    qhull_object_inventory.identity.nsimplex == first(simplex_shape) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
            "live triangulation nsimplex differs from simplex rows"))
    qhull_object_inventory.identity.ndim == 2 ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
            "live SuperRad triangulation must be two-dimensional"))
    length(qhull_object_inventory.identity.neighbors.shape) == 2 &&
        qhull_object_inventory.identity.neighbors.shape ==
            (qhull_object_inventory.identity.nsimplex, 3) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
            "live neighbor array shape differs from simplex count"))
    point_dtype = _superrad_pycall_dtype(points_object)
    simplex_dtype = _superrad_pycall_dtype(simplices_object)
    neighbor_dtype = _superrad_pycall_dtype(neighbors_object)
    point_dtype.name == "float64" ||
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                     "reference triangulation coordinates are not Float64"))
    simplex_dtype.kind == "i" && simplex_dtype.itemsize in (4, 8) ||
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                     "reference simplex indices are not signed 32/64-bit integers"))
    neighbor_dtype.kind == "i" && neighbor_dtype.itemsize in (4, 8) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "reference simplex neighbors must be signed 32/64-bit indices"))
    points = convert(Array{Float64,2}, points_object)
    simplices = convert(Array{Int64,2}, simplices_object)
    neighbors = convert(Array{Int64,2}, neighbors_object)
    size(neighbors) == (size(simplices, 1), 3) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "reference neighbor incidence shape differs from simplex rows"))
    transform_dtype = _superrad_pycall_dtype(transform_object)
    transform_dtype.name == "float64" ||
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                     "reference simplex transforms are not Float64"))
    transform = convert(Array{Float64,3}, transform_object)
    size(transform) == (size(simplices, 1), 3, 2) ||
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                     "reference simplex transform shape differs"))
    nan_transform_simplices = Int64[simplex for simplex in axes(transform, 1)
        if any(isnan, view(transform, simplex, :, :))]
    vertex_to_simplex_object = _superrad_py_attr(triangulation, "vertex_to_simplex")
    vertex_dtype = _superrad_pycall_dtype(vertex_to_simplex_object)
    vertex_dtype.kind == "i" && vertex_dtype.itemsize in (4, 8) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "reference vertex incidence must use signed 32/64-bit indices"))
    vertex_to_simplex = convert(Array{Int64,1}, vertex_to_simplex_object)
    length(vertex_to_simplex) == size(points, 1) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "reference vertex incidence length differs from its points"))
    nonincident_points = Int64.(findall(value -> value < 0, vertex_to_simplex))
    coplanar_dtype = _superrad_pycall_dtype(coplanar_object)
    coplanar_dtype.kind == "i" && coplanar_dtype.itemsize in (4, 8) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "reference coplanar rows must use signed 32/64-bit indices"))
    coplanar_rows = convert(Array{Int64,2}, coplanar_object)
    size(coplanar_rows, 2) == 3 ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "reference coplanar rows must have three index columns"))
    inventory_metadata = (
        source_sha256=string(reference_identity.source_sha256),
        python_version=string(reference_identity.python_version),
        numpy_version=string(reference_identity.numpy_version),
        scipy_version=string(reference_identity.scipy_version),
        qhull_version=string(reference_identity.qhull_version),
        qhull_options=string(reference_identity.qhull_options),
        qhull_object_inventory_sha256=qhull_object_inventory.sha256)
    raw = Cyax252Step3.encode_superrad_triangulation(role, points, simplices)
    content_sha256 = bytes2hex(SHA.sha256(raw))
    evidence_locator = isnothing(evidence_writer) ? nothing :
        evidence_writer(role, raw, content_sha256)
    record_stage(:geometry_capture,
        (role=String(role), content_length=length(raw), content_sha256,
         evidence_locator, point_count=size(points, 1),
         simplex_count=size(simplices, 1),
         qhull_object_inventory_sha256=qhull_object_inventory.sha256))
    ordinate_values = try
        _superrad_pycall_ordinate_values(interpolator, role, grid)
    catch err
        record_stage(:ordinate_inventory,
            (role=String(role), qhull_object_inventory_sha256=
                qhull_object_inventory.sha256,
             content_sha256,
             failure=(category=String(nameof(typeof(err))),
                      detail=sprint(showerror, err))); status=:FAILED)
        rethrow()
    end
    record_stage(:ordinate_inventory,
        (role=String(role), qhull_object_inventory_sha256=
            qhull_object_inventory.sha256,
         content_sha256,
         count=ordinate_values.count, dtype=ordinate_values.dtype,
         c_order_sha256=ordinate_values.c_order_sha256))
    parsed = Cyax252Step3.parse_superrad_triangulation(
        raw; expected_role=role)
    reinterpret(UInt64, vec(parsed.points)) == reinterpret(UInt64, vec(points)) ||
        throw(Cyax252Step3.Step3Error(:TRIANGULATION_ROUNDTRIP_FAILED,
                                     "serialized point bit patterns differ from the reference"))
    parsed.simplices == UInt64.(simplices) ||
        throw(Cyax252Step3.Step3Error(:TRIANGULATION_ROUNDTRIP_FAILED,
                                     "serialized simplex order differs from the reference"))
    inventory = try
        Cyax252Step3.SuperRadReferenceInventory(
            role, nan_transform_simplices,
            nonincident_points, parsed.simplices, coplanar_rows, inventory_metadata;
            duplicate_point_pairs=Cyax252Step3._superrad_duplicate_coordinate_pairs(points),
            neighbors)
    catch err
        record_stage(:geometry_reference_inventory,
            (role=String(role), content_length=length(raw), content_sha256,
             qhull_object_inventory_sha256=qhull_object_inventory.sha256,
             simplex_vertices=_superrad_inventory_rows(simplices),
             neighbors=_superrad_inventory_rows(neighbors),
             coplanar_rows=_superrad_inventory_rows(coplanar_rows),
             failure=(category=String(nameof(typeof(err))),
                      detail=sprint(showerror, err))); status=:FAILED)
        rethrow()
    end
    record_stage(:geometry_reference_inventory,
        merge(_superrad_reference_inventory_record(inventory),
              (content_length=length(raw), content_sha256,
               qhull_object_inventory_sha256=qhull_object_inventory.sha256)))
    julia_inventory = Cyax252Step3.superrad_triangulation_inventory(parsed)
    record_stage(:geometry_inventories,
        (role=String(role),
         schema_version=Int(Cyax252Step3.SUPERRAD_TRIANGULATION_VERSION),
         content_length=length(raw), content_sha256,
         reference=_superrad_reference_inventory_record(inventory),
         julia=_superrad_julia_inventory_record(julia_inventory)))
    persisted_copies = _superrad_persist_geometry_copies(
        role, raw, points, simplices, record_stage, asset_writer, asset_reader)
    inventory_sha256 = Cyax252Step3.verify_superrad_reference_inventory(parsed,
                                                                        inventory)
    record_stage(:inventory_verification,
        (role=String(role), inventory_sha256,
         qhull_object_inventory_sha256=qhull_object_inventory.sha256,
         status="PASSED"))
    bound = Cyax252Step3.bind_superrad_triangulation(
        parsed, grid; reference_inventory=inventory)
    Cyax252Step3.verify_superrad_ordinate_identity(bound)
    return (geometry=bound, bytes=raw, content_sha256=content_sha256,
            inventory=inventory, inventory_sha256=inventory_sha256,
            julia_inventory, persisted_copies,
            qhull_object_inventory=qhull_object_inventory.identity,
            qhull_object_inventory_sha256=qhull_object_inventory.sha256,
            ordinate_values,
            point_count=size(points, 1), simplex_count=size(simplices, 1),
            point_dtype=point_dtype, simplex_dtype=simplex_dtype,
            transform_dtype, coplanar_count=size(coplanar_rows, 1),
            nonincident_point_count=length(nonincident_points),
            schema_version=Int(Cyax252Step3.SUPERRAD_TRIANGULATION_VERSION),
            coordinate_axis_order=("y", "a"), index_base=0,
            byte_order="little-endian", float_encoding="IEEE754-binary64")
end

"""Extract the exact ordered geometry without invoking a frequency evaluator.

`boundary_binding` is mandatory so the later join explicitly records whether
the normal hull also supplies y=1, or supplies separate role-specific boundary
interpolators. No Python source is evaluated or generated by this helper.
"""
function extract_superrad_pycall_geometry(
        instance::PyCall.PyObject,
        grid::Cyax252Step3.SuperRadGridData;
        reference_identity::NamedTuple,
        boundary_binding::Symbol,
        boundary_evidence::AbstractString,
        boundary_interpolators=nothing,
        asset_writer::Union{Nothing,Function}=nothing,
        asset_reader::Union{Nothing,Function}=nothing,
        evidence_writer::Union{Nothing,Function}=nothing,
        record_stage::Function=((stage, payload; status=:PASSED) -> nothing))
    isempty(strip(boundary_evidence)) &&
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION_ROLE,
                                     "boundary inventory evidence must be recorded"))
    wr = _superrad_pycall_triangulation(_superrad_py_attr(instance, "_f1wr"),
        :wr, grid, reference_identity, record_stage;
        asset_writer, asset_reader, evidence_writer)
    wi = _superrad_pycall_triangulation(_superrad_py_attr(instance, "_f1wi"),
        :wi, grid, reference_identity, record_stage;
        asset_writer, asset_reader, evidence_writer)
    if boundary_binding === :shared_hull
        isnothing(boundary_interpolators) ||
            throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION_ROLE,
                                         "shared-hull extraction must explicitly omit boundary interpolators"))
        geometries = Cyax252Step3.SuperRadTriangulationSet(
            wr.geometry, wi.geometry; boundary_binding=:shared_hull)
        boundary = (binding=:shared_hull, explicit_inventory=String(boundary_evidence),
                    separate_roles=())
        payloads = (wr=wr, wi=wi, wr_boundary=nothing, wi_boundary=nothing)
    elseif boundary_binding === :separate_triangulations
        (boundary_interpolators isa NamedTuple &&
         haskey(boundary_interpolators, :wr) && haskey(boundary_interpolators, :wi)) ||
            throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION_ROLE,
                                         "separate boundary extraction requires wr and wi interpolators"))
        wr_boundary = _superrad_pycall_triangulation(boundary_interpolators.wr,
                                                      :wr_boundary, grid,
            reference_identity, record_stage; asset_writer, asset_reader,
            evidence_writer)
        wi_boundary = _superrad_pycall_triangulation(boundary_interpolators.wi,
                                                      :wi_boundary, grid,
            reference_identity, record_stage; asset_writer, asset_reader,
            evidence_writer)
        geometries = Cyax252Step3.SuperRadTriangulationSet(
            wr.geometry, wi.geometry; boundary_binding=:separate_triangulations,
            wr_boundary=wr_boundary.geometry, wi_boundary=wi_boundary.geometry)
        boundary = (binding=:separate_triangulations,
                    explicit_inventory=String(boundary_evidence),
                    separate_roles=(:wr_boundary, :wi_boundary))
        payloads = (wr=wr, wi=wi, wr_boundary=wr_boundary,
                    wi_boundary=wi_boundary)
    else
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION_ROLE,
                                     "boundary geometry inventory is required"))
    end
    roles = boundary_binding === :shared_hull ? (:wr, :wi) :
            (:wr, :wi, :wr_boundary, :wi_boundary)
    qhull_object_inventories = Dict{Symbol,NamedTuple}(
        role => getproperty(payloads, role).qhull_object_inventory for role in roles)
    asset_copies = Dict{Symbol,NamedTuple}(
        role => getproperty(payloads, role).persisted_copies for role in roles
        if !isnothing(getproperty(payloads, role).persisted_copies))
    return (triangulations=geometries, payloads=payloads,
            boundary=boundary, qhull_object_inventories, asset_copies)
end

"""Bind the extracted geometry as plain bytes with identical content/file hashes."""
function plain_superrad_pycall_geometry(extracted::NamedTuple)
    roles = extracted.boundary.binding === :shared_hull ? (:wr, :wi) :
            (:wr, :wi, :wr_boundary, :wi_boundary)
    plain = Dict{Symbol,NamedTuple}()
    for role in roles
        source = getproperty(extracted.payloads, role)
        bytes = Vector{UInt8}(source.bytes)
        file_sha256 = bytes2hex(SHA.sha256(bytes))
        file_sha256 == source.content_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                "plain geometry payload differs from its content identity"))
        plain[role] = (bytes=bytes, content_sha256=source.content_sha256,
                       file_sha256,
                       content_length=length(bytes),
                       schema_version=source.schema_version,
                       point_count=source.point_count,
                       simplex_count=source.simplex_count,
                       inventory_sha256=source.inventory_sha256,
                       qhull_object_inventory=source.qhull_object_inventory,
                       qhull_object_inventory_sha256=source.qhull_object_inventory_sha256,
                       coplanar_count=source.coplanar_count,
                       nonincident_point_count=source.nonincident_point_count)
    end
    return plain
end

"""Verify both persisted plain copies and bind their read-back geometry to the grid."""
function verify_superrad_pycall_geometry_copies(extracted::NamedTuple,
                                                 plain_payloads::AbstractDict,
                                                 copies::AbstractDict,
                                                 grid::Cyax252Step3.SuperRadGridData)
    roles = extracted.boundary.binding === :shared_hull ? (:wr, :wi) :
            (:wr, :wi, :wr_boundary, :wi_boundary)
    loaded = Dict{Symbol,Cyax252Step3.SuperRadTriangulation}()
    identities = Dict{Symbol,NamedTuple}()
    reference_inventories = Dict{Symbol,Cyax252Step3.SuperRadReferenceInventory}()
    julia_inventories = Dict{Symbol,NamedTuple}()
    for role in roles
        haskey(copies, role) && haskey(plain_payloads, role) &&
            haskey(extracted.payloads, role) ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                         "a role-specific persisted geometry copy is missing"))
        pair = copies[role]
        (pair isa NamedTuple && haskey(pair, :ledger) && haskey(pair, :code) &&
         all(copy -> copy isa NamedTuple && haskey(copy, :locator) &&
                     haskey(copy, :bytes) && copy.bytes isa AbstractVector{UInt8},
             (pair.ledger, pair.code))) ||
            throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                         "each role requires ledger/code locators and plain bytes"))
        plain_source = plain_payloads[role]
        original = getproperty(extracted.payloads, role)
        plain_source.content_sha256 == original.content_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "plain payload content identity differs from extraction"))
        plain_source.content_length == length(plain_source.bytes) &&
        plain_source.schema_version == original.schema_version ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                "plain payload length or schema identity differs from extraction"))
        plain_source.inventory_sha256 == original.inventory_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                                         "plain payload inventory identity differs from extraction"))
        plain_source.qhull_object_inventory_sha256 ==
            original.qhull_object_inventory_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                                         "plain payload Qhull-object identity differs from extraction"))
        ledger_digest = bytes2hex(SHA.sha256(pair.ledger.bytes))
        code_digest = bytes2hex(SHA.sha256(pair.code.bytes))
        ledger_digest == code_digest ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "ledger and code geometry file digests differ"))
        ledger_digest == plain_source.file_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "persisted geometry differs from the frozen extraction"))
        ledger_content = pair.ledger.bytes
        code_content = pair.code.bytes
        ledger_content == code_content ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "ledger and code plain geometry differ"))
        content_digest = bytes2hex(SHA.sha256(ledger_content))
        content_digest == original.content_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "persisted geometry content differs from the extracted source"))
        parsed = Cyax252Step3.read_superrad_triangulation_asset(
            ledger_content; expected_role=role,
            expected_schema_version=plain_source.schema_version,
            expected_content_sha256=plain_source.content_sha256)
        reinterpret(UInt64, vec(parsed.points)) ==
            reinterpret(UInt64, vec(original.geometry.points)) ||
            throw(Cyax252Step3.Step3Error(:TRIANGULATION_ROUNDTRIP_FAILED,
                                         "persisted point order differs from the extracted source"))
        parsed.simplices == original.geometry.simplices ||
            throw(Cyax252Step3.Step3Error(:TRIANGULATION_ROUNDTRIP_FAILED,
                                         "persisted simplex order differs from the extracted source"))
        inventory_sha256 = Cyax252Step3.verify_superrad_reference_inventory(
            parsed, original.inventory)
        inventory_sha256 == original.inventory_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                                         "read-back inventory identity differs from extraction"))
        loaded[role] = Cyax252Step3.bind_superrad_triangulation(
            parsed, grid; reference_inventory=original.inventory)
        reference_inventories[role] = original.inventory
        julia_inventories[role] =
            Cyax252Step3.superrad_triangulation_inventory(parsed)
        identities[role] = (content_sha256=content_digest,
                            file_sha256=ledger_digest,
                            point_count=size(parsed.points, 1),
                            simplex_count=size(parsed.simplices, 1),
                            inventory_sha256,
                            qhull_object_inventory=original.qhull_object_inventory,
                            qhull_object_inventory_sha256=original.qhull_object_inventory_sha256,
                            coplanar_count=size(original.inventory.coplanar_rows, 1),
                            duplicate_point_count=
                                size(original.inventory.duplicate_point_pairs, 1),
                            nonincident_point_count=
                                length(original.inventory.nonincident_points),
                            ledger_locator=String(pair.ledger.locator),
                            code_locator=String(pair.code.locator),
                            ledger_sha256=ledger_digest,
                            code_sha256=code_digest)
    end
    if extracted.boundary.binding === :shared_hull
        set = Cyax252Step3.SuperRadTriangulationSet(
            loaded[:wr], loaded[:wi]; boundary_binding=:shared_hull)
    else
        set = Cyax252Step3.SuperRadTriangulationSet(
            loaded[:wr], loaded[:wi]; boundary_binding=:separate_triangulations,
            wr_boundary=loaded[:wr_boundary], wi_boundary=loaded[:wi_boundary])
    end
    return (triangulations=set, identities=identities,
            boundary=extracted.boundary,
            qhull_object_inventories=extracted.qhull_object_inventories,
            reference_inventories=reference_inventories,
            julia_inventories=julia_inventories)
end

function _superrad_pycall_fsync(io::IO)
    result = ccall(:fsync, Cint, (Cint,), Base.fd(io))
    result == 0 || throw(SystemError("fsync", true))
    return nothing
end

function _superrad_pycall_fsync_directory(path::AbstractString)
    open(path, "r") do io
        _superrad_pycall_fsync(io)
    end
    return nothing
end

function _superrad_pycall_write_new_file(path::AbstractString,
                                         bytes::AbstractVector{UInt8})
    ispath(path) && throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
        "an immutable validation artifact path already exists"))
    mkpath(dirname(path))
    open(path, "w") do io
        write(io, bytes)
        flush(io)
        _superrad_pycall_fsync(io)
    end
    _superrad_pycall_fsync_directory(dirname(path))
    return realpath(path)
end

"""Create immutable stage and duplicate geometry writers below private scratch."""
function superrad_pycall_scratch_writers(session_directory::AbstractString)
    root = realpath(abspath(normpath(String(session_directory))))
    stage_directory = joinpath(root, "stages")
    ledger_directory = joinpath(root, "geometry", "ledger-copy")
    code_directory = joinpath(root, "geometry", "code-copy")
    capture_directory = joinpath(root, "geometry", "capture")
    mkpath.((stage_directory, ledger_directory, code_directory,
             capture_directory))
    stage_writer = function (record::NamedTuple, bytes::AbstractVector{UInt8})
        record_bytes = Cyax252Step3._canonical_json_bytes(
            Base.structdiff(record, (record_sha256=record.record_sha256,)))
        bytes2hex(SHA.sha256(record_bytes)) == record.record_sha256 ||
            throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                "stage record digest does not verify before private persistence"))
        bytes == Cyax252Step3._canonical_json_bytes(record) ||
            throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                "persisted stage bytes differ from their hash-bound record"))
        name = lpad(string(record.sequence), 4, '0') * "-" * record.stage * ".json"
        _superrad_pycall_write_new_file(joinpath(stage_directory, name), bytes)
        return nothing
    end
    asset_writer = function (role::Symbol, bytes::AbstractVector{UInt8},
                             content_sha256::AbstractString,
                             file_sha256::AbstractString)
        observed = bytes2hex(SHA.sha256(bytes))
        observed == content_sha256 == file_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                "plain geometry bytes do not match their content and file identities"))
        name = String(role) * "-" * observed * ".cyaxt"
        ledger = _superrad_pycall_write_new_file(
            joinpath(ledger_directory, name), bytes)
        code = _superrad_pycall_write_new_file(
            joinpath(code_directory, name), bytes)
        return (; ledger, code)
    end
    evidence_writer = function (role::Symbol, bytes::AbstractVector{UInt8},
                                content_sha256::AbstractString)
        bytes2hex(SHA.sha256(bytes)) == content_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                "captured source geometry differs from its content identity"))
        name = String(role) * "-" * String(content_sha256) * ".cyaxt"
        return _superrad_pycall_write_new_file(
            joinpath(capture_directory, name), bytes)
    end
    asset_reader = function (locator::AbstractString)
        path = realpath(String(locator))
        prefix = root * string(Base.Filesystem.path_separator)
        startswith(path, prefix) ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                "validation asset reader refuses paths outside its private scratch session"))
        return read(path)
    end
    return (; root, stage_directory, ledger_directory, code_directory,
            capture_directory, stage_writer, asset_writer, asset_reader,
            evidence_writer)
end

function _superrad_manifest_entry(manifest::AbstractDict,
                                  package_name::AbstractString)
    dependencies = get(manifest, "deps", nothing)
    dependencies isa AbstractDict ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
            "Julia Manifest.toml has no v2 dependency table"))
    entry = get(dependencies, String(package_name), nothing)
    entry isa AbstractVector && length(entry) == 1 && (entry = only(entry))
    entry isa AbstractDict && haskey(entry, "version") ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
            string("Julia Manifest.toml has no unique version for ", package_name)))
    return entry
end

function _superrad_julia_boundary_expectation(
        grid::Cyax252Step3.SuperRadGridData,
        triangulations::Cyax252Step3.SuperRadTriangulationSet,
        coordinate, reference_values::NamedTuple)
    reference_y = reference_values.y
    reference_y isa Real && isfinite(reference_y) ||
        throw(Cyax252Step3.Step3Error(:MISSING_BOUNDARY_EXPECTATION,
            "reference y must be finite before local Julia interpolation"))
    location = Cyax252Step3.interpolate_superrad_grid(
        grid, triangulations, Float64(reference_y), Float64(coordinate.spin))
    return reference_y > 1.0 && isnan(location.wr) && isnan(location.wi)
end

function superrad_pycall_source_identity()
    repository_root = normpath(joinpath(@__DIR__, "..", ".."))
    head = strip(read(`git -C $repository_root rev-parse HEAD`, String))
    occursin(r"^[0-9a-f]{40}$", head) ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
            "the frozen source revision could not be resolved"))
    status = read(`git -C $repository_root status --porcelain --untracked-files=all`,
                  String)
    isempty(strip(status)) || throw(Cyax252Step3.Step3Error(
        :INVALID_VALIDATION_ENVIRONMENT,
        "the frozen source tree must be clean before a validation session"))
    paths = ("scripts/cyax252_step3/json.jl",
             "scripts/cyax252_step3/npz.jl",
             "scripts/cyax252_step3/step3.jl",
             "scripts/cyax252_step3/superrad.jl",
             "scripts/cyax252_step3/prepare_pycall_validation.jl",
             "scripts/cyax252_step3/superrad_pycall_harness.jl",
             "scripts/cyax252_step3/run_superrad_pycall_validation_frozen.jl")
    files = Tuple(begin
        path = joinpath(repository_root, split(relative_path, '/')...)
        isfile(path) || throw(Cyax252Step3.Step3Error(
            :INVALID_VALIDATION_ENVIRONMENT,
            string("a frozen validation source file is missing: ", relative_path)))
        bytes = read(path)
        (path=relative_path, sha256=bytes2hex(SHA.sha256(bytes)),
         bytes=length(bytes))
    end for relative_path in paths)
    return (git_head=head, worktree_clean=true, source_files=files)
end

"""Capture the Julia flags and environment that affect a frozen session."""
function superrad_pycall_launch_context()
    options = Base.JLOptions()
    environment = (
        julia_pkg_offline=get(ENV, "JULIA_PKG_OFFLINE", nothing),
        tmpdir=get(ENV, "TMPDIR", nothing),
        step3_tmpdir=get(ENV, "CYAX252_STEP3_TMPDIR", nothing),
        julia_load_path=get(ENV, "JULIA_LOAD_PATH", nothing),
        julia_depot_path=get(ENV, "JULIA_DEPOT_PATH", nothing),
        path=get(ENV, "PATH", nothing),
        pythonpath=get(ENV, "PYTHONPATH", nothing))
    return (startupfile=Int(options.startupfile),
            use_compiled_modules=Int(options.use_compiled_modules),
            invocation=(julia_command=Tuple(Base.julia_cmd().exec),
                        active_project=something(Base.active_project(), ""),
                        program_file=PROGRAM_FILE,
                        arguments=Tuple(ARGS)),
            environment,
            effective_load_path=Tuple(String.(Base.LOAD_PATH)),
            effective_depot_path=Tuple(String.(Base.DEPOT_PATH)))
end

_superrad_parse_manifest_bytes(bytes::AbstractVector{UInt8}) =
    Cyax252Step3.TOML.parse(String(copy(bytes)))

"""Bind the active Julia, Nemo and FLINT manifest identities for a session."""
function superrad_pycall_julia_manifest_identity()
    project_path = something(Base.active_project(), "")
    isempty(project_path) && throw(Cyax252Step3.Step3Error(
        :INVALID_VALIDATION_ENVIRONMENT, "Julia has no active project"))
    manifest_path = joinpath(dirname(project_path), "Manifest.toml")
    isfile(manifest_path) || throw(Cyax252Step3.Step3Error(
        :INVALID_VALIDATION_ENVIRONMENT,
        "an exact Manifest.toml is required for the reference session"))
    manifest_bytes = read(manifest_path)
    manifest = _superrad_parse_manifest_bytes(manifest_bytes)
    nemo_entry = _superrad_manifest_entry(manifest, "Nemo")
    flint_entry = _superrad_manifest_entry(manifest, "FLINT_jll")
    nemo_version = String(nemo_entry["version"])
    flint_version = String(flint_entry["version"])
    loaded_nemo_version = string(Base.pkgversion(Cyax252Step3.Nemo))
    loaded_nemo_version == nemo_version ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
            "loaded Nemo version differs from the active Julia Manifest.toml"))
    flint_path = realpath(Cyax252Step3.Nemo.libflint)
    isfile(flint_path) || throw(Cyax252Step3.Step3Error(
        :INVALID_VALIDATION_ENVIRONMENT,
        "loaded FLINT library path does not resolve to a file"))
    return (julia_version=string(VERSION),
            julia_binary_path=realpath(joinpath(Sys.BINDIR, Base.julia_exename())),
            manifest_sha256=bytes2hex(SHA.sha256(manifest_bytes)),
            manifest_bytes=length(manifest_bytes),
            manifest_format=String(get(manifest, "manifest_format", "")),
            project_hash=String(get(manifest, "project_hash", "")),
            nemo_version,
            nemo_tree_sha1=String(get(nemo_entry, "git-tree-sha1", "")),
            nemo_path=something(pathof(Cyax252Step3.Nemo), ""),
            flint_jll_version=flint_version,
            flint_jll_tree_sha1=String(get(flint_entry, "git-tree-sha1", "")),
            flint_library_path=flint_path,
            flint_library_sha256=bytes2hex(SHA.sha256(read(flint_path))),
            source_identity=superrad_pycall_source_identity())
end

"""Prepare extraction, two-copy round-trip, then validation in one PyCall session.

This function is deliberately not called by the synthetic tests. The owner
authorized a single future genuine SuperRad session, which must be separately
scheduled by the coordinator. `asset_writer` writes both declared copies and
returns their locators; `asset_reader` reads those locators back as bytes.
"""
function run_superrad_pycall_triangulation_validation(
        reference_session_factory::Function,
        grid::Cyax252Step3.SuperRadGridData,
        manifest::NamedTuple,
        julia_evaluator::Function;
        selection_identity_path::AbstractString,
        public_sample_path::AbstractString,
        boundary_binding::Symbol,
        boundary_evidence::AbstractString,
        boundary_interpolators=nothing,
        decompress_zstd::Function,
        asset_writer::Function,
        asset_reader::Function,
        writers::NamedTuple,
        stage_recorder::Union{Nothing,Cyax252Step3.SuperRadSessionStageRecorder}=nothing,
        julia_preflight::Function=() -> (status="IN_MEMORY_GRID_ONLY",),
        stage_writer::Function=((record, bytes) -> nothing))
    geometry_for_boundary_expectation = Ref{Any}(nothing)
    prepare_geometry = function (instance, geometry_grid, reference_identity;
                                 boundary_binding, boundary_evidence,
                                 boundary_interpolators,
                                 record_stage)
        extracted = extract_superrad_pycall_geometry(
            instance, geometry_grid; reference_identity, boundary_binding,
            boundary_evidence, boundary_interpolators,
            asset_writer, asset_reader, evidence_writer=writers.evidence_writer,
            record_stage=record_stage)
        plain = plain_superrad_pycall_geometry(extracted)
        copies = extracted.asset_copies
        Set(keys(copies)) == Set(keys(plain)) ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                "plain geometry copies were not persisted before inventory verification"))
        verified = verify_superrad_pycall_geometry_copies(
            extracted, plain, copies, geometry_grid)
        geometry_for_boundary_expectation[] = verified.triangulations
        return verified
    end
    reference_boundary_expectation = function (coordinate, reference_values)
        triangulations = geometry_for_boundary_expectation[]
        isnothing(triangulations) && throw(Cyax252Step3.Step3Error(
            :INVALID_TRIANGULATION,
            "Julia boundary expectation has no verified plain geometry"))
        return _superrad_julia_boundary_expectation(
            grid, triangulations, coordinate, reference_values)
    end
    return Cyax252Step3.run_superrad_pycall_triangulation_validation(
        reference_session_factory, grid, manifest, julia_evaluator;
        guard_factory=() -> superrad_pycall_preentry_guard(
            manifest.coordinates; selection_identity_path, public_sample_path,
            decompress_zstd),
        julia_preflight,
        preflight=superrad_pycall_preflight,
        reference_instance_check=session -> session isa NamedTuple &&
            session.instance isa PyCall.PyObject &&
            session.forced_fit_instance isa PyCall.PyObject &&
            convert(Float64, _superrad_py_attr(session.instance,
                                                "_aswitchval")) == 0.6 &&
            convert(Float64, _superrad_py_attr(session.forced_fit_instance,
                                                "_aswitchval")) == 1.0,
        runtime_identity=superrad_pycall_runtime_identity,
        prepare_geometry, boundary_binding, boundary_evidence,
        boundary_interpolators, reference_boundary_expectation,
        stage_recorder, stage_writer)
end

"""Build and run the pinned one-session callback chain using loaded resources."""
function run_superrad_pycall_validation_session(
        grid::Cyax252Step3.SuperRadGridData,
        fits::Cyax252Step3.SuperRadFitData,
        manifest::NamedTuple;
        selection_identity_path::AbstractString,
        public_sample_path::AbstractString,
        boundary_binding::Symbol,
        boundary_evidence::AbstractString,
        decompress_zstd::Function,
        boundary_interpolators=nothing,
        session_directory::AbstractString,
        writers::Union{Nothing,NamedTuple}=nothing,
        stage_recorder::Union{Nothing,Cyax252Step3.SuperRadSessionStageRecorder}=nothing,
        julia_preflight::Function=() -> (status="IN_MEMORY_RESOURCES_ONLY",))
    Cyax252Step3.verify_superrad_fits_data(fits)
    session_writers = isnothing(writers) ?
        superrad_pycall_scratch_writers(session_directory) : writers
    julia_evaluator = (coordinate, geometry_grid, triangulations) ->
        superrad_julia_validation_output(coordinate, geometry_grid,
                                        triangulations, fits.fits)
    return run_superrad_pycall_triangulation_validation(
        superrad_pycall_reference_session_factory, grid, manifest,
        julia_evaluator; selection_identity_path, public_sample_path,
        boundary_binding, boundary_evidence, boundary_interpolators,
        decompress_zstd, asset_writer=session_writers.asset_writer,
        asset_reader=session_writers.asset_reader, writers=session_writers,
        stage_recorder, stage_writer=session_writers.stage_writer, julia_preflight)
end
