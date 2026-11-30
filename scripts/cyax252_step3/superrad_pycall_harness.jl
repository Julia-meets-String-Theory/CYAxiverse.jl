# Optional, one-time SuperRad comparison bridge.
#
# Include this file only in the separately scheduled validation process. It does
# not import SuperRad or invoke a model during load. The reference evaluator is a
# Julia closure around callables from the installed, unmodified Python package.
if !isdefined(@__MODULE__, :Cyax252Step3Runtime)
    include("runtime_env.jl")
end
const SUPERRAD_VALIDATION_ENVIRONMENT =
    Cyax252Step3Runtime.prepare_validation_environment!()
const SUPERRAD_VALIDATION_TMPDIR = SUPERRAD_VALIDATION_ENVIRONMENT.tmpdir
const SUPERRAD_VALIDATION_DEPOT_LAYER = SUPERRAD_VALIDATION_ENVIRONMENT.depot

using CYAxiverse
using PyCall
using SHA

const SUPERRAD_VALIDATION_OUTPUT_FIELDS =
    Cyax252Step3.SUPERRAD_VALIDATION_OUTPUT_FIELDS

if !isdefined(@__MODULE__, :Cyax252Step3)
    include("step3.jl")
end

"""Check the existing optional PyCall extension without importing SuperRad."""
function superrad_pycall_preflight()
    normpath(first(Base.DEPOT_PATH)) == normpath(SUPERRAD_VALIDATION_DEPOT_LAYER) ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
                                     "launch the reference session through prepare_pycall_validation.jl so its depot is local"))
    ENV["TMPDIR"] == SUPERRAD_VALIDATION_TMPDIR ||
        throw(Cyax252Step3.Step3Error(:INVALID_VALIDATION_ENVIRONMENT,
                                     "the reference session temporary directory must be validation/tmp"))
    extension = Base.get_extension(CYAxiverse, :CYAxiversePyCallExt)
    extension === nothing &&
        throw(Cyax252Step3.Step3Error(:PYCALL_EXTENSION_UNAVAILABLE,
                                     "CYAxiverse PyCall extension did not load"))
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
            module_candidates=Tuple(candidates))
end

function _superrad_py_string_attr(object::PyCall.PyObject, name::AbstractString)
    value = PyCall.pygetattr(object, String(name))
    text = PyCall.pyconvert(String, value)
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

function _superrad_live_qhull_version(scipy::PyCall.PyObject)
    qhull_module = PyCall.pyimport("scipy.spatial._qhull")
    for name in ("__qhull_version__", "QHULL_VERSION", "qhull_version",
                 "_qhull_version")
        value = _superrad_py_optional_string(qhull_module, name)
        isnothing(value) || return value
    end

    config = try
        PyCall.pygetattr(scipy, "__config__")
    catch
        nothing
    end
    if !isnothing(config)
        config_dict = try
            PyCall.pygetattr(config, "CONFIG")
        catch
            nothing
        end
        if !isnothing(config_dict)
            dependencies = try
                PyCall.pycall(PyCall.pygetattr(config_dict, "get"),
                              PyCall.PyObject, "Build Dependencies")
            catch
                nothing
            end
            if !isnothing(dependencies)
                qhull = try
                    PyCall.pycall(PyCall.pygetattr(dependencies, "get"),
                                  PyCall.PyObject, "qhull")
                catch
                    nothing
                end
                if !isnothing(qhull)
                    for name in ("version", "__version__")
                        value = _superrad_py_optional_string(qhull, name)
                        isnothing(value) || return value
                    end
                end
            end
        end
    end

    module_doc = _superrad_py_optional_string(qhull_module, "__doc__")
    if !isnothing(module_doc)
        found = match(r"(?i)qhull[^0-9]{0,32}([0-9]+(?:\.[0-9]+)+)", module_doc)
        isnothing(found) || return found.captures[1]
    end
    throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                 "live SciPy modules do not expose a Qhull build version"))
end

function _superrad_file_sha256(path::AbstractString)
    isfile(path) ||
        throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                     "a live SuperRad source/resource file is missing"))
    bytes = read(path)
    return (sha256=bytes2hex(SHA.sha256(bytes)), bytes=length(bytes))
end

"""Derive and hash runtime identity from imported Python modules and raw files."""
function superrad_pycall_runtime_identity()
    superrad = PyCall.pyimport("superrad")
    rel_sca_cloud = PyCall.pyimport("superrad.rel_sca_cloud")
    numpy = PyCall.pyimport("numpy")
    scipy = PyCall.pyimport("scipy")
    sys = PyCall.pyimport("sys")
    metadata = PyCall.pyimport("importlib.metadata")

    module_path(module, label) = begin
        source = _superrad_py_string_attr(module, "__file__")
        isfile(source) ||
            throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                         string("live ", label, " module has no source file")))
        realpath(source)
    end
    superrad_path = module_path(superrad, "SuperRad")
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
        PyCall.pycall(PyCall.pygetattr(metadata, "version"), String, "SuperRad")
    catch
        PyCall.pycall(PyCall.pygetattr(metadata, "version"), String, "superrad")
    end
    package_version == "0.3.0" ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                     "live SuperRad distribution is not version 0.3.0"))
    qhull_version = _superrad_live_qhull_version(scipy)

    package_directory = dirname(rel_sca_cloud_path)
    entries = NamedTuple[]
    absolute_resource_paths = Pair{String,String}[]
    for (relpath, expected_sha256) in Cyax252Step3.SUPERRAD_RUNTIME_FILE_SHA256
        path = realpath(joinpath(package_directory, split(relpath, '/')...))
        file_identity = _superrad_file_sha256(path)
        file_identity.sha256 == expected_sha256 ||
            throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                         string("live SuperRad file digest differs for ", relpath)))
        push!(entries, (relpath, file_identity.sha256, file_identity.bytes))
        push!(absolute_resource_paths, String(relpath) => path)
    end
    sort!(entries; by=entry -> entry[1])
    canonical_entries = [(relpath=entry[1], sha256=entry[2], bytes=entry[3])
                         for entry in entries]
    manifest_bytes = Cyax252Step3._canonical_json_bytes((entries=canonical_entries,))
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
        python_version, numpy_version, scipy_version, qhull_version, qhull_options,
        python_executable, python_realpath,
        module_paths=(superrad=superrad_path, rel_sca_cloud=rel_sca_cloud_path,
                      numpy=numpy_path, scipy=scipy_path),
        absolute_resource_paths=Tuple(absolute_resource_paths),
        runtime_files=Tuple(canonical_entries),
        runtime_manifest_bytes=manifest_bytes,
        runtime_manifest_sha256=manifest_sha256)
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

function _superrad_pycall_dtype(array::PyCall.PyObject)
    dtype = PyCall.pygetattr(array, "dtype")
    return (name=PyCall.pyconvert(String, PyCall.pygetattr(dtype, "name")),
            kind=PyCall.pyconvert(String, PyCall.pygetattr(dtype, "kind")),
            itemsize=PyCall.pyconvert(Int, PyCall.pygetattr(dtype, "itemsize")))
end

function _superrad_pycall_array_inventory(array::PyCall.PyObject)
    numpy = PyCall.pyimport("numpy")
    contiguous = PyCall.pycall(PyCall.pygetattr(numpy, "ascontiguousarray"),
                               PyCall.PyObject, array)
    raw = PyCall.pycall(PyCall.pygetattr(contiguous, "tobytes"),
                        PyCall.PyObject, "C")
    bytes = PyCall.pyconvert(Vector{UInt8}, raw)
    shape = Tuple(PyCall.pyconvert(Vector{Int},
                                   PyCall.pygetattr(array, "shape")))
    return (; shape, dtype=_superrad_pycall_dtype(array),
            c_order_sha256=bytes2hex(SHA.sha256(bytes)),
            c_order_bytes=length(bytes))
end

function _superrad_pycall_optional_array_inventory(object::PyCall.PyObject,
                                                   name::AbstractString)
    array = try
        PyCall.pygetattr(object, String(name))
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
    nsimplex = PyCall.pyconvert(Int, PyCall.pygetattr(triangulation, "nsimplex"))
    ndim = PyCall.pyconvert(Int, PyCall.pygetattr(triangulation, "ndim"))
    simplex_shape = Tuple(PyCall.pyconvert(Vector{Int},
                                           PyCall.pygetattr(simplices, "shape")))
    nsimplex == first(simplex_shape) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "live triangulation nsimplex differs from simplex rows"))
    ndim == 2 ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "live SuperRad triangulation must be two-dimensional"))
    neighbor_inventory = _superrad_pycall_array_inventory(neighbors)
    length(neighbor_inventory.shape) == 2 &&
        neighbor_inventory.shape == (nsimplex, 3) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "live neighbor array shape differs from simplex count"))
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
    source = PyCall.pygetattr(interpolator, "values")
    array = PyCall.pycall(PyCall.pygetattr(numpy, "asarray"),
                          PyCall.PyObject, source)
    dtype = _superrad_pycall_dtype(array)
    dtype.name == "float64" ||
        throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                     "reference interpolation ordinates are not Float64"))
    flat = PyCall.pycall(PyCall.pygetattr(numpy, "ravel"),
                         PyCall.PyObject, array, "C")
    values = PyCall.pyconvert(Vector{Float64}, flat)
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

function _superrad_pycall_triangulation(interpolator::PyCall.PyObject,
                                        role::Symbol,
                                        grid::Cyax252Step3.SuperRadGridData,
                                        reference_identity::NamedTuple)
    ordinate_values = _superrad_pycall_ordinate_values(interpolator, role, grid)
    triangulation = PyCall.pygetattr(interpolator, "tri")
    points_object = PyCall.pygetattr(triangulation, "points")
    simplices_object = PyCall.pygetattr(triangulation, "simplices")
    neighbors_object = PyCall.pygetattr(triangulation, "neighbors")
    coplanar_object = PyCall.pygetattr(triangulation, "coplanar")
    transform_object = PyCall.pygetattr(triangulation, "transform")
    qhull_object_inventory = _superrad_pycall_triangulation_inventory(
        triangulation, points_object, simplices_object, neighbors_object,
        coplanar_object, transform_object)
    point_dtype = _superrad_pycall_dtype(points_object)
    simplex_dtype = _superrad_pycall_dtype(simplices_object)
    point_dtype.name == "float64" ||
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                     "reference triangulation coordinates are not Float64"))
    simplex_dtype.kind == "i" && simplex_dtype.itemsize in (4, 8) ||
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                     "reference simplex indices are not signed 32/64-bit integers"))
    points = PyCall.pyconvert(Array{Float64,2}, points_object)
    simplices = PyCall.pyconvert(Array{Int64,2}, simplices_object)
    transform_dtype = _superrad_pycall_dtype(transform_object)
    transform_dtype.name == "float64" ||
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                     "reference simplex transforms are not Float64"))
    transform = PyCall.pyconvert(Array{Float64,3}, transform_object)
    size(transform) == (size(simplices, 1), 3, 2) ||
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                     "reference simplex transform shape differs"))
    nan_transform_simplices = Int64[simplex for simplex in axes(transform, 1)
        if any(isnan, view(transform, simplex, :, :))]
    vertex_to_simplex_object = PyCall.pygetattr(triangulation, "vertex_to_simplex")
    vertex_dtype = _superrad_pycall_dtype(vertex_to_simplex_object)
    vertex_dtype.kind == "i" && vertex_dtype.itemsize in (4, 8) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "reference vertex incidence must use signed 32/64-bit indices"))
    vertex_to_simplex = PyCall.pyconvert(Array{Int64,1}, vertex_to_simplex_object)
    length(vertex_to_simplex) == size(points, 1) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "reference vertex incidence length differs from its points"))
    nonincident_points = Int64.(findall(value -> value < 0, vertex_to_simplex))
    coplanar_dtype = _superrad_pycall_dtype(coplanar_object)
    coplanar_dtype.kind == "i" && coplanar_dtype.itemsize in (4, 8) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INVENTORY,
                                     "reference coplanar rows must use signed 32/64-bit indices"))
    coplanar_rows = PyCall.pyconvert(Array{Int64,2}, coplanar_object)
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
    parsed = Cyax252Step3.parse_superrad_triangulation(
        raw; expected_role=role)
    reinterpret(UInt64, vec(parsed.points)) == reinterpret(UInt64, vec(points)) ||
        throw(Cyax252Step3.Step3Error(:TRIANGULATION_ROUNDTRIP_FAILED,
                                     "serialized point bit patterns differ from the reference"))
    parsed.simplices == UInt64.(simplices) ||
        throw(Cyax252Step3.Step3Error(:TRIANGULATION_ROUNDTRIP_FAILED,
                                     "serialized simplex order differs from the reference"))
    inventory = Cyax252Step3.SuperRadReferenceInventory(
        role, nan_transform_simplices,
        nonincident_points, parsed.simplices, coplanar_rows, inventory_metadata)
    inventory_sha256 = Cyax252Step3.verify_superrad_reference_inventory(parsed,
                                                                        inventory)
    bound = Cyax252Step3.bind_superrad_triangulation(
        parsed, grid; reference_inventory=inventory)
    Cyax252Step3.verify_superrad_ordinate_identity(bound)
    return (geometry=bound, bytes=raw, content_sha256=content_sha256,
            inventory=inventory, inventory_sha256=inventory_sha256,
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
        boundary_interpolators=nothing)
    isempty(strip(boundary_evidence)) &&
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION_ROLE,
                                     "boundary inventory evidence must be recorded"))
    wr = _superrad_pycall_triangulation(PyCall.pygetattr(instance, "_f1wr"),
                                        :wr, grid, reference_identity)
    wi = _superrad_pycall_triangulation(PyCall.pygetattr(instance, "_f1wi"),
                                        :wi, grid, reference_identity)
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
                                                      reference_identity)
        wi_boundary = _superrad_pycall_triangulation(boundary_interpolators.wi,
                                                      :wi_boundary, grid,
                                                      reference_identity)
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
    return (triangulations=geometries, payloads=payloads,
            boundary=boundary, qhull_object_inventories)
end

"""Compress all extracted role payloads without selecting a zstd dependency."""
function compress_superrad_pycall_geometry(extracted::NamedTuple;
                                           compress_zstd::Function)
    roles = extracted.boundary.binding === :shared_hull ? (:wr, :wi) :
            (:wr, :wi, :wr_boundary, :wi_boundary)
    compressed = Dict{Symbol,NamedTuple}()
    for role in roles
        source = getproperty(extracted.payloads, role)
        bytes = compress_zstd(source.bytes)
        bytes isa AbstractVector{UInt8} ||
            throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                         "zstd compressor must return bytes"))
        compressed_bytes = Vector{UInt8}(bytes)
        compressed[role] = (bytes=compressed_bytes,
                            content_sha256=source.content_sha256,
                            compressed_sha256=bytes2hex(SHA.sha256(compressed_bytes)),
                            point_count=source.point_count,
                            simplex_count=source.simplex_count,
                            inventory_sha256=source.inventory_sha256,
                            qhull_object_inventory=source.qhull_object_inventory,
                            qhull_object_inventory_sha256=source.qhull_object_inventory_sha256,
                            coplanar_count=source.coplanar_count,
                            nonincident_point_count=source.nonincident_point_count)
    end
    return compressed
end

"""Verify both persisted copies and bind their read-back geometry to the grid.

`compressed_payloads` is the exact output of `compress_superrad_pycall_geometry`.
`copies` maps each role to `(ledger=(locator,bytes), code=(locator,bytes))`. The
caller supplies the zstd decoder used by the prepared, single PyCall session.
"""
function verify_superrad_pycall_geometry_copies(extracted::NamedTuple,
                                                 compressed_payloads::AbstractDict,
                                                 copies::AbstractDict,
                                                 grid::Cyax252Step3.SuperRadGridData;
                                                 decompress_zstd::Function)
    roles = extracted.boundary.binding === :shared_hull ? (:wr, :wi) :
            (:wr, :wi, :wr_boundary, :wi_boundary)
    loaded = Dict{Symbol,Cyax252Step3.SuperRadTriangulation}()
    identities = Dict{Symbol,NamedTuple}()
    reference_inventories = Dict{Symbol,Cyax252Step3.SuperRadReferenceInventory}()
    julia_inventories = Dict{Symbol,NamedTuple}()
    for role in roles
        haskey(copies, role) && haskey(compressed_payloads, role) &&
            haskey(extracted.payloads, role) ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                         "a role-specific persisted geometry copy is missing"))
        pair = copies[role]
        (pair isa NamedTuple && haskey(pair, :ledger) && haskey(pair, :code) &&
         all(copy -> copy isa NamedTuple && haskey(copy, :locator) &&
                     haskey(copy, :bytes) && copy.bytes isa AbstractVector{UInt8},
             (pair.ledger, pair.code))) ||
            throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                         "each role requires ledger/code locators and compressed bytes"))
        compressed_source = compressed_payloads[role]
        original = getproperty(extracted.payloads, role)
        compressed_source.content_sha256 == original.content_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "compressed payload content identity differs from extraction"))
        compressed_source.inventory_sha256 == original.inventory_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                                         "compressed payload inventory identity differs from extraction"))
        compressed_source.qhull_object_inventory_sha256 ==
            original.qhull_object_inventory_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                                         "compressed payload Qhull-object identity differs from extraction"))
        ledger_digest = bytes2hex(SHA.sha256(pair.ledger.bytes))
        code_digest = bytes2hex(SHA.sha256(pair.code.bytes))
        ledger_digest == code_digest ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "ledger and code compressed geometry digests differ"))
        ledger_digest == compressed_source.compressed_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "persisted compressed geometry differs from the frozen extraction"))
        ledger_content = decompress_zstd(pair.ledger.bytes)
        code_content = decompress_zstd(pair.code.bytes)
        (ledger_content isa AbstractVector{UInt8} &&
         code_content isa AbstractVector{UInt8}) ||
            throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION,
                                         "zstd decoder must return byte vectors"))
        ledger_content == code_content ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "ledger and code uncompressed geometry differ"))
        content_digest = bytes2hex(SHA.sha256(ledger_content))
        content_digest == original.content_sha256 ||
            throw(Cyax252Step3.Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                                         "persisted geometry content differs from the extracted source"))
        parsed = Cyax252Step3.parse_superrad_triangulation(
            ledger_content; expected_role=role, compressed_sha256=ledger_digest)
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
                            compressed_sha256=ledger_digest,
                            point_count=size(parsed.points, 1),
                            simplex_count=size(parsed.simplices, 1),
                            inventory_sha256,
                            qhull_object_inventory=original.qhull_object_inventory,
                            qhull_object_inventory_sha256=original.qhull_object_inventory_sha256,
                            coplanar_count=size(original.inventory.coplanar_rows, 1),
                            nonincident_point_count=
                                length(original.inventory.nonincident_points),
                            ledger_locator=String(pair.ledger.locator),
                            code_locator=String(pair.code.locator))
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
        compress_zstd::Function,
        decompress_zstd::Function,
        asset_writer::Function,
        asset_reader::Function)
    Cyax252Step3.verify_superrad_validation_manifest(manifest)
    guard_record = superrad_pycall_preentry_guard(
        manifest.coordinates; selection_identity_path, public_sample_path,
        decompress_zstd)
    prepare_geometry = function (instance, geometry_grid, reference_identity;
                                 boundary_binding, boundary_evidence,
                                 boundary_interpolators)
        extracted = extract_superrad_pycall_geometry(
            instance, geometry_grid; reference_identity, boundary_binding,
            boundary_evidence, boundary_interpolators)
        compressed = compress_superrad_pycall_geometry(
            extracted; compress_zstd)
        copies = Dict{Symbol,NamedTuple}()
        for (role, payload) in compressed
            locators = asset_writer(role, payload.bytes,
                                    payload.content_sha256,
                                    payload.compressed_sha256)
            (locators isa NamedTuple && haskey(locators, :ledger) &&
             haskey(locators, :code)) ||
                throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                             "asset writer must return ledger and code locators"))
            ledger_locator, code_locator = String(locators.ledger), String(locators.code)
            (!isempty(ledger_locator) && !isempty(code_locator) &&
             ledger_locator != code_locator) ||
                throw(Cyax252Step3.Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                             "ledger and code geometry copies need distinct nonempty locators"))
            copies[role] = (
                ledger=(locator=ledger_locator,
                        bytes=asset_reader(ledger_locator)),
                code=(locator=code_locator,
                      bytes=asset_reader(code_locator)))
        end
        return verify_superrad_pycall_geometry_copies(
            extracted, compressed, copies, geometry_grid; decompress_zstd)
    end
    return Cyax252Step3.run_superrad_pycall_triangulation_validation(
        reference_session_factory, grid, manifest, julia_evaluator;
        guard_record, preflight=superrad_pycall_preflight,
        reference_instance_check=instance -> instance isa PyCall.PyObject,
        runtime_identity=superrad_pycall_runtime_identity,
        prepare_geometry, boundary_binding, boundary_evidence,
        boundary_interpolators)
end
