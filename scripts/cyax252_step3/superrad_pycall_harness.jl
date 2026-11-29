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
    (:y, :L, :O, :omega_r_eV, :w_eV, :fit_real_eV, :fit_imaginary_eV,
     :fit_valid, :branch, :status, :saturation_strip,
     :non_superradiant, :domain_status)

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

function _superrad_validation_output(result)
    result isa NamedTuple && keys(result) == SUPERRAD_VALIDATION_OUTPUT_FIELDS ||
        throw(Cyax252Step3.Step3Error(:COMPARISON_FIELD_MISMATCH,
                                     "validation evaluators must report every frozen SuperRad field in order"))
    return result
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
                                        grid::Cyax252Step3.SuperRadGridData)
    triangulation = PyCall.pygetattr(interpolator, "tri")
    points_object = PyCall.pygetattr(triangulation, "points")
    simplices_object = PyCall.pygetattr(triangulation, "simplices")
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
    bound = Cyax252Step3.bind_superrad_triangulation(parsed, grid)
    return (geometry=bound, bytes=raw, content_sha256=content_sha256,
            point_count=size(points, 1), simplex_count=size(simplices, 1),
            point_dtype=point_dtype, simplex_dtype=simplex_dtype,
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
        boundary_binding::Symbol,
        boundary_evidence::AbstractString,
        boundary_interpolators=nothing)
    isempty(strip(boundary_evidence)) &&
        throw(Cyax252Step3.Step3Error(:INVALID_TRIANGULATION_ROLE,
                                     "boundary inventory evidence must be recorded"))
    wr = _superrad_pycall_triangulation(PyCall.pygetattr(instance, "_f1wr"),
                                        :wr, grid)
    wi = _superrad_pycall_triangulation(PyCall.pygetattr(instance, "_f1wi"),
                                        :wi, grid)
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
                                                      :wr_boundary, grid)
        wi_boundary = _superrad_pycall_triangulation(boundary_interpolators.wi,
                                                      :wi_boundary, grid)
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
    return (triangulations=geometries, payloads=payloads,
            boundary=boundary)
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
                            simplex_count=source.simplex_count)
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
        loaded[role] = Cyax252Step3.bind_superrad_triangulation(parsed, grid)
        identities[role] = (content_sha256=content_digest,
                            compressed_sha256=ledger_digest,
                            point_count=size(parsed.points, 1),
                            simplex_count=size(parsed.simplices, 1),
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
            boundary=extracted.boundary)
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
        collision_guard::Function,
        boundary_binding::Symbol,
        boundary_evidence::AbstractString,
        boundary_interpolators=nothing,
        compress_zstd::Function,
        decompress_zstd::Function,
        asset_writer::Function,
        asset_reader::Function,
        reference_identity::NamedTuple)
    expected_manifest = Cyax252Step3._superrad_manifest_bytes(
        manifest.coordinates, Float64(sqrt(1.0 / 2.0)))
    expected_manifest == manifest.bytes &&
        bytes2hex(SHA.sha256(expected_manifest)) == manifest.sha256 ||
        throw(Cyax252Step3.Step3Error(:MANIFEST_IDENTITY_MISMATCH,
                                     "predeclared synthetic batch identity differs"))
    collision_guard(manifest.coordinates) ||
        throw(Cyax252Step3.Step3Error(:SYNTHETIC_COORDINATE_COLLISION,
                                     "synthetic batch intersects a frozen coordinate or exclusion"))
    required_identity = (:superrad_version, :source_sha256, :package_manifest_sha256,
                         :resource_manifest_sha256, :grid_resource_sha256, :fits_resource_sha256,
                         :python_version, :numpy_version, :scipy_version,
                         :qhull_version, :qhull_options)
    all(key -> haskey(reference_identity, key) &&
               !isempty(string(getproperty(reference_identity, key))),
        required_identity) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                     "reference package, source, data, Python, NumPy, SciPy or Qhull identity is incomplete"))
    string(reference_identity.superrad_version) == "0.3.0" ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                     "the reference package must be SuperRad 0.3.0"))
    expected_reference_hashes = (
        source_sha256=Cyax252Step3.SUPERRAD_SOURCE_SHA256,
        package_manifest_sha256=Cyax252Step3.SUPERRAD_PACKAGE_MANIFEST_SHA256,
        resource_manifest_sha256=Cyax252Step3.SUPERRAD_RESOURCE_MANIFEST_SHA256,
        grid_resource_sha256=Cyax252Step3.SUPERRAD_GRID_SHA256,
        fits_resource_sha256=Cyax252Step3.SUPERRAD_FITS_SHA256)
    for (key, expected) in pairs(expected_reference_hashes)
        occursin(r"^[0-9a-f]{64}$", string(getproperty(reference_identity, key))) ||
            throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                         "reference source/resource identity is not SHA-256"))
        string(getproperty(reference_identity, key)) == expected ||
            throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_IDENTITY,
                                         "reference source/resource digest differs from the frozen SuperRad 0.3.0 identity"))
    end
    superrad_pycall_preflight()
    reference_session = reference_session_factory()
    (reference_session isa NamedTuple &&
     haskey(reference_session, :instance) &&
     haskey(reference_session, :evaluator) &&
     reference_session.instance isa PyCall.PyObject &&
     reference_session.evaluator isa Function) ||
        throw(Cyax252Step3.Step3Error(:INVALID_REFERENCE_INSTANCE,
                                     "reference session factory must return its instance and evaluator closure"))
    instance = reference_session.instance
    reference_evaluator = reference_session.evaluator
    extracted = extract_superrad_pycall_geometry(
        instance, grid; boundary_binding, boundary_evidence,
        boundary_interpolators)
    compressed = compress_superrad_pycall_geometry(extracted; compress_zstd)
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
    verified = verify_superrad_pycall_geometry_copies(
        extracted, compressed, copies, grid; decompress_zstd)
    results = Cyax252Step3.compare_superrad_manifest(
        manifest,
        coordinate -> _superrad_validation_output(
            julia_evaluator(coordinate, grid, verified.triangulations)),
        coordinate -> _superrad_validation_output(reference_evaluator(coordinate));
        collision_guard)
    records = NamedTuple[]
    maximum_relative_errors = Dict{Symbol,Float64}()
    for comparison in results
        for (field, error) in comparison.relative_errors
            maximum_relative_errors[field] =
                max(get(maximum_relative_errors, field, 0.0), error)
        end
        coordinate = comparison.coordinate
        push!(records, (
            coordinate=coordinate,
            input_bits=(alpha=bitstring(coordinate.alpha),
                        spin=bitstring(coordinate.spin),
                        mu_eV=bitstring(coordinate.mu_eV),
                        rg_eV_inverse=bitstring(coordinate.rg_eV_inverse)),
            julia_values=comparison.values,
            reference_values=comparison.reference_values,
            julia_output_identities=_superrad_output_identities(comparison.values),
            reference_output_identities=_superrad_output_identities(
                comparison.reference_values),
            julia_finite_mask=_superrad_finite_mask(comparison.values),
            reference_finite_mask=_superrad_finite_mask(
                comparison.reference_values),
            relative_errors=comparison.relative_errors))
    end
    return (comparisons=records,
            maximum_relative_errors=maximum_relative_errors,
            verified_geometry=verified,
            reference_identity, synthetic_manifest_sha256=manifest.sha256)
end
