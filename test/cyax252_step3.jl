using Test
using Nemo
using SHA

const CYAX252_CALLER_TMPDIR = get(ENV, "TMPDIR", "")
include(joinpath(@__DIR__, "..", "scripts", "cyax252_step3", "step3.jl"))
using .Cyax252Step3

const S3 = Cyax252Step3
const BR = Rational{BigInt}
const CYAX252_TEST_TMPDIR = normpath(get(
    ENV, "CYAX252_STEP3_TMPDIR",
    joinpath(@__DIR__, "..", "validation", "tmp")))
mkpath(CYAX252_TEST_TMPDIR)
q(n::Integer, d::Integer=1) = BigInt(n)//BigInt(d)

function test_write_le(io::IO, value::Unsigned, width::Int)
    for shift in 0:8:(8 * (width - 1))
        write(io, UInt8((value >> shift) & typeof(value)(0xff)))
    end
    return nothing
end

function test_npy_float64(array::AbstractArray{Float64})
    shape = size(array)
    shape_repr = length(shape) == 1 ? "($(shape[1]),)" :
                 "(" * join(shape, ", ") * ")"
    header = "{'descr': '<f8', 'fortran_order': False, 'shape': $(shape_repr), }\n"
    while (10 + ncodeunits(header)) % 16 != 0
        header = chop(header; tail=1) * " " * "\n"
    end
    header_bytes = Vector{UInt8}(codeunits(header))
    io = IOBuffer()
    write(io, UInt8[0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0])
    test_write_le(io, UInt16(length(header_bytes)), 2)
    write(io, header_bytes)
    c_values = ndims(array) == 1 ? vec(array) : vec(permutedims(array))
    for value in c_values
        test_write_le(io, reinterpret(UInt64, value), 8)
    end
    return take!(io)
end

function test_crc32(bytes::AbstractVector{UInt8})
    crc = typemax(UInt32)
    for byte in bytes
        crc ⊻= UInt32(byte)
        for _ in 1:8
            crc = (crc & UInt32(1)) == UInt32(1) ?
                (crc >> 1) ⊻ UInt32(0xedb88320) : crc >> 1
        end
    end
    return ~crc
end

function test_raw_deflate(bytes::Vector{UInt8})
    compressed = IOBuffer()
    position = 1
    while position <= length(bytes)
        count = min(typemax(UInt16), length(bytes) - position + 1)
        final = position + count - 1 == length(bytes)
        write(compressed, UInt8(final ? 0x01 : 0x00))
        test_write_le(compressed, UInt16(count), 2)
        test_write_le(compressed, ~UInt16(count), 2)
        write(compressed, @view bytes[position:position + count - 1])
        position += count
    end
    return take!(compressed)
end

function test_npz_archive(arrays)
    archive = IOBuffer()
    entries = Tuple[]
    members = arrays isa NamedTuple ? pairs(arrays) : arrays
    for (key, array) in members
        name = String(key) * ".npy"
        name_bytes = Vector{UInt8}(codeunits(name))
        uncompressed = test_npy_float64(array)
        payload = test_raw_deflate(uncompressed)
        crc = test_crc32(uncompressed)
        offset = position(archive)
        write(archive, UInt8[0x50, 0x4b, 0x03, 0x04])
        test_write_le(archive, UInt16(20), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, UInt16(8), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, crc, 4)
        test_write_le(archive, UInt32(length(payload)), 4)
        test_write_le(archive, UInt32(length(uncompressed)), 4)
        test_write_le(archive, UInt16(length(name_bytes)), 2)
        test_write_le(archive, UInt16(0), 2)
        write(archive, name_bytes, payload)
        push!(entries, (name_bytes, payload, length(uncompressed), crc, UInt32(offset)))
    end
    central_offset = position(archive)
    for (name_bytes, payload, uncompressed_length, crc, local_offset) in entries
        write(archive, UInt8[0x50, 0x4b, 0x01, 0x02])
        test_write_le(archive, UInt16(20), 2)
        test_write_le(archive, UInt16(20), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, UInt16(8), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, crc, 4)
        test_write_le(archive, UInt32(length(payload)), 4)
        test_write_le(archive, UInt32(uncompressed_length), 4)
        test_write_le(archive, UInt16(length(name_bytes)), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, UInt16(0), 2)
        test_write_le(archive, UInt32(0), 4)
        test_write_le(archive, local_offset, 4)
        write(archive, name_bytes)
    end
    central_size = position(archive) - central_offset
    count = UInt16(length(entries))
    write(archive, UInt8[0x50, 0x4b, 0x05, 0x06])
    test_write_le(archive, UInt16(0), 2)
    test_write_le(archive, UInt16(0), 2)
    test_write_le(archive, count, 2)
    test_write_le(archive, count, 2)
    test_write_le(archive, UInt32(central_size), 4)
    test_write_le(archive, UInt32(central_offset), 4)
    test_write_le(archive, UInt16(0), 2)
    return take!(archive)
end

function synthetic_grid(alpha_axis, spin_axis)
    nodes = TensorNode[]
    for alpha in alpha_axis, spin in spin_axis
        push!(nodes, TensorNode("synthetic-$(length(nodes) + 1)", alpha, spin))
    end
    node_list = S3.synthetic_node_list(nodes)
    grid = GridSpec(alpha_axis, spin_axis, length(nodes), node_list.content_sha256)
    return grid, node_list
end

function synthetic_table(grid, node_list)
    calls = Ref(0)
    kernel_job = function (node, job, context)
        calls[] += 1
        carrier = node.spin * context.mu_eV * node.alpha^8 / 48
        return KernelObservation(:ROOT_QUALIFIED,
                                 parent(context.mu_eV)(q(1, 2)), 2 * carrier;
                                 diagnostics=(depth=job.depth, precision=job.precision,
                                              synthetic=true))
    end
    table = build_r_table(node_list, grid;
        expected_identity_sha256=node_list.content_sha256,
        mass_for_node=node -> q(1),
        threshold_for_node=node -> q(1, 1000),
        kernel_job,
        builder_identity=repeat("a", 64),
        kernel_config_identity=repeat("b", 64))
    return table, calls
end

function s1_test_output(coordinate; I_r=1.0, I_i=0.0, O=nothing,
                        r=nothing, j=nothing,
                        expected_beyond_grid_nan=nothing,
                        observed_beyond_grid_nan=nothing)
    map = S3.superrad_y(coordinate.alpha, coordinate.spin)
    omega_h = isnothing(O) ? map.omega_h : O
    rg = coordinate.rg_eV_inverse
    fits = S3.SuperRadFits(zeros(3, 4), zeros(4, 3), zeros(4, 3))
    fit_operands = S3._superrad_fit_operands(
        coordinate.alpha, coordinate.spin, fits)
    fit_valid = !isnothing(fit_operands)
    grid_domain = coordinate.alpha >= 0.05 &&
                  0.6 <= coordinate.spin <= 0.995
    branch = grid_domain ? :grid : :fit
    beyond = grid_domain && map.y > 1
    if grid_domain
        real_ordinate = !beyond ?
            (isnothing(r) ? coordinate.alpha * I_r : r) : nothing
        imaginary_growth = !beyond ?
            (isnothing(j) ? exp(I_i) * (omega_h - real_ordinate) : j) : nothing
        grid_real = beyond ? NaN : I_r
        grid_imaginary = beyond ? NaN : I_i
        status = beyond ? :NON_SUPERRADIANT : :FINITE
        domain_status = beyond ? :outside_y_gt_one : :inside_grid
    else
        real_ordinate = fit_valid ?
            (isnothing(r) ? fit_operands.r_fit : r) : nothing
        imaginary_growth = fit_valid ?
            (isnothing(j) ? fit_operands.j_fit : j) : nothing
        grid_real, grid_imaginary = nothing, nothing
        status = fit_valid ? :FINITE : :UNRESOLVED
        domain_status = :outside_grid_domain
    end
    saturation_strip = status === :FINITE ?
        S3._saturation_strip(omega_h, real_ordinate) : nothing
    expected_boundary = isnothing(expected_beyond_grid_nan) ?
        beyond : expected_beyond_grid_nan
    observed_boundary = isnothing(observed_beyond_grid_nan) ?
        beyond : observed_beyond_grid_nan
    return (y=map.y, L=map.L, O=omega_h, I_r=grid_real,
        I_i=grid_imaginary, r=real_ordinate, j=imaginary_growth,
        omega_r_eV=isnothing(real_ordinate) ? nothing : real_ordinate / rg,
        w_eV=isnothing(imaginary_growth) ? nothing : imaginary_growth / rg,
        fit_real_eV=fit_valid ? fit_operands.r_fit / rg : NaN,
        fit_imaginary_eV=fit_valid ? fit_operands.j_fit / rg : NaN,
        map_operands=map.map_operands, fit_operands, fit_valid, branch,
        status, saturation_strip,
        non_superradiant=status === :NON_SUPERRADIANT,
        domain_status,
        grid_domain, y_map_intact=true,
        expected_beyond_grid_nan=expected_boundary,
        observed_beyond_grid_nan=observed_boundary)
end

arb_contains_near(value::Nemo.ArbFieldElem, target::Rational,
                  tolerance::Rational=q(1, BigInt(10)^70)) =
    abs(S3._arb_midpoint_rational(value) - target) +
        S3._arb_radius_rational(value) <= tolerance

module Cyax252PyCallHarnessLoadStub
module PyCall
struct PyObject
    value::Any
end
const python = :stubbed_python
const imports = Dict{String,PyObject}()

function _attribute(value, name::AbstractString)
    if value isa AbstractDict
        haskey(value, String(name)) || throw(KeyError(String(name)))
        return value[String(name)]
    elseif value isa AbstractArray
        if name == "shape"
            return size(value)
        elseif name == "dtype"
            element_type = eltype(value)
            is_float = element_type <: AbstractFloat
            is_signed = element_type <: Signed
            return Dict{String,Any}(
                "name" => (element_type === Float64 ? "float64" :
                           element_type === Float32 ? "float32" :
                           element_type === Int64 ? "int64" :
                           element_type === Int32 ? "int32" : string(element_type)),
                "kind" => (is_float ? "f" : is_signed ? "i" : "u"),
                "itemsize" => sizeof(element_type))
        elseif name == "tobytes"
            return order -> begin
                order == "C" || error("stub only models C-contiguous bytes")
                ordered = ndims(value) == 1 ? vec(value) :
                    vec(permutedims(value, reverse(1:ndims(value))))
                Vector{UInt8}(reinterpret(UInt8, ordered))
            end
        end
    end
    if value isa NamedTuple
        hasproperty(value, Symbol(name)) || throw(KeyError(String(name)))
        return getproperty(value, Symbol(name))
    end
    return getproperty(value, Symbol(name))
end

# PyCall's Symbol form converts common Python values to PyAny; String access
# retains a PyObject wrapper. The harness must use the latter when typed
# PyObject methods or PyCall conversions follow.
function Base.getproperty(object::PyObject, name::Symbol)
    name === :value && return getfield(object, :value)
    value = _attribute(getfield(object, :value), String(name))
    return value isa PyObject ? getfield(value, :value) : value
end
function Base.getproperty(object::PyObject, name::AbstractString)
    value = _attribute(getfield(object, :value), String(name))
    return value isa PyObject ? value : PyObject(value)
end

Base.convert(::Type{Vector{T}}, object::PyObject) where {T} =
    collect(T, getfield(object, :value))
Base.convert(::Type{T}, object::PyObject) where {T} =
    convert(T, getfield(object, :value))

function pycall(callable::PyObject, ::Type{T}, args...; kwargs...) where {T}
    raw = getfield(callable, :value)
    raw isa Function || error("synthetic PyObject is not callable")
    result = raw(args...; kwargs...)
    T === PyObject && return result isa PyObject ? result : PyObject(result)
    return convert(T, result)
end

function pyimport(name::AbstractString; kwargs...)
    return get(imports, String(name)) do
        error("unconfigured synthetic Python module: $(name)")
    end
end
end
end

const CYAX252_PY_STUB = Cyax252PyCallHarnessLoadStub.PyCall

function cyax252_pyobject(; kwargs...)
    return CYAX252_PY_STUB.PyObject(
        Dict{String,Any}(String(key) => value for (key, value) in kwargs))
end

function cyax252_py_unwrap(value)
    return value isa CYAX252_PY_STUB.PyObject ? getfield(value, :value) : value
end

function cyax252_py_numpy!()
    CYAX252_PY_STUB.imports["numpy"] = cyax252_pyobject(
        asarray=value -> cyax252_py_unwrap(value),
        ascontiguousarray=value -> cyax252_py_unwrap(value),
        ravel=(value, order) -> vec(cyax252_py_unwrap(value)),
        sqrt=sqrt)
    return nothing
end

function cyax252_test_stage_recorder(writers)
    sequence, predecessor = Ref(0), Ref(repeat("0", 64))
    return function (stage::Symbol, payload::NamedTuple; status::Symbol=:PASSED)
        sequence[] += 1
        body = (schema="cyax252-superrad-session-stage-v1",
                sequence=sequence[], stage=String(stage), status=String(status),
                predecessor_sha256=predecessor[], payload)
        body_bytes = S3._canonical_json_bytes(body)
        digest = bytes2hex(SHA.sha256(body_bytes))
        record = merge(body, (record_sha256=digest,))
        record_bytes = S3._canonical_json_bytes(record)
        writers.stage_writer(record, record_bytes)
        predecessor[] = digest
        return record
    end
end

@testset "CYAX-0252 step 3 local validation environment" begin
    expected_tmpdir = isempty(CYAX252_CALLER_TMPDIR) ? CYAX252_TEST_TMPDIR :
                      CYAX252_CALLER_TMPDIR
    @test get(ENV, "TMPDIR", "") == expected_tmpdir
    @test ENV["CYAX252_STEP3_TMPDIR"] == CYAX252_TEST_TMPDIR
    @test normpath(first(Base.DEPOT_PATH)) ==
          normpath(joinpath(CYAX252_TEST_TMPDIR, "depot"))
end

@testset "CYAX-0252 step 3 exact tensor interpolation" begin
    alphas = BR[q(1, 50), q(1, 25)]
    spins = BR[q(3, 5), q(4, 5)]
    grid, _ = synthetic_grid(alphas, spins)

    exact_node = bilinear_weights(grid, q(1, 50), q(3, 5))
    @test exact_node == [(q(1, 50), q(3, 5), q(1))]

    edge = bilinear_weights(grid, q(1, 50), q(7, 10))
    @test length(edge) == 2
    @test all(>(q(0)), last.(edge))
    @test sum(last, edge) == q(1)

    interior = bilinear_weights(grid, q(3, 100), q(7, 10))
    @test length(interior) == 4
    @test all(==(q(1, 4)), last.(interior))
    @test_throws Step3Error bilinear_weights(grid, q(1, 100), q(7, 10))
end

@testset "CYAX-0252 S-1 amplified growth and intermediate gating" begin
    coordinate = (id="s1-amplified-grid", alpha=0.1, spin=0.7,
                  mu_eV=1.0, rg_eV_inverse=0.1)
    map = S3.superrad_y(coordinate.alpha, coordinate.spin)
    ordinate_at_cancellation = map.omega_h / coordinate.alpha
    ref_ordinate = ordinate_at_cancellation - 4eps(ordinate_at_cancellation)
    julia_ordinate = ref_ordinate + eps(ref_ordinate)
    reference = s1_test_output(coordinate; I_r=ref_ordinate, I_i=0.0)
    julia = s1_test_output(coordinate; I_r=julia_ordinate, I_i=0.0)
    amplified = S3.compare_superrad_batch([coordinate], _ -> julia,
        _ -> reference; collision_guard=_ -> true)
    @test amplified.failure_count == 0
    j_check = only(filter(check -> check.field === :j,
                          amplified.results[1].s1_checks))
    @test j_check.status === :PASSED
    @test amplified.results[1].relative_errors[:j] > 0.1
    comparison_record = S3._superrad_comparison_stage_record(merge(
        amplified, (manifest_sha256=repeat("a", 64),)))
    @test comparison_record.schema == "cyax252-superrad-comparison-record-v1"
    @test length(comparison_record.comparisons) == 1
    @test comparison_record.comparisons[1].julia_values.I_r ==
          bitstring(Float64(julia.I_r))
    @test !isempty(S3._canonical_json_bytes(comparison_record))

    ordinary_ordinate = 1.0e-3
    displaced_ordinate = ordinary_ordinate + 40eps(ordinary_ordinate)
    ref_r = coordinate.alpha * ordinary_ordinate
    julia_r = coordinate.alpha * displaced_ordinate
    ref_i = 0.2
    ref_j = exp(ref_i) * (map.omega_h - ref_r)
    julia_i = log(ref_j / (map.omega_h - julia_r))
    gated_reference = s1_test_output(coordinate; I_r=ordinary_ordinate,
        I_i=ref_i, r=ref_r, j=ref_j)
    gated_julia = s1_test_output(coordinate; I_r=displaced_ordinate,
        I_i=julia_i, r=julia_r)
    gated = S3.compare_superrad_batch([coordinate], _ -> gated_julia,
        _ -> gated_reference; collision_guard=_ -> true)
    @test gated.failure_count > 0
    @test any(failure -> failure.field === :I_r,
              gated.results[1].failures)
    @test only(filter(check -> check.field === :j,
                      gated.results[1].s1_checks)).status === :PASSED
    @test only(filter(check -> check.field === :w_eV,
                      gated.results[1].s1_checks)).status === :PASSED

    boundary_coordinate = merge(coordinate,
        (id="map-boundary-synthetic-split",))
    inside = merge(s1_test_output(boundary_coordinate;
        expected_beyond_grid_nan=false, observed_beyond_grid_nan=false),
        (y=1.0,))
    outside = merge(s1_test_output(boundary_coordinate),
        (y=nextfloat(1.0), I_r=NaN, I_i=NaN, r=nothing, j=nothing,
         omega_r_eV=nothing, w_eV=nothing, status=:NON_SUPERRADIANT,
         saturation_strip=nothing, non_superradiant=true,
         domain_status=:outside_y_gt_one, expected_beyond_grid_nan=true,
         observed_beyond_grid_nan=true))
    split = S3._s1_compare_outputs(inside, outside, boundary_coordinate,
                                   Dict{Symbol,Float64}())
    @test isempty(split.failures)
    @test split.boundary_split.split
    @test split.boundary_split.local_checks_passed == (true, true)
    @test only(filter(check -> check.field === :r, split.checks)).status ===
          :NOT_APPLICABLE

    fit_coordinate = (id="synthetic-fit-dispatch", alpha=0.03, spin=0.7,
                      mu_eV=1.0, rg_eV_inverse=0.1)
    fit_julia = s1_test_output(fit_coordinate)
    fit_reference = s1_test_output(fit_coordinate)
    fit_comparison = S3._s1_compare_outputs(fit_julia, fit_reference,
        fit_coordinate, Dict{Symbol,Float64}())
    @test isempty(fit_comparison.failures)
    @test only(filter(check -> check.field === :fit_valid_observed,
                      fit_comparison.checks)).reference
    @test only(filter(check -> check.field === :dispatch_w_eV,
                      fit_comparison.checks)).status === :PASSED

    omega_h = S3.superrad_y(fit_coordinate.alpha, fit_coordinate.spin).omega_h
    inside_strip = s1_test_output(fit_coordinate; O=omega_h, r=omega_h)
    outside_strip = s1_test_output(fit_coordinate; O=omega_h,
                                   r=omega_h * (1 + 2e-5))
    @test inside_strip.saturation_strip
    @test !outside_strip.saturation_strip

    below = merge(s1_test_output(boundary_coordinate;
        expected_beyond_grid_nan=false, observed_beyond_grid_nan=false),
        (y=prevfloat(1.0),))
    at = merge(s1_test_output(boundary_coordinate;
        expected_beyond_grid_nan=false, observed_beyond_grid_nan=false),
        (y=1.0,))
    below_at = S3._s1_compare_outputs(below, at, boundary_coordinate,
                                      Dict{Symbol,Float64}())
    @test isempty(below_at.failures)
    @test below_at.boundary_split.split
    @test only(filter(check -> check.field === :boundary_split,
                      below_at.checks)).status === :RECORDED
    @test only(filter(check -> check.field === :boundary_split,
                      below_at.checks)).grid_cross_comparison === :APPLICABLE
    @test only(filter(check -> check.field === :r,
                      below_at.checks)).status === :PASSED
    @test only(filter(check -> check.field === :I_r,
                      below_at.checks)).status === :PASSED

    unresolved_julia = merge(s1_test_output(fit_coordinate),
        (r=nothing, j=nothing, omega_r_eV=nothing, w_eV=nothing))
    finite_reference = s1_test_output(fit_coordinate)
    raw_point_outputs = NamedTuple[]
    unresolved_comparison = S3.compare_superrad_batch([fit_coordinate],
        _ -> unresolved_julia, _ -> finite_reference;
        collision_guard=_ -> true, record_point=record -> push!(raw_point_outputs, record))
    @test length(raw_point_outputs) == 1
    @test raw_point_outputs[1].julia.value.r === nothing
    @test !any(failure -> failure.category === :COMPARISON_EXCEPTION,
               unresolved_comparison.results[1].failures)
    @test any(failure -> failure.category === :INTERMEDIATE_MASK_MISMATCH,
              unresolved_comparison.results[1].failures)

    exception_points = [
        (id="map-boundary-comparison-exception", alpha=0.1, spin=0.7,
         mu_eV=1.0, rg_eV_inverse=0.1),
        (id="map-boundary-comparison-followup", alpha=0.1, spin=0.7,
         mu_eV=1.0, rg_eV_inverse=0.1)]
    raw_exception_outputs = NamedTuple[]
    point_exceptions = S3.compare_superrad_batch(exception_points,
        coordinate -> s1_test_output(coordinate),
        coordinate -> s1_test_output(coordinate);
        collision_guard=_ -> true,
        reference_boundary_expectation=(coordinate, values) -> begin
            coordinate.id == exception_points[1].id &&
                error("synthetic point-local comparator failure")
            false
        end,
        record_point=record -> push!(raw_exception_outputs, record))
    @test point_exceptions.point_count == 2
    @test length(raw_exception_outputs) == 2
    @test any(failure -> failure.category === :COMPARISON_EXCEPTION,
              point_exceptions.results[1].failures)
    @test !any(failure -> failure.category === :COMPARISON_EXCEPTION,
               point_exceptions.results[2].failures)

    finite_above_one = merge(s1_test_output(boundary_coordinate;
        expected_beyond_grid_nan=false, observed_beyond_grid_nan=false),
        (y=nextfloat(1.0),))
    above_check = S3._s1_local_boundary_check!(finite_above_one, :above,
        :julia, false, NamedTuple[], NamedTuple[])
    @test above_check
end

@testset "CYAX-0252 PyCall 1.96.4 static API and load order" begin
    harness_path = joinpath(@__DIR__, "..", "scripts", "cyax252_step3",
                            "superrad_pycall_harness.jl")
    harness_source = read(harness_path, String)
    prepare_path = joinpath(@__DIR__, "..", "scripts", "cyax252_step3",
                            "prepare_pycall_validation.jl")
    prepare_source = read(prepare_path, String)
    @test !occursin(r"\brm\s*\(", prepare_source)
    prepare_scratch_check = findfirst(
        "isempty(strip(_CYAX252_EXPLICIT_SCRATCH))", prepare_source)
    prepare_step3_include = findfirst("include(\"step3.jl\")", prepare_source)
    @test prepare_scratch_check !== nothing
    @test prepare_step3_include !== nothing
    if !isnothing(prepare_scratch_check) && !isnothing(prepare_step3_include)
        @test first(prepare_scratch_check) < first(prepare_step3_include)
    end

    frozen_launcher_path = joinpath(@__DIR__, "..", "scripts", "cyax252_step3",
        "run_superrad_pycall_validation_frozen.jl")
    frozen_launcher_source = read(frozen_launcher_path, String)
    required_env_marker = findfirst("const _CYAX252_FROZEN_REQUIRED_ENV",
                                    frozen_launcher_source)
    required_env_loop = findfirst("for name in _CYAX252_FROZEN_REQUIRED_ENV",
                                  frozen_launcher_source)
    input_file_check = findfirst("isfile(ENV[name])", frozen_launcher_source)
    candidate_scratch_check = findfirst(
        "_cyax252_is_within(_CYAX252_FROZEN_SCRATCH_CANDIDATE",
        frozen_launcher_source)
    scratch_create = findfirst("mkpath(_CYAX252_FROZEN_SCRATCH_CANDIDATE)",
                               frozen_launcher_source)
    prepare_include = findfirst("include(\"prepare_pycall_validation.jl\")",
                                frozen_launcher_source)
    @test all(value -> !isnothing(value),
        (required_env_marker, required_env_loop,
        input_file_check, candidate_scratch_check, scratch_create, prepare_include))
    if all(value -> !isnothing(value),
           (required_env_marker, required_env_loop, input_file_check,
            candidate_scratch_check, scratch_create, prepare_include))
        @test first(required_env_marker) < first(required_env_loop) < first(prepare_include)
        @test first(input_file_check) < first(prepare_include)
        @test first(candidate_scratch_check) < first(scratch_create) <
              first(prepare_include)
    end
    for required_name in ("CYAX252_STEP3_TMPDIR",
                          "CYAX252_SUPERRAD_WHEEL_PATH",
                          "CYAX252_SUPERRAD_SELECTION_IDENTITY_PATH",
                          "CYAX252_SUPERRAD_PUBLIC_SAMPLE_PATH",
                          "JULIA_LOAD_PATH", "JULIA_DEPOT_PATH", "PATH")
        @test occursin(string('"', required_name, '"'), frozen_launcher_source)
    end
    @test occursin("--compiled-modules=strict", frozen_launcher_source)
    @test occursin("@:@v#.#:@stdlib", frozen_launcher_source)
    @test occursin("fresh empty scratch directory", frozen_launcher_source)
    @test occursin("comparison_start", frozen_launcher_source)
    @test occursin("_cyax252_frozen_result_summary", frozen_launcher_source)
    @test !occursin("show(stdout, MIME(\"text/plain\")", frozen_launcher_source)
    @test occursin("boundary_binding=:shared_hull", frozen_launcher_source)
    @test occursin("boundary_evidence=CYAX252_FROZEN_BOUNDARY_EVIDENCE",
                   frozen_launcher_source)
    @test occursin("decompress_zstd=_cyax252_frozen_zstd_decompress",
                   frozen_launcher_source)
    prepare_script_path = joinpath(@__DIR__, "..", "scripts", "cyax252_step3",
                                   "prepare_pycall_validation.jl")
    prepare_script_source = read(prepare_script_path, String)
    @test occursin("mktempdir(abspath(normpath(String(scratch_root)))",
                   prepare_script_source)
    @test occursin("prefix=\"superrad-validation-session-\", cleanup=false",
                   prepare_script_source)

    pycall_names = Set(String(match.captures[1]) for match in
        eachmatch(r"PyCall[.]([A-Za-z_][A-Za-z_0-9]*)", harness_source))
    pinned_api_names = Set(("PyObject", "python", "pycall", "pyimport",
                            "current_python"))
    @test !isempty(pycall_names)
    @test isempty(setdiff(pycall_names, pinned_api_names))
    @test !occursin("PyCall.pygetattr", harness_source)
    @test !occursin("PyCall.pyconvert", harness_source)

    Base.include(Cyax252PyCallHarnessLoadStub, harness_path)
    @test isdefined(Cyax252PyCallHarnessLoadStub, :SUPERRAD_VALIDATION_OUTPUT_FIELDS)
    @test isdefined(Cyax252PyCallHarnessLoadStub, :superrad_pycall_runtime_identity)
    @test isdefined(Cyax252PyCallHarnessLoadStub, :superrad_pycall_source_identity)
    @test isdefined(Cyax252PyCallHarnessLoadStub, :superrad_pycall_package_identity)
    @test isdefined(Cyax252PyCallHarnessLoadStub, :_superrad_julia_boundary_expectation)
    @test isdefined(Cyax252PyCallHarnessLoadStub, :superrad_pycall_reference_session_factory)
    @test isdefined(Cyax252PyCallHarnessLoadStub, :superrad_pycall_validation_output)
    @test isdefined(Cyax252PyCallHarnessLoadStub, :superrad_julia_validation_output)
    @test isdefined(Cyax252PyCallHarnessLoadStub, :superrad_pycall_scratch_writers)
    @test Cyax252PyCallHarnessLoadStub.PyCall.python === :stubbed_python
    manifest_bytes = Vector{UInt8}(codeunits("manifest_format = \"2.0\"\n"))
    manifest_bytes_before = copy(manifest_bytes)
    manifest_sha256_before = bytes2hex(SHA.sha256(manifest_bytes_before))
    parsed_manifest =
        Cyax252PyCallHarnessLoadStub._superrad_parse_manifest_bytes(manifest_bytes)
    @test parsed_manifest["manifest_format"] == "2.0"
    @test manifest_bytes == manifest_bytes_before
    @test bytes2hex(SHA.sha256(manifest_bytes)) == manifest_sha256_before
    fit_operand_source = split(harness_source,
        "function _superrad_pycall_fit_operands", limit=2)[2]
    fit_operand_source = split(fit_operand_source,
        "function superrad_pycall_validation_output", limit=2)[1]
    @test occursin("h = sqrt(one_minus_spin_squared)", fit_operand_source)
    @test occursin("_superrad_float64_pow(spin, 2.0)", fit_operand_source)
    @test !occursin("numpy.sqrt", fit_operand_source)
    @test occursin("map_published_operands", read(joinpath(@__DIR__, "..",
        "scripts", "cyax252_step3", "superrad.jl"), String))
    @test !occursin("map_reference_operands", read(joinpath(@__DIR__, "..",
        "scripts", "cyax252_step3", "superrad.jl"), String))
    @test S3.SUPERRAD_SCIPY_SOURCE_RECEIPT_SHA256 ==
          "db644d36380ae3ccbf53ac4aa7708d08e4d4d52c4766a009ca32694948a88bd4"
    @test S3.SUPERRAD_SCIPY_INTERPND_SHA256 ==
          "7db9df321a186c0230039fd535297cc2c11b32a14461a1db213b0262eb682bc5"
    @test S3.SUPERRAD_SCIPY_QHULL_SOURCE_SHA256 ==
          "61690c3333cfbac03714446c6c5d58e6fa895e5c9f8d251b8c9d2cee653e6c7a"
    mktempdir(CYAX252_TEST_TMPDIR) do directory
        extension = joinpath(directory, "_qhull.synthetic.so")
        license = joinpath(directory, "COPYING_QHULL.txt")
        write(extension, UInt8[0x00; codeunits(
            "qhull_r 8.0.2 (2020.2.r 2020/08/31)"); 0x00])
        write(license, "synthetic Qhull license identity")
        identity = Cyax252PyCallHarnessLoadStub._superrad_qhull_artifact_identity(
            extension, license)
        @test identity.classification == "INFERENCE"
        @test occursin("8.0.2 (2020.2.r 2020/08/31)", identity.version)
        @test identity.extension_sha256 == bytes2hex(SHA.sha256(read(extension)))
        @test identity.license_sha256 == bytes2hex(SHA.sha256(read(license)))
    end
end

@testset "CYAX-0252 PyCall behavioural boundary and plain geometry custody" begin
    harness = Cyax252PyCallHarnessLoadStub
    bridge_s3 = harness.Cyax252Step3
    py = harness.PyCall
    cyax252_py_numpy!()

    semantics = cyax252_pyobject(points=Float64[0 0; 1 0], shape=(2, 2))
    @test getproperty(semantics, :points) isa Matrix{Float64}
    raw_points = getproperty(semantics, "points")
    @test raw_points isa py.PyObject
    @test convert(Matrix{Float64}, raw_points) == Float64[0 0; 1 0]
    @test convert(Vector{Int}, getproperty(semantics, "shape")) == [2, 2]

    coordinate = (id="synthetic-pycall-fit", alpha=0.03, spin=0.7,
                  mu_eV=0.003, rg_eV_inverse=10.0)
    superrad_map = S3.superrad_y(coordinate.alpha, coordinate.spin)
    y_function = (m, alpha, spin) ->
        (superrad_map.y, superrad_map.L, superrad_map.omega_h)
    omega_real = (m, alpha, spin, cloud_mass) -> 0.2
    omega_imag = (m, alpha, spin) -> 0.05
    default_instance = cyax252_pyobject(
        _y=y_function, _maxalphaInterp=(m, alpha) -> alpha < 0.18,
        omega_real=omega_real, omega_imag=omega_imag, _aswitchval=0.6)
    forced_fit = cyax252_pyobject(
        _y=y_function, omega_real=omega_real, omega_imag=omega_imag,
        _bmat1=zeros(4, 3), _cmat1=zeros(4, 3), _aswitchval=1.0)
    output = harness.superrad_pycall_validation_output(
        default_instance, forced_fit, coordinate)
    @test output.branch === :fit
    @test output.fit_valid
    @test output.r == 0.2 && output.j == 0.05
    @test output.map_operands == superrad_map.map_operands
    @test output.fit_operands.provenance == (
        O="SuperRad", r_fit="SuperRad", j_fit="SuperRad",
        P="Julia-computed", B="Julia-computed", g="Julia-computed",
        alpha9="Julia-computed")
    serialized_fit_operands = S3._superrad_json_safe(output.fit_operands)
    @test serialized_fit_operands.provenance.P == "Julia-computed"
    @test serialized_fit_operands.provenance.alpha9 == "Julia-computed"
    @test output.saturation_strip ==
          S3._saturation_strip(superrad_map.omega_h, output.r)

    mktempdir(CYAX252_TEST_TMPDIR) do directory
        wheel_path = joinpath(@__DIR__, "..", "validation", "superrad-0.3.0",
                              "superrad-0.3.0-py3-none-any.whl")
        package_root = realpath(joinpath(@__DIR__, "..", "validation",
            "superrad-0.3.0", "unpacked", "superrad"))
        python_root = joinpath(directory, "python")
        numpy_path = joinpath(python_root, "numpy", "__init__.py")
        scipy_path = joinpath(python_root, "scipy", "__init__.py")
        executable = joinpath(python_root, "python")
        qhull_directory = joinpath(python_root, "scipy", "spatial", "qhull_src")
        qhull_path = joinpath(qhull_directory, "_qhull.synthetic.so")
        license_path = joinpath(qhull_directory, "COPYING_QHULL.txt")
        mkpath(dirname(numpy_path))
        mkpath(qhull_directory)
        write(numpy_path, "synthetic numpy module")
        write(scipy_path, "synthetic scipy module")
        write(executable, "synthetic python executable")
        write(qhull_path, "qhull_r 8.0.2 (2020.2.r 2020/08/31)")
        write(license_path, "synthetic Qhull license")
        imports = py.imports
        imports["superrad.rel_sca_cloud"] = cyax252_pyobject(
            __file__=joinpath(package_root, "rel_sca_cloud.py"))
        imports["numpy"] = cyax252_pyobject(__file__=numpy_path,
                                             __version__="2.synthetic")
        imports["scipy"] = cyax252_pyobject(__file__=scipy_path,
            __version__=S3.SUPERRAD_SCIPY_VERSION)
        imports["sys"] = cyax252_pyobject(executable=executable,
                                           version="3.11.synthetic")
        imports["importlib.metadata"] = cyax252_pyobject(
            version=name -> "0.3.0")
        imports["scipy.spatial._qhull"] = cyax252_pyobject(__file__=qhull_path)
        pythonpath = "synthetic-pythonpath-entry"
        launcher_identity = (
            wheel_sha256=S3.SUPERRAD_WHEEL_SHA256,
            pythonpath_after_sha256=bytes2hex(SHA.sha256(codeunits(pythonpath))),
            package_root)
        runtime_identity = harness.superrad_pycall_runtime_identity(
            pyimport_fn=name -> imports[String(name)],
            pycall_fn=py.pycall, launcher_identity=launcher_identity,
            pythonpath=pythonpath, wheel_path=wheel_path)
        missing_runtime_identity_keys = filter(
            key -> !hasproperty(runtime_identity, key),
            S3._SUPERRAD_RUNTIME_IDENTITY_REQUIRED_KEYS)
        @test isempty(missing_runtime_identity_keys)
        @test runtime_identity.superrad_version == "0.3.0"
        @test runtime_identity.python_version == "3.11.synthetic"
        @test runtime_identity.scipy_version == S3.SUPERRAD_SCIPY_VERSION
        @test runtime_identity.libm_identity == S3.superrad_libm_identity()
        @test runtime_identity.libm_identity.symbol == "pow"
        @test !isempty(runtime_identity.libm_identity.path)
        @test runtime_identity.scipy_source_receipt == (
            receipt_sha256=S3.SUPERRAD_SCIPY_SOURCE_RECEIPT_SHA256,
            sdist_sha256=S3.SUPERRAD_SCIPY_SDIST_SHA256,
            interpnd_sha256=S3.SUPERRAD_SCIPY_INTERPND_SHA256,
            qhull_source_sha256=S3.SUPERRAD_SCIPY_QHULL_SOURCE_SHA256,
            interpnd_locators="_interpnd.pyx:154,181-189,325-333,353-365",
            qhull_locators="_qhull.pyx:1155-1197,1302-1371,1428-1472,1536,1554-1583,1937-1939")
        @test runtime_identity.qhull_identity.classification == "INFERENCE"
        @test runtime_identity.launcher_identity === launcher_identity
    end
    cyax252_py_numpy!()

    points = Float64[0 0; 1 0; 1 1; 0 1]
    simplices = Int64[0 1 2; 0 2 3]
    prototype = bridge_s3.parse_superrad_triangulation(
        bridge_s3.encode_superrad_triangulation(:wr, points, simplices);
        expected_role=:wr)
    scipy_neighbors = map(index -> index == 0 ? -1 : index - 1,
                          prototype.neighbors)
    wr_values, wi_values = [0.1, 0.2, 0.3, 0.4], [-1.0, -2.0, -3.0, -4.0]
    grid = bridge_s3.SuperRadGridData(copy(points[:, 1]), copy(points[:, 2]),
        wr_values, wi_values, repeat("a", 64),
        bridge_s3._ordered_superrad_grid_sha256(
            copy(points[:, 1]), copy(points[:, 2]), wr_values, wi_values),
        bridge_s3.SUPERRAD_GRID_SHAPE)

    make_interpolator = function (ordinates; neighbors=scipy_neighbors)
        triangulation = cyax252_pyobject(
            points=copy(points), simplices=copy(simplices),
            neighbors=copy(neighbors), coplanar=zeros(Int64, 0, 3),
            transform=ones(Float64, 2, 3, 2),
            vertex_to_simplex=Int64[0, 0, 0, 1], nsimplex=2, ndim=2)
        return cyax252_pyobject(values=copy(ordinates), tri=triangulation)
    end
    instance = cyax252_pyobject(_f1wr=make_interpolator(wr_values),
                                _f1wi=make_interpolator(wi_values))
    reference_identity = (source_sha256=repeat("f", 64),
        python_version="3.11.synthetic", numpy_version="2.synthetic",
        scipy_version=S3.SUPERRAD_SCIPY_VERSION,
        qhull_version="Qhull 8.0.2 synthetic", qhull_options="Qbb Qc Qz Q12 Qt")
    mktempdir(CYAX252_TEST_TMPDIR) do directory
        writers = harness.superrad_pycall_scratch_writers(directory)
        record_stage = cyax252_test_stage_recorder(writers)
        extracted = harness.extract_superrad_pycall_geometry(
            instance, grid; reference_identity, boundary_binding=:shared_hull,
            boundary_evidence="synthetic source-bound shared-hull fixture",
            asset_writer=writers.asset_writer, asset_reader=writers.asset_reader,
            record_stage)
        @test extracted.triangulations.boundary_binding === :shared_hull
        @test Set(keys(extracted.asset_copies)) == Set((:wr, :wi))
        @test extracted.payloads.wr.inventory.neighbors == scipy_neighbors
        @test extracted.payloads.wr.julia_inventory.neighbors ==
              prototype.neighbors
        plain = harness.plain_superrad_pycall_geometry(extracted)
        verified = harness.verify_superrad_pycall_geometry_copies(
            extracted, plain, extracted.asset_copies, grid)
        @test Set(keys(verified.identities)) == Set((:wr, :wi))
        @test all(payload -> payload.content_length == length(payload.bytes),
                  values(plain))

        local_boundary_expectation = harness._superrad_julia_boundary_expectation
        boundary_coordinate = (id="map-boundary-local-locator",
            alpha=0.1, spin=0.7, mu_eV=0.003, rg_eV_inverse=10.0)
        @test !local_boundary_expectation(grid, verified.triangulations,
            boundary_coordinate, (y=1.0,))
        @test local_boundary_expectation(grid, verified.triangulations,
            boundary_coordinate,
            (y=1.0 + 2 * S3.SUPERRAD_FIND_SIMPLEX_TOLERANCE,))

        inside_boundary = s1_test_output(boundary_coordinate;
            expected_beyond_grid_nan=false, observed_beyond_grid_nan=false)
        inside_boundary = merge(inside_boundary, (y=1.0,))
        observed_outside_boundary = s1_test_output(boundary_coordinate;
            expected_beyond_grid_nan=true, observed_beyond_grid_nan=true)
        observed_outside_boundary = merge(observed_outside_boundary,
            (y=nextfloat(1.0), I_r=NaN, I_i=NaN, r=nothing, j=nothing,
             omega_r_eV=nothing, w_eV=nothing, status=:NON_SUPERRADIANT,
             saturation_strip=nothing, non_superradiant=true,
             domain_status=:outside_y_gt_one))
        raw_boundary_outputs = NamedTuple[]
        boundary_expectations = NamedTuple[]
        boundary_comparison = S3.compare_superrad_batch(
            [merge(boundary_coordinate, (id="map-boundary-local-locator",))],
            _ -> inside_boundary, _ -> observed_outside_boundary;
            collision_guard=_ -> true,
            reference_boundary_expectation=(coordinate, values) ->
                local_boundary_expectation(grid, verified.triangulations,
                                           coordinate, values),
            record_boundary_expectation=record ->
                push!(boundary_expectations, record),
            record_point=record -> push!(raw_boundary_outputs, record))
        @test length(raw_boundary_outputs) == 1
        @test raw_boundary_outputs[1].reference.value.expected_beyond_grid_nan
        @test only(boundary_expectations).expected_beyond_grid_nan === false
        @test boundary_comparison.results[1].reference_values.expected_beyond_grid_nan ===
              false
        @test !boundary_comparison.results[1].boundary_split.split
        @test only(filter(check -> check.field === :boundary_split,
                          boundary_comparison.results[1].s1_checks)).status ===
              :REJECTED
        @test only(filter(check -> check.field === :r,
                          boundary_comparison.results[1].s1_checks)).status ===
              :NOT_APPLICABLE
        @test only(filter(check -> check.field === :grid_intermediates,
                          boundary_comparison.results[1].s1_checks)).status ===
              :NOT_APPLICABLE
        @test any(check -> check.field === :fit_r,
                  boundary_comparison.results[1].s1_checks)
        @test any(check -> check.field === :L,
                  boundary_comparison.results[1].s1_checks)

        stage_documents = [S3.parse_step3_json(read(joinpath(writers.stage_directory, file)))
            for file in readdir(writers.stage_directory)]
        @test any(document -> document["stage"] == "geometry_inventories" &&
                             haskey(document["payload"], "reference") &&
                             haskey(document["payload"], "julia"), stage_documents)
        @test any(document -> document["stage"] == "geometry_asset" &&
                             document["payload"]["content_sha256"] ==
                                 plain[:wr].content_sha256, stage_documents)
    end

    bad_neighbors = copy(scipy_neighbors)
    bad_neighbors[1, 1] = 0 # Valid SciPy index encoding, but wrong hull adjacency.
    bad_instance = cyax252_pyobject(
        _f1wr=make_interpolator(wr_values; neighbors=bad_neighbors),
        _f1wi=make_interpolator(wi_values))
    mktempdir(CYAX252_TEST_TMPDIR) do directory
        writers = harness.superrad_pycall_scratch_writers(directory)
        record_stage = cyax252_test_stage_recorder(writers)
        failure = try
            harness.extract_superrad_pycall_geometry(
                bad_instance, grid; reference_identity,
                boundary_binding=:shared_hull,
                boundary_evidence="synthetic source-bound shared-hull fixture",
                asset_writer=writers.asset_writer,
                asset_reader=writers.asset_reader, record_stage)
            nothing
        catch err
            err
        end
        @test failure isa bridge_s3.Step3Error
        @test failure.category == :SUPERRAD_INVENTORY_MISMATCH
        stage_files = readdir(writers.stage_directory)
        @test any(occursin("geometry_inventories", file) for file in stage_files)
        @test any(occursin("geometry_asset", file) for file in stage_files)
        @test !any(occursin("inventory_verification", file) for file in stage_files)
        @test length(readdir(writers.ledger_directory)) == 1
        @test length(readdir(writers.code_directory)) == 1
    end
end

@testset "CYAX-0252 PyCall geometry inventories at reference scale" begin
    harness = Cyax252PyCallHarnessLoadStub
    bridge_s3 = harness.Cyax252Step3
    cyax252_py_numpy!()

    axis_count = 320
    y_axis = collect(range(0.0, 1.0; length=axis_count))
    spin_axis = collect(range(0.6, 0.995; length=axis_count))
    points = Matrix{Float64}(undef, axis_count^2, 2)
    point_row(i, j) = Int64((j - 1) * axis_count + i - 1)
    inward_offset = 1e-5
    point_index = 0
    for j in 1:axis_count, i in 1:axis_count
        point_index += 1
        y, spin = y_axis[i], spin_axis[j]
        corner = i in (1, axis_count) && j in (1, axis_count)
        if !corner
            i == 1 && (y += inward_offset)
            i == axis_count && (y -= inward_offset)
            j == 1 && (spin += inward_offset)
            j == axis_count && (spin -= inward_offset)
        end
        points[point_index, 1] = y
        points[point_index, 2] = spin
    end

    regular_simplex_count = 2 * (axis_count - 1)^2
    boundary_fill_count = 4 * (axis_count - 2)
    simplex_count = regular_simplex_count + boundary_fill_count
    simplices = Matrix{Int64}(undef, simplex_count, 3)
    simplex_row = 0
    for j in 1:axis_count-1, i in 1:axis_count-1
        p00, p10 = point_row(i, j), point_row(i + 1, j)
        p11, p01 = point_row(i + 1, j + 1), point_row(i, j + 1)
        simplex_row += 1
        simplices[simplex_row, :] .= (p00, p10, p11)
        simplex_row += 1
        simplices[simplex_row, :] .= (p00, p11, p01)
    end
    boundary_paths = (
        [point_row(i, 1) for i in 1:axis_count],
        [point_row(i, axis_count) for i in 1:axis_count],
        [point_row(1, j) for j in 1:axis_count],
        [point_row(axis_count, j) for j in 1:axis_count])
    for path in boundary_paths
        outer_corner = path[1]
        for path_index in 2:length(path)-1
            simplex_row += 1
            inner_left, inner_right = path[path_index], path[path_index + 1]
            ax, ay = points[Int(outer_corner) + 1, :]
            bx, by = points[Int(inner_left) + 1, :]
            cx, cy = points[Int(inner_right) + 1, :]
            signed_area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            signed_area > 0 ?
                (simplices[simplex_row, :] .= (outer_corner, inner_left, inner_right)) :
                (simplices[simplex_row, :] .= (outer_corner, inner_right, inner_left))
        end
    end
    @test simplex_row == simplex_count
    @test simplex_count == 204_794
    @test simplex_count >= 204_000

    neighbors = fill(Int64(-1), simplex_count, 3)
    unmatched_edges = Dict{Tuple{Int64,Int64},Tuple{Int,Int}}()
    paired_edges = Set{Tuple{Int64,Int64}}()
    for row in axes(simplices, 1), opposite in 1:3
        vertices = view(simplices, row, :)
        first_vertex = vertices[mod1(opposite + 1, 3)]
        second_vertex = vertices[mod1(opposite + 2, 3)]
        edge = first_vertex < second_vertex ?
            (first_vertex, second_vertex) : (second_vertex, first_vertex)
        if haskey(unmatched_edges, edge)
            prior_row, prior_opposite = pop!(unmatched_edges, edge)
            neighbors[row, opposite] = prior_row - 1
            neighbors[prior_row, prior_opposite] = row - 1
            push!(paired_edges, edge)
        else
            edge in paired_edges && error("synthetic triangulation has a non-manifold edge")
            unmatched_edges[edge] = (row, opposite)
        end
    end

    grid_y = copy(points[:, 1])
    grid_spin = copy(points[:, 2])
    wr_values = collect(range(1e-4, 2e-4; length=length(grid_y)))
    wi_values = fill(0.01, length(grid_y))
    grid = bridge_s3.SuperRadGridData(grid_y, grid_spin, wr_values, wi_values,
        repeat("a", 64), bridge_s3._ordered_superrad_grid_sha256(
            grid_y, grid_spin, wr_values, wi_values),
        bridge_s3.SUPERRAD_GRID_SHAPE)
    transform = ones(Float64, simplex_count, 3, 2)
    coplanar = zeros(Int64, 0, 3)
    vertex_to_simplex = zeros(Int64, length(grid_y))
    function make_interpolator(ordinates)
        triangulation = cyax252_pyobject(points=copy(points),
            simplices=copy(simplices), neighbors=copy(neighbors),
            coplanar=coplanar,
            transform=copy(transform), vertex_to_simplex=copy(vertex_to_simplex),
            nsimplex=simplex_count, ndim=2)
        return cyax252_pyobject(values=copy(ordinates), tri=triangulation)
    end
    instance = cyax252_pyobject(_f1wr=make_interpolator(wr_values),
                                _f1wi=make_interpolator(wi_values))
    reference_identity = (source_sha256=repeat("f", 64),
        python_version="3.11.synthetic", numpy_version="2.synthetic",
        scipy_version=S3.SUPERRAD_SCIPY_VERSION,
        qhull_version="Qhull 8.0.2 synthetic", qhull_options="Qbb Qc Qz Q12 Qt")

    session_directory = mktempdir(CYAX252_TEST_TMPDIR;
        prefix="i11-reference-scale-", cleanup=false)
    writers = harness.superrad_pycall_scratch_writers(session_directory)
    record_stage = cyax252_test_stage_recorder(writers)
    extracted = harness.extract_superrad_pycall_geometry(
        instance, grid; reference_identity, boundary_binding=:shared_hull,
        boundary_evidence="synthetic reference-scale shared-hull fixture",
        evidence_writer=writers.evidence_writer,
        asset_writer=writers.asset_writer, asset_reader=writers.asset_reader,
        record_stage)
    plain = harness.plain_superrad_pycall_geometry(extracted)
    verified = harness.verify_superrad_pycall_geometry_copies(
        extracted, plain, extracted.asset_copies, grid)

    @test extracted.payloads.wr.point_count == 102_400
    @test extracted.payloads.wr.simplex_count == 204_794
    @test extracted.payloads.wi.simplex_count == 204_794
    @test Set(keys(extracted.asset_copies)) == Set((:wr, :wi))
    @test Set(keys(verified.identities)) == Set((:wr, :wi))
    @test all(identity -> identity.point_count == 102_400 &&
                          identity.simplex_count == 204_794 &&
                          identity.ledger_sha256 == identity.code_sha256,
              values(verified.identities))
    @test all(role -> getproperty(verified.triangulations, role).content_sha256 ==
                      extracted.payloads[role].content_sha256, (:wr, :wi))
    @test all(role -> read(verified.identities[role].ledger_locator) ==
                      read(verified.identities[role].code_locator), (:wr, :wi))
    @test length(readdir(writers.capture_directory)) == 2
    @test length(readdir(writers.ledger_directory)) == 2
    @test length(readdir(writers.code_directory)) == 2
    stage_files = readdir(writers.stage_directory)
    reference_inventory_files = filter(name -> occursin(
        "geometry_reference_inventory", name), stage_files)
    full_inventory_files = filter(name -> occursin(
        "geometry_inventories", name), stage_files)
    @test length(reference_inventory_files) == 2
    @test length(full_inventory_files) == 2
    @test all(name -> filesize(joinpath(writers.stage_directory, name)) > 1_000_000,
              full_inventory_files)
    @test length(unmatched_edges) == 4
end

@testset "CYAX-0252 step 3 preflight records Julia launch context" begin
    context = Cyax252PyCallHarnessLoadStub.superrad_pycall_launch_context()
    @test context.startupfile == Int(Base.JLOptions().startupfile)
    @test context.use_compiled_modules ==
          Int(Base.JLOptions().use_compiled_modules)
    @test context.invocation.julia_command == Tuple(Base.julia_cmd().exec)
    @test context.invocation.active_project ==
          something(Base.active_project(), "")
    @test context.invocation.program_file == PROGRAM_FILE
    @test context.invocation.arguments == Tuple(ARGS)
    @test context.environment.julia_pkg_offline ==
          get(ENV, "JULIA_PKG_OFFLINE", nothing)
    @test context.environment.tmpdir == get(ENV, "TMPDIR", nothing)
    @test context.environment.step3_tmpdir ==
          get(ENV, "CYAX252_STEP3_TMPDIR", nothing)
    @test context.environment.julia_load_path ==
          get(ENV, "JULIA_LOAD_PATH", nothing)
    @test context.environment.julia_depot_path ==
          get(ENV, "JULIA_DEPOT_PATH", nothing)
    @test context.environment.path == get(ENV, "PATH", nothing)
    @test context.environment.pythonpath == get(ENV, "PYTHONPATH", nothing)
    @test context.effective_load_path == Tuple(String.(Base.LOAD_PATH))
    @test context.effective_depot_path == Tuple(String.(Base.DEPOT_PATH))
    @test !isempty(S3._canonical_json_bytes(S3._superrad_json_safe(context)))
end

@testset "CYAX-0252 step 3 private immutable session writers" begin
    harness = Cyax252PyCallHarnessLoadStub
    mktempdir(CYAX252_TEST_TMPDIR) do directory
        writers = harness.superrad_pycall_scratch_writers(directory)
        payload = Vector{UInt8}(codeunits("synthetic geometry"))
        digest = bytes2hex(SHA.sha256(payload))
        copies = writers.asset_writer(:wr, payload, digest, digest)
        @test copies isa NamedTuple
        @test copies.ledger != copies.code
        @test writers.asset_reader(copies.ledger) == payload
        @test writers.asset_reader(copies.code) == payload
        @test bytes2hex(SHA.sha256(read(copies.ledger))) == digest
        @test bytes2hex(SHA.sha256(read(copies.code))) == digest

        body = (schema="cyax252-superrad-session-stage-v1", sequence=1,
                stage="synthetic", status="PASSED",
                predecessor_sha256=repeat("0", 64),
                payload=(fixture="synthetic",))
        record_sha256 = bytes2hex(SHA.sha256(S3._canonical_json_bytes(body)))
        record = merge(body, (record_sha256=record_sha256,))
        record_bytes = S3._canonical_json_bytes(record)
        writers.stage_writer(record, record_bytes)
        stage_path = joinpath(writers.stage_directory, "0001-synthetic.json")
        @test read(stage_path) == record_bytes
        @test_throws harness.Cyax252Step3.Step3Error writers.stage_writer(record, record_bytes)
        mktempdir(dirname(directory)) do outside_directory
            outside = joinpath(outside_directory, "outside-synthetic.bytes")
            write(outside, payload)
            @test_throws harness.Cyax252Step3.Step3Error writers.asset_reader(outside)
        end
    end
end

@testset "CYAX-0252 erratum-1 pair threshold" begin
    @test S3.PAIR_THRESHOLD_ERRATUM_SHA256 ==
          "ad38a2166031906d6060cc70d53e3cae4bc07838d5e5c91175e7541b0d849e82"
    @test S3.PREREGISTERED_NODE_MASS_MSUN == q(1095393879, 100000000)
    @test S3.pair_threshold_n_delta(q(2)) == BigInt(4) * BigInt(10)^74
    expected_n_delta = BigInt(10)^76 *
        (S3.PREREGISTERED_NODE_MASS_MSUN / BigInt(10))^2
    @test S3.pair_threshold_n_delta() == expected_n_delta

    field = Nemo.ArbField(256)
    threshold = S3.pair_threshold_eV(field)
    expected_threshold = log(field(Nemo.QQ(expected_n_delta))) *
        field(Nemo.QQ(BigInt(6582119)//BigInt(10)^22)) /
        field(BigInt(94672800000000))
    @test S3._finite_positive(threshold)
    @test Nemo.contains_zero(threshold - expected_threshold)

    input_mass = q(1)
    input_alpha = q(1, 50)
    input_rg = S3.WP.c13_g_ev_inverse_per_msun() * input_mass
    mu_exact = input_alpha / input_rg
    mu_key = S3.MuKey(mu_exact^25, ["synthetic"], 1)
    mu_field = Nemo.ArbField(192)
    rate_input = S3.rate_input_from_mu_key(
        input_alpha, q(1, 2), mu_field(Nemo.QQ(mu_exact)), mu_key, 1,
        mu_field(1), mu_field(1); mass_msun=input_mass)
    @test rate_input.alpha25 == mu_key.mu25_eV25 * input_rg^25
    @test rate_input.alpha25 == input_alpha^25
    @test_throws ArgumentError S3.rate_input_from_mu_key(
        input_alpha, q(1, 2), mu_field(Nemo.QQ(mu_exact)), mu_key, 1,
        mu_field(1), mu_field(1))
    @test_throws ArgumentError S3.rate_input_from_mu_key(
        q(1, 25), q(1, 2), mu_field(Nemo.QQ(mu_exact)), mu_key, 1,
        mu_field(1), mu_field(1); mass_msun=input_mass)

    grid, node_list = synthetic_grid(BR[q(1, 50), q(1, 25)],
                                     BR[q(3, 5), q(4, 5)])
    contexts = NamedTuple[]
    kernel_job = function (node, job, context)
        push!(contexts, (node=node, context=context))
        return KernelObservation(:ROOT_QUALIFIED, q(1), q(1, 100))
    end
    table = build_r_table(node_list, grid;
        kernel_job,
        builder_identity=repeat("c", 64), kernel_config_identity=repeat("d", 64))
    @test length(contexts) == length(node_list.nodes) * length(S3.KERNEL_JOBS)
    @test all(row -> row.mass_msun == S3.PREREGISTERED_NODE_MASS_MSUN, table.rows)
    @test all(row -> Nemo.overlaps(row.threshold_eV,
                                  S3.pair_threshold_eV(parent(row.threshold_eV))),
              table.rows)
    @test all(record -> Nemo.contains_zero(
                      record.context.mu_eV - S3._node_mu_eV(record.node,
                          record.context.mass_msun, 402)), contexts)
    @test_throws Step3Error build_r_table(node_list, grid;
        mu_for_node=node -> q(1, 100), kernel_job,
        builder_identity=repeat("c", 64), kernel_config_identity=repeat("d", 64))
end

@testset "CYAX-0252 step 3 synthetic R table build and hash-before-use" begin
    grid, node_list = synthetic_grid(BR[q(1, 50), q(1, 25)], BR[q(3, 5), q(4, 5)])
    table, calls = synthetic_table(grid, node_list)
    @test calls[] == 4 * length(node_list.nodes)
    @test all(row -> row.status == :QUALIFIED, table.rows)
    @test all(row -> row.mass_msun == q(1), table.rows)
    @test all(row -> Nemo.contains_zero(row.mu_eV -
        S3._node_mu_eV(row.node, row.mass_msun, 402)), table.rows)
    @test all(row -> row.threshold_eV == q(1, 1000), table.rows)
    @test all(row -> arb_contains_near(row.r_value, q(2)), table.rows)
    @test verify_table(table) == table.sha256

    interpolated = interpolate_r(table, q(3, 100), q(7, 10))
    @test arb_contains_near(interpolated.r, q(2))
    @test Nemo.contains_zero(interpolated.margin)
    @test length(interpolated.vertices) == 4

    push!(table.bytes, 0x00)
    @test_throws Step3Error verify_table(table)
end

@testset "CYAX-0252 step 3 lossless Acb diagnostics" begin
    for bits in (269, 402)
        R = Nemo.ArbField(bits)
        C = Nemo.AcbField(bits)
        large_real = R(Nemo.QQ(BigInt(2)^200 + 1))
        tiny_imag = R(Nemo.QQ(-BigInt(1)//BigInt(2)^240))
        uncertain_real = R(Nemo.QQ(q(1, 3)))
        uncertain_imag = R(Nemo.QQ(q(-1, 7)))
        values = (C(large_real, tiny_imag), C(uncertain_real, uncertain_imag), C(0))
        for value in values
            encoded = S3.canonical_scalar(value)
            @test startswith(encoded, "acb(")
            decoded = S3.parse_canonical_acb(encoded; bits)
            @test S3.canonical_scalar(decoded) == encoded
            @test Nemo.midpoint(real(decoded)) == Nemo.midpoint(real(value))
            @test Nemo.radius(real(decoded)) == Nemo.radius(real(value))
            @test Nemo.midpoint(imag(decoded)) == Nemo.midpoint(imag(value))
            @test Nemo.radius(imag(decoded)) == Nemo.radius(imag(value))
        end
        nested = (omega=first(values), trial=(last(values),))
        nested_text = S3.canonical_scalar(nested)
        @test occursin("acb(", nested_text)
        @test !occursin(string(first(values)), nested_text)
        @test_throws Step3Error S3.parse_canonical_acb("acb(1.0;0.0)"; bits)
    end
end

@testset "CYAX-0252 step 3 toward-zero midpoint rounding" begin
    @test S3._truncate_binary_rational(q(5, 3), 3) == q(3, 2)
    @test S3._truncate_binary_rational(q(-5, 3), 3) == q(-3, 2)
    @test S3._truncate_binary_rational(q(-15, 4), 3) == q(-7, 2)
    @test S3._truncate_binary_rational(q(7, 8), 3) == q(7, 8)

    for bits in (3, 53, 80, 269, 402)
        field = Nemo.ArbField(bits)
        values = (field(Nemo.QQ(q(5, 3))), field(Nemo.QQ(q(-5, 3))),
                  field(Nemo.QQ(q(-15, 4))), field(Nemo.QQ(q(7, 8))),
                  field(Nemo.QQ((BigInt(2)^200 + 1)//BigInt(1))),
                  field(Nemo.QQ(-BigInt(1)//(BigInt(2)^240))),
                  field(Nemo.QQ(q(1, 3))) + field(Nemo.QQ(q(1, 7))))
        for value in values
            midpoint = S3._arb_midpoint_rational(value)
            expected = field(Nemo.QQ(S3._truncate_binary_rational(midpoint, bits)))
            before = S3.canonical_scalar(value)
            observed = S3._point_round(value)
            @test Nemo.is_exact(observed)
            @test Nemo.is_zero(observed - expected)
            @test S3._arb_midpoint_rational(observed) ==
                  S3._truncate_binary_rational(midpoint, bits)
            @test S3.canonical_scalar(value) == before
        end

        complex_field = Nemo.AcbField(bits)
        complex_value = complex_field(first(values), last(values))
        complex_before = S3.canonical_scalar(complex_value)
        expected_complex = complex_field(
            field(Nemo.QQ(S3._truncate_binary_rational(
                S3._arb_midpoint_rational(real(complex_value)), bits))),
            field(Nemo.QQ(S3._truncate_binary_rational(
                S3._arb_midpoint_rational(imag(complex_value)), bits))))
        observed_complex = S3._point_round(complex_value)
        @test Nemo.is_exact(observed_complex)
        @test S3.canonical_scalar(observed_complex) ==
              S3.canonical_scalar(expected_complex)
        @test S3.canonical_scalar(complex_value) == complex_before
    end

    for bits in (3, 269)
        field = Nemo.ArbField(bits)
        wide_field = Nemo.ArbField(bits + 1)
        mantissa = BigInt(2)^(bits + 1) - 1
        for sign in (-1, 1), exponent in (-bits - 7, bits + 11)
            exact = sign * (exponent >= 0 ?
                (mantissa << exponent)//BigInt(1) :
                mantissa//(BigInt(1) << (-exponent)))
            value = wide_field(Nemo.QQ(exact))
            value.parent = field
            original_midpoint = S3._arb_midpoint_rational(value)
            expected_midpoint = S3._truncate_binary_rational(original_midpoint, bits)

            observed = S3._point_round_owned!(value)

            @test observed === value
            @test original_midpoint != expected_midpoint
            @test S3._arb_midpoint_rational(observed) == expected_midpoint
        end
    end
    @test S3.KERNEL_ROUNDING_CONTRACT ==
          "Arb ball arithmetic; midpoint after each operation; ARB_RND=ARF_RND_DOWN"
end

@testset "CYAX-0252 step 3 nonfinite midpoint rounding guard" begin
    field = Nemo.ArbField(80)
    complex_field = Nemo.AcbField(80)
    expected_error = (:ROUNDING_FAILURE, :midpoint,
                      "cannot extract exact Arb midpoint: NONFINITE_SERIALIZATION")

    legacy_signature = function (value)
        err = try
            if value isa Nemo.AcbFieldElem
                S3._midpoint_rational(real(value))
                S3._midpoint_rational(imag(value))
            else
                S3._midpoint_rational(value)
            end
            nothing
        catch err
            err
        end
        @test err isa KernelFailure
        err isa KernelFailure || return nothing
        return (err.category, err.operation, err.detail)
    end
    check_failure = function (operation, expected)
        err = try
            operation()
            nothing
        catch err
            err
        end
        observed = err isa KernelFailure ?
                   (err.category, err.operation, err.detail) : nothing
        @test observed == expected
    end

    arb_values = (field("nan"), field("[3 +/- inf]"), field(1) / field(0))
    for value in arb_values
        expected = legacy_signature(value)
        @test expected == expected_error
        check_failure(() -> S3._point_round(value), expected)
        check_failure(() -> S3._point_round_owned!(parent(value)(value)), expected)
    end

    acb_values = (complex_field(field("nan"), field(1)),
                  complex_field(field(1), field("[3 +/- inf]")))
    for value in acb_values
        expected = legacy_signature(value)
        @test expected == expected_error
        check_failure(() -> S3._point_round(value), expected)
        check_failure(() -> S3._point_round_owned!(parent(value)(value)), expected)
    end

    arb_division = field(1) / field(0)
    acb_division = complex_field(1) / complex_field(0)
    check_failure(() -> S3._kdiv(field(1), field(0)), legacy_signature(arb_division))
    check_failure(() -> S3._kdiv(complex_field(1), complex_field(0)),
                  legacy_signature(acb_division))
end

@testset "CYAX-0252 bounded repeated synthetic kernel jobs" begin
    if get(ENV, "CYAX252_RUN_SYNTHETIC_MEMORY_REGRESSION", "0") != "1"
        @test_skip get(ENV, "CYAX252_RUN_SYNTHETIC_MEMORY_REGRESSION", "0") == "1"
    else
        controls = ((q(2, 125), q(1, 2)), (q(3, 250), q(1, 2)),
                    (q(9, 1000), q(1, 2)), (q(33, 1000), q(73, 100)),
                    (q(57, 1000), q(83, 100)))
        job = last(S3.KERNEL_JOBS)
        GC.gc(true)
        GC.gc(true)
        baseline_live = Base.gc_live_bytes()
        for index in 1:8
            alpha, spin = controls[mod1(index, length(controls))]
            status = let result = S3.solve_kernel_job(
                    S3.KernelInput(q(1), alpha, spin), job)
                result.status
            end
            @test status == :ROOT_QUALIFIED
            GC.gc(true)
            GC.gc(true)
            @test Base.gc_live_bytes() <= baseline_live + 256 * 1024^2
        end
    end
end

@testset "CYAX-0252 step 3 synthetic 20-solve kernel matrix" begin
    if get(ENV, "CYAX252_RUN_SYNTHETIC_KERNEL_MATRIX", "0") != "1"
        @test_skip get(ENV, "CYAX252_RUN_SYNTHETIC_KERNEL_MATRIX", "0") == "1"
    else
        S3 = Cyax252Step3
        mass = q(1)
        synthetic_controls = ((id="K2-A", alpha=q(2, 125), spin=q(1, 2)),
                              (id="K2-B", alpha=q(3, 250), spin=q(1, 2)),
                              (id="K2-C", alpha=q(9, 1000), spin=q(1, 2)),
                              (id="K2-D", alpha=q(33, 1000), spin=q(73, 100)),
                              (id="K2-E", alpha=q(57, 1000), spin=q(83, 100)))
        field = Nemo.ArbField(402)
        runtime_identity = S3.WP.runtime_identity()
        rg_exact = S3.WP.c13_g_ev_inverse_per_msun() * mass
        threshold = S3.pair_threshold_eV(field; mass_msun=mass)
        repo_root = normpath(joinpath(@__DIR__, ".."))
        head_commit = strip(read(`git -C $repo_root rev-parse HEAD`, String))
        source_sha256(path) = bytes2hex(SHA.sha256(read(joinpath(repo_root, path))))
        bound_source_paths = (
            "scripts/cyax252_step3/kernel.jl",
            "scripts/cyax252_step3/core.jl",
            "scripts/cyax252_step3/superrad.jl",
            "scripts/cyax252_step3/superrad_pycall_harness.jl",
            "scripts/cyax252_step3/runtime_env.jl",
            "scripts/cyax252_step3/prepare_pycall_validation.jl",
            "scripts/cyax252_step3/step3.jl",
            "scripts/cyax252_step2a/w_program.jl",
            "test/cyax252_step3.jl")
        bound_source_identities = Tuple((path, source_sha256(path))
                                        for path in bound_source_paths)
        invocation = get(ENV, "CYAX252_K2_INVOCATION", "")
        (!isempty(strip(invocation)) && !occursin(r"[\r\n]", invocation)) ||
            error("set CYAX252_K2_INVOCATION to the exact single-line matrix command")
        completed = Dict{Tuple{BR,BR},Vector{Any}}()
        record_sections = String[
            "# CYAX-0252 K-2 synthetic depth-pair record",
            string("## Run identity\n",
                "- HEAD commit: `", head_commit, "`\n",
                "- Bound source files (repository-relative paths):\n",
                join((string("  - `", path, "` SHA-256 `", digest, "`")
                      for (path, digest) in bound_source_identities), "\n"), "\n",
                "- Julia binary SHA-256: `",
                runtime_identity["julia_binary_sha256"], "`\n",
                "- Julia Manifest.toml SHA-256: `", runtime_identity["manifest_toml_sha256"], "`\n",
                "- Nemo: `", runtime_identity["provider_version"], "` tree `",
                runtime_identity["provider_tree_sha1"], "`\n",
                "- FLINT_jll: `", runtime_identity["flint_jll_version"], "` tree `",
                runtime_identity["flint_jll_tree_sha1"], "`; loaded FLINT SHA-256 `",
                runtime_identity["flint_library_sha256"], "`\n",
                "- Loaded package caches SHA-256: `",
                runtime_identity["loaded_package_caches_sha256"], "`\n",
                "- Invocation SHA-256: `",
                bytes2hex(SHA.sha256(codeunits(invocation))), "`\n",
                "- Run flags: JULIA_PKG_OFFLINE=`", get(ENV, "JULIA_PKG_OFFLINE", ""),
                "`; CYAX252_RUN_SYNTHETIC_KERNEL_MATRIX: `",
                get(ENV, "CYAX252_RUN_SYNTHETIC_KERNEL_MATRIX", ""), "`"),
            "Synthetic only: M=1 M_sun. K2-A/B/C retain the original negative controls at a=0.50 and alpha={0.016,0.012,0.009}. K2-D/E were chosen after K2-A/B/C were inspected, only as software-path checks; they provide no convergence evidence and do not change a threshold. No candidate point, census value, or real evaluation was loaded.",
            "K-2 depth pairs use preregistration v4 line-41: relative W <= 1e-4 OR |2 Delta(W/mu)|/(T/mu) <= 1e-6. K-1 precision pairs retain relative W <= 1e-8. All pairs require real-part relative <= 1e-8, matching nonzero signs.",
            "Erratum-2 S-1 amplification terms apply only to SuperRad j=exp(I_i)(O-r) comparisons and are not applicable to continued-fraction kernel depth pairs."]
        total = 0
        node_results = Dict{String,Any}()
        for control in synthetic_controls
            alpha, spin = control.alpha, control.spin
            input = S3.KernelInput(mass, alpha, spin)
            observations = Any[]
            results = Any[]
            for job in S3.KERNEL_JOBS
                result = S3.solve_kernel_job(input, job)
                push!(results, result)
                push!(observations, S3.kernel_observation(result))
                GC.gc(true)
                total += 1
                if result.status == :ROOT_QUALIFIED
                    @test result.failure === nothing
                    @test result.diagnostics.precision == job.precision
                    @test result.diagnostics.bits == job.bits
                    @test result.diagnostics.depth == job.depth
                    @test result.diagnostics.rounding_contract == S3.KERNEL_ROUNDING_CONTRACT
                    @test result.diagnostics.backend_identity.julia_version == "1.12.6"
                    @test S3.KERNEL_OPERATION_ORDER == result.diagnostics.operation_order
                    @test result.diagnostics.tail_inputs.depth == job.depth
                    @test Nemo.contains_zero(result.diagnostics.gamma_eV - 2 * result.w_eV)
                    @test all(Nemo.isfinite, (
                        result.diagnostics.w_over_mu,
                        result.diagnostics.gamma_eV,
                        result.diagnostics.real_asymptotic,
                        result.diagnostics.growth_carrier_ratio))
                    @test result.diagnostics.backend_identity.julia_version ==
                          runtime_identity["julia_version"]
                    rg = Nemo.ArbField(job.bits)(Nemo.QQ(rg_exact))
                    @test Nemo.contains_zero(result.diagnostics.omega_dimensionless -
                                              rg * result.omega_eV)
                    kernel_alpha = Nemo.ArbField(job.bits)(Nemo.QQ(alpha))
                    @test Nemo.contains_zero(result.diagnostics.w_over_mu -
                        imag(result.diagnostics.omega_dimensionless) / kernel_alpha)
                    kernel_spin = Nemo.ArbField(job.bits)(Nemo.QQ(spin))
                    kernel_mu = kernel_alpha / rg
                    carrier = kernel_spin * kernel_mu * kernel_alpha^8 / 48
                    @test Nemo.contains_zero(result.diagnostics.growth_carrier_ratio -
                                              result.w_eV / carrier)

                    tail_inputs = result.diagnostics.tail_inputs
                    R = Nemo.ArbField(job.bits)
                    direct_tail = -1 + (4 * tail_inputs.b * tail_inputs.q) / sqrt(R(job.depth))
                    direct_tail += (R(3) / 4 +
                        (2 * (tail_inputs.b + 1) * tail_inputs.Omega^2 -
                         (2 * tail_inputs.b + 1) * tail_inputs.U^2) / tail_inputs.q) /
                        job.depth
                    @test Nemo.contains_zero(result.diagnostics.tail - direct_tail)
                else
                    @test result.failure !== nothing
                end
            end
            completed[(alpha, spin)] = results
            for (job_index, result) in enumerate(results)
                job = S3.KERNEL_JOBS[job_index]
                job_line = if result.status === :ROOT_QUALIFIED
                    string("status=ROOT_QUALIFIED; omega_eV=",
                           S3.canonical_scalar(result.omega_eV),
                           "; W_eV=", S3.canonical_scalar(result.w_eV),
                           "; small-alpha diagnostics=",
                           S3._canonical_diagnostics(result.diagnostics), ".")
                else
                    string("status=", result.status, "; failure=", result.failure,
                           "; diagnostics=",
                           S3._canonical_diagnostics(result.diagnostics), ".")
                end
                push!(record_sections, string(
                    "### ", control.id, " job ", job_index,
                    " (precision=", job.precision, ", bits=", job.bits,
                    ", depth=", job.depth, ")\n- ", job_line))
            end
            node = TensorNode(string("synthetic-", control.id), alpha, spin)
            mu = Nemo.ArbField(402)(Nemo.QQ(alpha / rg_exact))
            node_result = S3._node_result(node, mass, mu, threshold, observations, field)
            node_results[control.id] = node_result
            @test length(node_result.pairs) == 4
            @test [(pair.left_job, pair.right_job, pair.kind) for pair in node_result.pairs] ==
                  [(1, 3, :precision), (2, 4, :precision),
                   (1, 2, :depth), (3, 4, :depth)]
            all_pairs_passed = all(pair -> pair.status == :passed, node_result.pairs)
            @test node_result.status ==
                  (all_pairs_passed ? :QUALIFIED : :REFERENCE_LIMITED)
            @test all_pairs_passed || node_result.failure ==
                  first(pair.detail for pair in node_result.pairs if pair.status != :passed)
            println("K2 synthetic control=", control.id,
                    " alpha=", S3.rational_text(alpha),
                    " spin=", S3.rational_text(spin),
                    " node_status=", node_result.status,
                    " pair_checks=", [(pair.kind, pair.status, pair.detail)
                                       for pair in node_result.pairs])
            mu_pair = field(Nemo.QQ(alpha / rg_exact))
            for pair in node_result.pairs
                if pair.status === :unavailable
                    push!(record_sections, string(
                        "## ", control.id, ", ", pair.kind, " jobs ",
                        pair.left_job, "/", pair.right_job, ", depth ",
                        S3.KERNEL_JOBS[pair.left_job].depth, "/",
                        S3.KERNEL_JOBS[pair.right_job].depth, "\n",
                        "- Mass: 1 M_sun; spin: ", S3.rational_text(spin),
                        "; alpha: ", S3.rational_text(alpha),
                        " (dimensionless); mu: ", S3.canonical_scalar(mu_pair),
                        " eV; T: ", S3.canonical_scalar(pair.scaled_denominator_eV),
                        " eV.\n- Pair status=unavailable; detail=", pair.detail, "."))
                    continue
                end
                left_result = results[pair.left_job]
                right_result = results[pair.right_job]
                if !hasproperty(pair, :relative_w) ||
                   !hasproperty(pair, :threshold_scaled)
                    push!(record_sections, string(
                        "## ", control.id, ", ", pair.kind, " jobs ",
                        pair.left_job, "/", pair.right_job, ", depth ",
                        S3.KERNEL_JOBS[pair.left_job].depth, "/",
                        S3.KERNEL_JOBS[pair.right_job].depth, "\n",
                        "- Mass: 1 M_sun; spin: ", S3.rational_text(spin),
                        "; alpha: ", S3.rational_text(alpha),
                        "; mu: ", S3.canonical_scalar(mu_pair),
                        " eV; T: ", S3.canonical_scalar(pair.scaled_denominator_eV),
                        " eV.\n- Root left/right: ",
                        S3.canonical_scalar(left_result.omega_eV), " / ",
                        S3.canonical_scalar(right_result.omega_eV),
                        ".\n- Pair status=", pair.status,
                        "; detail=", pair.detail, "."))
                    continue
                end
                direct_scaled = abs(2 * (pair.left_w_eV / mu_pair -
                                         pair.right_w_eV / mu_pair)) /
                               (pair.scaled_denominator_eV / mu_pair)
                @test Nemo.contains_zero(direct_scaled - pair.threshold_scaled)
                left_sign = Nemo.is_positive(pair.left_w_eV) ? "+" :
                            Nemo.is_negative(pair.left_w_eV) ? "-" : "uncertain"
                right_sign = Nemo.is_positive(pair.right_w_eV) ? "+" :
                             Nemo.is_negative(pair.right_w_eV) ? "-" : "uncertain"
                section = string(
                    "## ", control.id, ", ", pair.kind, " pair, jobs ",
                    pair.left_job, "/", pair.right_job, ", depth ",
                    S3.KERNEL_JOBS[pair.left_job].depth, "/",
                    S3.KERNEL_JOBS[pair.right_job].depth, "\n",
                    "- Mass: 1 M_sun; spin: ", S3.rational_text(spin),
                    "; alpha: ",
                    S3.rational_text(alpha), " (dimensionless).\n",
                    "- mu: ", S3.canonical_scalar(mu_pair),
                    " eV; T: ", S3.canonical_scalar(pair.scaled_denominator_eV),
                    " eV; frequencies and W are in eV.\n",
                    "- Root left: ", S3.canonical_scalar(left_result.omega_eV), "\n",
                    "- Root right: ", S3.canonical_scalar(right_result.omega_eV), "\n",
                    "- W left/right: ", S3.canonical_scalar(pair.left_w_eV),
                    " / ", S3.canonical_scalar(pair.right_w_eV), "\n",
                    "- |Delta omega|: ",
                    S3.canonical_scalar(S3._kabs(left_result.omega_eV -
                                                  right_result.omega_eV)),
                    " eV; |Delta W|: ", S3.canonical_scalar(pair.w_numerator_eV),
                    " eV.\n",
                    pair.kind === :depth ? "- v4 line-41 depth relative-W clause: " :
                                            "- K-1 precision relative-W clause: ",
                    S3.canonical_scalar(pair.relative_w),
                    " <= ", S3.canonical_scalar(pair.w_relative_limit), "; outcome=",
                    Nemo.is_nonnegative(pair.w_relative_limit - pair.relative_w), "\n",
                    pair.kind === :depth ? "- v4 line-41 threshold-scaled clause |2 Delta(W/mu)|/(T/mu): " :
                                            "- Precision-pair threshold-scaled diagnostic (not a K-1 acceptance clause): ",
                    "|2 Delta(W/mu)|/(T/mu)=",
                    S3.canonical_scalar(direct_scaled), " <= ",
                    S3.canonical_scalar(pair.threshold_scaled_limit), "; equivalent stored 2|Delta W|/T=",
                    S3.canonical_scalar(pair.threshold_scaled), "; outcome=",
                    Nemo.is_nonnegative(pair.threshold_scaled_limit - direct_scaled), "\n",
                    "- Real-part relative check: ",
                    S3.canonical_scalar(pair.relative_real), " <= ",
                    S3.canonical_scalar(pair.real_limit), "; outcome=",
                    Nemo.is_nonnegative(pair.real_limit - pair.relative_real), "\n",
                    "- W signs: ", left_sign, "/", right_sign,
                    "; contains zero: ", Nemo.contains_zero(pair.left_w_eV), "/",
                    Nemo.contains_zero(pair.right_w_eV), "; pair status=",
                    pair.status, "; detail=", pair.detail, ".")
                push!(record_sections, section)
            end
        end
        @test total == 20
        @test length(completed) == 5
        positive_qualified = any(node_results[id].status === :QUALIFIED
                                 for id in ("K2-D", "K2-E"))
        push!(record_sections, string(
            "## Positive-path coverage\n",
            "K2-D status=", node_results["K2-D"].status,
            "; K2-E status=", node_results["K2-E"].status,
            "; coverage=", positive_qualified ? "VERIFIED" : "UNVERIFIED",
            ". No further point search was performed."))
        record_path = get(ENV, "CYAX252_K2_RECORD_PATH", "")
        if !isempty(record_path)
            mkpath(dirname(record_path))
            open(record_path, "w") do io
                write(io, join(record_sections, "\n\n"), "\n")
            end
        end

        synthetic_seed = function (runtime; kwargs...)
            throw(S3.WP.Step2aError("SYNTHETIC_UNAVAILABLE", "fixture seed failure";
                                    stage="synthetic"))
        end
        unavailable = S3.solve_kernel_job(
            S3.KernelInput(mass, first(synthetic_controls).alpha,
                           first(synthetic_controls).spin), first(S3.KERNEL_JOBS);
            seed_function=synthetic_seed)
        @test unavailable.status == :SEED_UNAVAILABLE
        @test unavailable.failure == :SEED_UNAVAILABLE
        @test unavailable.diagnostics.operation == :nlo_seed
    end
end

@testset "CYAX-0252 synthetic kernel mass-rescaling invariance" begin
    if Base.JLOptions().use_compiled_modules == 3
        control = (alpha=q(57, 1000), spin=q(83, 100))
        mass = q(1)
        job = first(S3.KERNEL_JOBS)
        base = S3.solve_kernel_job(
            S3.KernelInput(mass, control.alpha, control.spin), job)
        rescaled = S3.solve_kernel_job(
            S3.KernelInput(2 * mass, control.alpha, control.spin), job)
        @test base.status === :ROOT_QUALIFIED
        @test rescaled.status === :ROOT_QUALIFIED
        if base.status === :ROOT_QUALIFIED && rescaled.status === :ROOT_QUALIFIED
            alpha = Nemo.ArbField(job.bits)(Nemo.QQ(control.alpha))
            @test Nemo.contains_zero(base.diagnostics.w_over_mu -
                imag(base.diagnostics.omega_dimensionless) / alpha)
            @test Nemo.contains_zero(rescaled.diagnostics.w_over_mu -
                imag(rescaled.diagnostics.omega_dimensionless) / alpha)
            @test Nemo.contains_zero(base.diagnostics.omega_dimensionless -
                                     rescaled.diagnostics.omega_dimensionless)
            @test Nemo.contains_zero(base.diagnostics.w_over_mu -
                                     rescaled.diagnostics.w_over_mu)
            @test Nemo.contains_zero(2 * rescaled.omega_eV - base.omega_eV)
            @test Nemo.contains_zero(2 * rescaled.w_eV - base.w_eV)
        end
    else
        # This kernel regression needs the same runtime as the commissioned
        # validation session. Keep it visible but skipped in other invocations.
        @test_skip Base.JLOptions().use_compiled_modules == 3
    end
end

@testset "CYAX-0252 step 3 job-pair convergence screens" begin
    field = Nemo.ArbField(192)
    qualified(omega_r, w) = KernelObservation(:ROOT_QUALIFIED, omega_r, w)

    relative_pair = S3._pair_check(1, 2, :precision,
        qualified(q(1), q(1)), qualified(q(1) + q(1, 10^12), q(1) + q(1, 10^10)),
        field, q(1))
    @test relative_pair.status == :passed
    @test relative_pair.accepted_clause == :relative

    scaled_pair = S3._pair_check(1, 2, :depth,
        qualified(q(1), q(1)), qualified(q(1) + q(1, 10^8), q(101, 100)),
        field, q(40000))
    @test scaled_pair.status == :passed
    @test scaled_pair.accepted_clause == :threshold_scaled
    @test Nemo.contains_zero(scaled_pair.scaled_numerator_eV - field(Nemo.QQ(q(1, 50))))
    @test Nemo.contains_zero(scaled_pair.scaled_denominator_eV - field(40000))
    @test Nemo.contains_zero(scaled_pair.threshold_scaled - field(Nemo.QQ(q(1, 2_000_000))))

    zero_growth = S3._pair_check(1, 2, :depth,
        qualified(q(1), q(0)), qualified(q(1), q(1)), field, q(1))
    @test zero_growth.status == :failed
    @test zero_growth.detail == :zero_growth

    opposite_growth = S3._pair_check(1, 2, :depth,
        qualified(q(1), q(1)), qualified(q(1), q(-1)), field, q(1))
    @test opposite_growth.status == :failed
    @test opposite_growth.detail == :opposite_growth_sign

    real_tolerance = S3._pair_check(1, 2, :precision,
        qualified(q(1), q(1)), qualified(q(100001, 100000), q(1)), field, q(1))
    @test real_tolerance.status == :failed
    @test real_tolerance.detail == :real_tolerance

    unqualified = S3._pair_check(1, 2, :depth,
        KernelObservation(:MAX_UPDATES_NOT_CONVERGED, nothing, nothing),
        qualified(q(1), q(1)), field, q(1))
    @test unqualified.status == :unavailable
    @test unqualified.detail == :job_unqualified
    @test Nemo.contains_zero(unqualified.scaled_denominator_eV - field(1))
end

@testset "CYAX-0252 step 3 frozen node-list identity gate" begin
    grid, node_list = synthetic_grid(BR[q(1, 50), q(1, 25)], BR[q(3, 5), q(4, 5)])
    @test validate_node_list(node_list, grid) === nothing
    wrong = FrozenNodeList(node_list.nodes, repeat("0", 64), nothing,
                           node_list.canonical_sha256, "synthetic")
    @test_throws Step3Error validate_node_list(wrong, grid)
    duplicate = TensorNode[ node_list.nodes[1], node_list.nodes[1],
                            node_list.nodes[3], node_list.nodes[4] ]
    duplicate_list = S3.synthetic_node_list(duplicate)
    duplicate_grid = GridSpec(grid.alpha_axis, grid.spin_axis, 4,
                              duplicate_list.content_sha256)
    @test_throws Step3Error validate_node_list(duplicate_list, duplicate_grid)

    changed_nodes = copy(node_list.nodes)
    changed_nodes[1] = TensorNode("changed-id", changed_nodes[1].alpha,
                                  changed_nodes[1].spin)
    changed = FrozenNodeList(changed_nodes, node_list.content_sha256, nothing,
                             node_list.canonical_sha256, "synthetic")
    @test_throws Step3Error validate_node_list(changed, grid)

    reversed_nodes = reverse(copy(node_list.nodes))
    reversed_digest = bytes2hex(SHA.sha256(codeunits(S3.canonical_node_bytes(reversed_nodes))))
    reversed_list = FrozenNodeList(reversed_nodes, node_list.content_sha256, nothing,
                                   reversed_digest, "synthetic")
    order_error = try
        validate_node_list(reversed_list, grid)
        nothing
    catch err
        err
    end
    @test order_error isa Step3Error
    @test order_error.category == :NODE_ORDER_MISMATCH
end

@testset "CYAX-0252 step 3 frozen node-list reader callbacks" begin
    nodes = TensorNode[TensorNode("n1", q(1, 50), q(3, 5)),
                       TensorNode("n2", q(1, 50), q(4, 5)),
                       TensorNode("n3", q(1, 25), q(3, 5)),
                       TensorNode("n4", q(1, 25), q(4, 5))]
    compressed = Vector{UInt8}(codeunits("synthetic-zstd-node-file"))
    raw = Vector{UInt8}(codeunits("synthetic-json-node-content"))
    compressed_sha = bytes2hex(SHA.sha256(compressed))
    content_sha = bytes2hex(SHA.sha256(raw))
    grid = GridSpec(BR[q(1, 50), q(1, 25)], BR[q(3, 5), q(4, 5)],
                    4, content_sha)

    mktempdir(CYAX252_TEST_TMPDIR) do directory
        path = joinpath(directory, "nodes.synthetic")
        write(path, compressed)
        node_list = load_frozen_nodes(path;
            expected_compressed_sha256=compressed_sha,
            expected_content_sha256=content_sha,
            decode=bytes -> raw,
            parse_nodes=bytes -> nodes)
        @test node_list.compressed_sha256 == compressed_sha
        @test node_list.content_sha256 == content_sha
        @test validate_node_list(node_list, grid) === nothing
        @test_throws Step3Error load_frozen_nodes(path;
            expected_compressed_sha256=repeat("0", 64),
            expected_content_sha256=content_sha,
            decode=bytes -> raw,
            parse_nodes=bytes -> nodes)
    end
end

@testset "CYAX-0252 step 3 frozen plain-JSON production inputs" begin
    fixed_decimal = function (value::Rational, scale::Integer)
        scaled_numerator = BigInt(numerator(value)) * BigInt(scale)
        rem(scaled_numerator, BigInt(denominator(value))) == 0 ||
            error("fixture coordinate is not fixed at requested scale")
        scaled = div(scaled_numerator, BigInt(denominator(value)))
        whole, fraction = divrem(scaled, BigInt(scale))
        digits = ndigits(BigInt(scale) - 1)
        string(whole, ".", lpad(string(fraction), digits, '0'))
    end

    node_rows = String[]
    for alpha in S3.FROZEN_ALPHA_AXIS, spin in S3.FROZEN_SPIN_AXIS
        push!(node_rows, string("[\"", fixed_decimal(alpha, 1000), "\",\"",
                                fixed_decimal(spin, 100), "\"]"))
    end
    node_bytes = Vector{UInt8}(codeunits(
        string("{\"nodes\":[", join(node_rows, ","), "]}\n")))
    node_sha = bytes2hex(SHA.sha256(node_bytes))
    projection_nodes = TensorNode[]
    for (index, (alpha, spin)) in enumerate(
            ((a, s) for a in S3.FROZEN_ALPHA_AXIS for s in S3.FROZEN_SPIN_AXIS))
        push!(projection_nodes, TensorNode(string("n", index), alpha, spin))
    end
    projection_sha = bytes2hex(SHA.sha256(
        codeunits(S3.canonical_node_bytes(projection_nodes))))
    @test projection_sha == S3.FROZEN_NODE_PROJECTION_SHA256
    grid = GridSpec(S3.FROZEN_ALPHA_AXIS, S3.FROZEN_SPIN_AXIS,
                    S3.FROZEN_NODE_COUNT, node_sha)

    mu_bytes = Vector{UInt8}(codeunits(
        "[{\"mu25_eV25\":{\"numerator\":\"3\",\"denominator\":\"10\"},\"origins\":[\"synthetic-a\"]}," *
        "{\"mu25_eV25\":{\"numerator\":\"1\",\"denominator\":\"1\"},\"origins\":[\"synthetic-b\"]}]\n"))
    mu_sha = bytes2hex(SHA.sha256(mu_bytes))

    result_line = "{\"mu_id\":{\"mu25_eV25\":{\"numerator\":\"3\",\"denominator\":\"10\"},\"origins\":[\"synthetic-a\"]}," *
        "\"row_id\":7,\"a_star\":{\"numerator\":\"3\",\"denominator\":\"5\"}," *
        "\"alpha\":{\"significand\":\"1\",\"exponent2\":-3}," *
        "\"alpha_low\":{\"numerator\":\"1\",\"denominator\":\"50\"}," *
        "\"alpha_boundary_used\":{\"significand\":\"1\",\"exponent2\":-6}," *
        "\"ratio_at_alpha\":{\"significand\":\"3\",\"exponent2\":-2}," *
        "\"ratio_at_alpha_low\":{\"significand\":\"5\",\"exponent2\":-3}," *
        "\"w\":{\"significand\":\"7\",\"exponent2\":-4},\"status\":\"COMPLETE\"}"
    results_bytes = Vector{UInt8}(codeunits(result_line * "\n"))
    results_sha = bytes2hex(SHA.sha256(results_bytes))
    run_text = string("{\"schema\":\"cyax-0252-step2a-w-run-v2\",",
        "\"status\":\"COMPLETE\",\"precision_bits\":402,",
        "\"selected_count\":1,\"completed_count\":1,",
        "\"output_file\":\"w-results.jsonl\",\"output_sha256\":\"",
        results_sha, "\"}\n")
    run_bytes = Vector{UInt8}(codeunits(run_text))
    run_sha = bytes2hex(SHA.sha256(run_bytes))
    identity = (run_record_content_sha256=run_sha,
        run_record_compressed_sha256=repeat("a", 64),
        results_content_sha256=results_sha,
        results_compressed_sha256=repeat("b", 64))

    mktempdir(CYAX252_TEST_TMPDIR) do directory
        nodes_path = joinpath(directory, "selection.synthetic.json")
        mu_path = joinpath(directory, "mu-keys.synthetic.json")
        run_path = joinpath(directory, "run-record.synthetic.json")
        results_path = joinpath(directory, "w-results.synthetic.jsonl")
        write(nodes_path, node_bytes)
        write(mu_path, mu_bytes)
        write(run_path, run_bytes)
        write(results_path, results_bytes)

        node_list = load_frozen_nodes_json(nodes_path;
            expected_content_sha256=node_sha, grid)
        @test node_list.nodes[1].id == "n1"
        @test node_list.nodes[end].id == "n77"
        @test node_list.canonical_sha256 == S3.FROZEN_NODE_PROJECTION_SHA256
        @test_throws Step3Error load_frozen_nodes_json(nodes_path;
            expected_content_sha256=repeat("0", 64), grid)

        mu_keys = load_mu_keys_json(mu_path;
            expected_content_sha256=mu_sha, expected_count=2)
        @test mu_keys.content_sha256 == mu_sha
        key = mu_key_for(mu_keys, q(3, 10))
        @test key.ordinal == 1
        @test key.origins == ["synthetic-a"]
        index = load_w_bindings_json(run_path, results_path, mu_keys;
            expected_identity=identity, expected_mu_keys_sha256=mu_sha,
            expected_count=1)
        binding = w_binding_for(index, q(3, 10), 7)
        @test binding isa WBinding
        @test binding.mu_origins == ("synthetic-a",)
        @test Nemo.contains_zero(binding.w_dimensionless -
                                  Nemo.ArbField(402)(Nemo.QQ(q(7, 16))))
        @test production_w_lookup(index)(q(3, 10), 7) === binding
        @test production_w_lookup(index)(q(3, 10), 8) === nothing
        input = rate_input_from_mu_key(q(1, 100), q(3, 5),
            Nemo.ArbField(128)(Nemo.QQ(q(1, 100))), key, 7,
            Nemo.ArbField(128)(Nemo.QQ(q(1, 2))),
            Nemo.ArbField(128)(Nemo.QQ(q(1, 1000)));
            alpha25_eV25=q(1, 100)^25)
        @test input.mu_origins == ("synthetic-a",)
        @test input.mu25_eV25 == q(3, 10)
        @test_throws Step3Error load_w_bindings_json(run_path, results_path, mu_keys;
            expected_identity=identity, expected_mu_keys_sha256=repeat("0", 64),
            expected_count=1)
    end
end

@testset "CYAX-0252 step 3 w artifact identity and row binding" begin
    run_compressed = Vector{UInt8}(codeunits("synthetic-run-compressed"))
    results_compressed = Vector{UInt8}(codeunits("synthetic-results-compressed"))
    run_raw = Vector{UInt8}(codeunits("synthetic-run-content"))
    results_raw = Vector{UInt8}(codeunits("synthetic-results-content"))
    identity = (
        run_record_compressed_sha256=bytes2hex(SHA.sha256(run_compressed)),
        results_compressed_sha256=bytes2hex(SHA.sha256(results_compressed)),
        run_record_content_sha256=bytes2hex(SHA.sha256(run_raw)),
        results_content_sha256=bytes2hex(SHA.sha256(results_raw)),
    )
    record = (status=:COMPLETE, mu25_eV25=q(3), row_id=2,
              w_significand="1", w_exponent2=-4)

    mktempdir(CYAX252_TEST_TMPDIR) do directory
        run_path = joinpath(directory, "run.synthetic")
        results_path = joinpath(directory, "results.synthetic")
        write(run_path, run_compressed)
        write(results_path, results_compressed)
        binding = load_w_binding(run_path, results_path, q(3), 2;
            decode_zstd=bytes -> bytes == run_compressed ? run_raw : results_raw,
            parse_run_record=bytes -> (status=:COMPLETE, precision_bits=402,
                                       selected_count=1, completed_count=1),
            parse_results=bytes -> [record], expected_identity=identity,
            expected_count=1)
        @test binding.status == :COMPLETE
        @test binding.mu25_eV25 == q(3)
        @test binding.row_id == 2
        @test binding.precision_bits == 402
        @test Nemo.is_exact(binding.w_dimensionless)
        @test Nemo.contains_zero(binding.w_dimensionless - Nemo.ArbField(402)(q(1, 16)))

        duplicate_error = try
            load_w_binding(run_path, results_path, q(3), 2;
                decode_zstd=bytes -> bytes == run_compressed ? run_raw : results_raw,
                parse_run_record=bytes -> (status=:COMPLETE, precision_bits=402,
                                           selected_count=1, completed_count=1),
                parse_results=bytes -> [record, record], expected_identity=identity,
                expected_count=1)
            nothing
        catch err
            err
        end
        @test duplicate_error isa Step3Error
        @test duplicate_error.category == :W_BINDING_INTEGRITY_FAILURE
    end
end

@testset "CYAX-0252 step 3 low/grid production dispatch" begin
    grid, node_list = synthetic_grid(BR[q(1, 50), q(1, 25)], BR[q(3, 5), q(4, 5)])
    table, _ = synthetic_table(grid, node_list)
    field = Nemo.ArbField(160)
    mu = field(Nemo.QQ(q(1, 100)))
    omega_h = field(Nemo.QQ(q(1, 2)))
    threshold = field(Nemo.QQ(q(1, 1000)))
    make_input(alpha) = RateInput(alpha, q(7, 10), mu, q(1, 100)^25, 1,
                                  omega_h, threshold)
    no_lookup = (key, row) -> error("w lookup must not run at or above alpha_low")
    common = (; superrad_grid=input -> error("grid must not run below alpha=0.05"),
              low_real_frequency=input -> field(Nemo.QQ(q(49, 100))),
              w_lookup=no_lookup, seam_discrepancy=field(Nemo.QQ(q(1, 50))))

    at_cutoff = production_rate(make_input(q(1, 50)), table; common...)
    @test at_cutoff.status == :finite
    @test at_cutoff.source == :low_table
    @test at_cutoff.w_widening === nothing
    @test Nemo.contains_zero(at_cutoff.half_width - field(Nemo.QQ(q(1, 20))))
    @test at_cutoff.gamma_low_eV < at_cutoff.gamma_high_eV

    below = RateInput(q(1, 100), q(7, 10), mu, q(1, 100)^25, 4, omega_h, threshold)
    calls = Ref(0)
    complete_lookup = function (key, row)
        calls[] += 1
        @test key == q(1, 100)^25
        @test row == 4
        wfield = Nemo.ArbField(402)
        return WBinding(:COMPLETE, key, row, wfield(Nemo.QQ(q(1, 100))), 402,
                        S3.FROZEN_W_IDENTITIES.run_record_content_sha256,
                        S3.FROZEN_W_IDENTITIES.run_record_compressed_sha256,
                        S3.FROZEN_W_IDENTITIES.results_content_sha256,
                        S3.FROZEN_W_IDENTITIES.results_compressed_sha256)
    end
    below_result = production_rate(below, table; common..., w_lookup=complete_lookup)
    @test calls[] == 1
    @test below_result.status == :finite
    @test Nemo.contains_zero(below_result.w_widening - field(Nemo.QQ(q(1, 100))))
    @test Nemo.contains_zero(below_result.half_width - field(Nemo.QQ(q(3, 50))))
    @test below_result.w_run_record_content_sha256 ==
          S3.FROZEN_W_IDENTITIES.run_record_content_sha256
    @test below_result.w_results_content_sha256 ==
          S3.FROZEN_W_IDENTITIES.results_content_sha256

    missing_lookup = (key, row) -> nothing
    missing_result = production_rate(below, table; common..., w_lookup=missing_lookup)
    @test missing_result.status == :unresolved
    @test missing_result.detail == :w_binding_integrity_failure

    conflicting_lookup = function (key, row)
        wfield = Nemo.ArbField(402)
        return WBinding(:COMPLETE, key + 1, row, wfield(Nemo.QQ(q(1, 100))), 402,
                        S3.FROZEN_W_IDENTITIES.run_record_content_sha256,
                        S3.FROZEN_W_IDENTITIES.run_record_compressed_sha256,
                        S3.FROZEN_W_IDENTITIES.results_content_sha256,
                        S3.FROZEN_W_IDENTITIES.results_compressed_sha256)
    end
    conflicting = production_rate(below, table; common..., w_lookup=conflicting_lookup)
    @test conflicting.status == :unresolved
    @test conflicting.detail == :w_binding_integrity_failure

    grid_input = RateInput(q(1, 20), q(7, 10), mu, q(1, 20)^25, 1,
                           omega_h, threshold)
    grid_callback = input -> SuperRadPoint(:FINITE, omega_h, field(Nemo.QQ(q(1, 10))),
                                          0.5, true, true, false, :synthetic)
    grid_result = production_rate(grid_input, table;
        superrad_grid=grid_callback,
        low_real_frequency=input -> error("low real-frequency path must not run on grid"),
        w_lookup=no_lookup, seam_discrepancy=nothing)
    @test grid_result.status == :finite
    @test grid_result.source == :superrad_grid
    @test grid_result.half_width == q(1, 100)
    @test grid_result.saturation_strip === true

    outside = input -> SuperRadPoint(:NON_SUPERRADIANT, nothing, nothing,
                                     1.1, true, true, true, :expected)
    non_superradiant = production_rate(grid_input, table;
        superrad_grid=outside,
        low_real_frequency=input -> error("unused"), w_lookup=no_lookup,
        seam_discrepancy=nothing)
    @test non_superradiant.status == :NON_SUPERRADIANT

    unexpected = input -> SuperRadPoint(:UNRESOLVED, NaN, NaN, 0.5,
                                        true, true, false, :unexpected_nan)
    unresolved = production_rate(grid_input, table;
        superrad_grid=unexpected,
        low_real_frequency=input -> error("unused"), w_lookup=no_lookup,
        seam_discrepancy=nothing)
    @test unresolved.status == :unresolved
end

@testset "CYAX-0252 step 3 production overload uses Julia SuperRad data" begin
    rgrid, node_list = synthetic_grid(BR[q(1, 50), q(1, 25)],
                                      BR[q(3, 5), q(4, 5)])
    table, _ = synthetic_table(rgrid, node_list)
    field = Nemo.ArbField(160)
    mu = field(Nemo.QQ(q(1, 100)))
    omega_h = field(Nemo.QQ(q(1, 400)))
    threshold = field(Nemo.QQ(q(1, 10000)))
    no_lookup = (key, row) -> error("frozen w lookup is not used by this fixture")
    fits = S3.SuperRadFits(zeros(3, 4), zeros(4, 3), zeros(4, 3))
    fit_data = S3.SuperRadFitData(fits, repeat("a", 64),
        S3._superrad_float_arrays_sha256(fits.amat1, fits.bmat1, fits.cmat1))

    points = Float64[0.0 0.6; 1.0 0.6; 0.0 0.995; 1.0 0.995]
    simplices = Int64[0 1 3; 0 3 2]
    wr_bytes = S3.encode_superrad_triangulation(:wr, points, simplices)
    wi_bytes = S3.encode_superrad_triangulation(:wi, points, simplices)
    y = [0.0, 1.0, 0.0, 1.0]
    spin_values = [0.6, 0.6, 0.995, 0.995]
    wr_values = [1.0, 2.0, 1.0, 2.0]
    wi_values = [-2.0, -3.0, -2.0, -3.0]
    order_sha = S3._ordered_superrad_grid_sha256(y, spin_values,
                                                  wr_values, wi_values)
    synthetic_superrad_grid = S3.SuperRadGridData(
        y, spin_values, wr_values, wi_values, repeat("b", 64), order_sha,
        (320, 320))
    # Rebind both role payloads to the same four-point synthetic grid.
    wr = S3.bind_superrad_triangulation(
        S3.parse_superrad_triangulation(wr_bytes; expected_role=:wr),
        synthetic_superrad_grid)
    wi = S3.bind_superrad_triangulation(
        S3.parse_superrad_triangulation(wi_bytes; expected_role=:wi),
        synthetic_superrad_grid)
    geometry = S3.SuperRadTriangulationSet(wr, wi; boundary_binding=:shared_hull)

    grid_input = RateInput(q(1, 20), q(4, 5), mu, q(1, 100)^25, 1,
                           omega_h, threshold)
    grid_rate = production_rate(grid_input, table, synthetic_superrad_grid,
        geometry, fit_data; w_lookup=no_lookup, seam_discrepancy=nothing)
    @test grid_rate.status == :finite
    @test grid_rate.source == :superrad_grid
    @test grid_rate.w_eV > 0

    low_grid, low_nodes = synthetic_grid(BR[q(1, 50), q(1, 25)],
                                         BR[q(3, 5), q(4, 5)])
    low_table, _ = synthetic_table(low_grid, low_nodes)
    low_input = RateInput(q(3, 100), q(4, 5), mu, q(1, 100)^25, 2,
                          omega_h, threshold)
    low_rate = production_rate(low_input, low_table, synthetic_superrad_grid,
        geometry, fit_data; w_lookup=no_lookup,
        seam_discrepancy=field(Nemo.QQ(q(1, 1000))))
    @test low_rate.status == :finite
    @test low_rate.source == :low_table
    @test low_rate.omega_r_eV > 0
end

@testset "CYAX-0252 step 3 synthetic table-to-rate success path" begin
    grid, node_list = synthetic_grid(BR[q(1, 50), q(1, 25)], BR[q(3, 5), q(4, 5)])
    table, calls = synthetic_table(grid, node_list)
    field = Nemo.ArbField(160)
    mu = field(Nemo.QQ(q(1, 100)))
    alpha, spin = q(3, 100), q(7, 10)
    input = RateInput(alpha, spin, mu, q(1, 100)^25, 2,
                      field(Nemo.QQ(q(1, 2))), field(Nemo.QQ(q(1, 1000))))
    rate = production_rate(input, table;
        superrad_grid=x -> error("grid path must not run for this synthetic input"),
        low_real_frequency=x -> field(Nemo.QQ(q(49, 100))),
        w_lookup=(key, row) -> error("w lookup must not run above alpha_low"),
        seam_discrepancy=field(Nemo.QQ(q(1, 1000))))

    carrier = field(Nemo.QQ(spin)) * mu * field(Nemo.QQ(alpha))^8 / field(48)
    @test calls[] == 4 * length(node_list.nodes)
    @test rate.status == :finite
    @test rate.source == :low_table
    @test Nemo.contains_zero(rate.w_eV - 2 * carrier)
    @test rate.gamma_low_eV < rate.gamma_high_eV
    @test rate.detail == :ok
end

@testset "CYAX-0252 step 3 PR-3 precedence and duplicate weights" begin
    compatible = RowEvidence(true, true, true, true, true, 0.4, false,
                             true, false, (true, true), false, :ok)
    incompatible = RowEvidence(true, true, true, true, true, 0.4, false,
                               true, false, (false, false), false, :ok)
    saturation = RowEvidence(true, true, true, true, true, 0.4, false,
                             true, true, (false, false), false, :saturation)
    disagreement = RowEvidence(true, true, true, true, true, 0.4, false,
                               true, false, (true, false), false, :endpoints)
    unresolved = RowEvidence(true, true, true, true, true, 0.4, false,
                             false, true, (nothing, nothing), false, :calculation)
    invalid_identity = RowEvidence(false, true, true, true, true, 1.1, true,
                                   false, false, (nothing, nothing), true, :identity)
    expected_nan = RowEvidence(true, true, true, true, true, 1.1, true,
                               false, false, (nothing, nothing), true, :expected_nan)
    unexpected_nan = RowEvidence(true, true, true, true, true, 1.1, false,
                                 false, false, (nothing, nothing), true, :unexpected_nan)

    @test classify_row(compatible) == :C
    @test classify_row(incompatible) == :X
    @test classify_row(saturation) == :B
    @test classify_row(disagreement) == :B
    @test classify_row(unresolved) == :U
    @test classify_row(invalid_identity) == :U
    @test classify_row(expected_nan) == :C
    @test classify_row(unexpected_nan) == :U

    result = tally_rows([compatible, incompatible, saturation, unresolved];
                        multiplicities=[2, 3, 4, 1])
    @test result.counts == (C=2, X=3, B=4, U=1)
    @test result.total == 10
    @test result.raw_endpoint_compatible == (2, 2)
    @test result.raw_endpoint_incompatible == (7, 7)
    @test result.lower_compatible_weight == 1//5
    @test result.upper_compatible_weight == 7//10
    @test result.unresolved_weight == 1//10
end

@testset "CYAX-0252 step 3 continued-fraction algebra" begin
    A = n -> q(1)
    B = n -> q(3)
    C = n -> q(2)
    for depth in (1, 2)
        backward = backward_fraction(A, B, C, q(-1, 2), depth; b0=q(5))
        forward = forward_fraction(A, B, C, q(-1, 2), depth; b0=q(5))
        @test backward == forward
    end
    @test backward_fraction(A, B, C, q(-1, 2), 1; b0=q(5)) == q(35, 4)
    @test backward_fraction(A, B, C, q(-1, 2), 2; b0=q(5)) == q(85, 14)
    @test_throws KernelFailure backward_fraction(n -> q(0), n -> q(0),
                                                  n -> q(1), q(0), 1; b0=q(1))
    @test_throws KernelFailure forward_fraction(n -> q(1), n -> q(0),
                                                n -> q(0), q(0), 1; b0=q(1))

    R = Nemo.ArbField(128)
    Cfield = Nemo.AcbField(128)
    wrong_branch = z -> -sqrt(z)
    @test_throws KernelFailure S3._continued_fraction_coefficients(
        R(q(1, 100)), R(q(1, 2)), R(1), Cfield(R(q(9, 100)), R(q(1, 10)^20));
        sqrt_fn=wrong_branch)

    field = Nemo.ArbField(128)
    complex_field = Nemo.AcbField(128)
    unit_coefficients = (A=n -> zero(complex_field),
                         B=n -> one(complex_field),
                         C=n -> one(complex_field),
                         b0=one(complex_field))
    unit_evaluation = S3.FractionEvaluation(one(complex_field),
        zero(complex_field), one(complex_field), unit_coefficients)
    log_branch_error = try
        S3._evaluate_forward(unit_evaluation, 1;
            log_fn=z -> log(z) + complex_field(0, 7))
        nothing
    catch err
        err
    end
    @test log_branch_error isa KernelFailure
    @test log_branch_error.category == :DOMAIN_REJECTED
    @test log_branch_error.operation == :forward_log_branch

    nonfinite_log_error = try
        S3._evaluate_forward(unit_evaluation, 1;
            log_fn=z -> complex_field(field(Inf), field(0)))
        nothing
    catch err
        err
    end
    @test nonfinite_log_error isa KernelFailure
    @test nonfinite_log_error.category == :NONFINITE
    @test nonfinite_log_error.operation == :forward_log_branch
end

@testset "CYAX-0252 step 3 safeguarded Newton controls" begin
    R = Nemo.ArbField(192)
    C = Nemo.AcbField(192)
    h_real = R(Nemo.QQ(q(1, BigInt(2)^80)))
    h = C(h_real)
    mu = R(1)
    start = C(R(Nemo.QQ(q(1, 10))))

    trial_attempts = Ref(0)
    residual = function (z)
        if Nemo.is_positive(real(z) - R(4))
            trial_attempts[] += 1
            if trial_attempts[] <= 4
                category = trial_attempts[] == 1 ? :DOMAIN_REJECTED :
                           trial_attempts[] == 2 ? :UNDEFINED_DIVISION : :NONFINITE
                throw(KernelFailure(category, :synthetic_domain,
                                    "manufactured line-search trial is outside the domain"))
            end
        end
        return (f=S3._point_round(z^2 - C(R(10))),)
    end
    search = safeguarded_newton(
        residual, start, h, mu, 80;
        residual_passes=F -> Nemo.is_nonnegative(R(Nemo.QQ(q(1, 2))) -
                                                  S3._residual_norm(F)),
        correction_passes=(delta, z) -> true)
    @test search.iterations == 1
    @test search.accepted_lambdas == BR[q(1, 16)]
    @test first.(search.trial_history) == BR[q(1), q(1, 2), q(1, 4), q(1, 8), q(1, 16)]
    @test last.(search.trial_history) ==
          [:domain_rejected, :domain_rejected, :domain_rejected, :domain_rejected, :accepted]
    @test last.(search.trial_failures) ==
          [:DOMAIN_REJECTED, :UNDEFINED_DIVISION, :NONFINITE, :NONFINITE]

    attempts = Ref(0)
    trial_limited = function (z)
        if abs(real(z) - R(Nemo.QQ(q(1)))) > 2h_real
            attempts[] += 1
            throw(KernelFailure(:DOMAIN_REJECTED, :synthetic_trial,
                                "reject line-search trial"))
        end
        return (f=S3._point_round(z - C(R(2))),)
    end
    @test_throws KernelFailure safeguarded_newton(
        trial_limited, C(R(1)), h, mu, 80;
        residual_passes=F -> false,
        correction_passes=(delta, z) -> true,
        max_updates=1, max_trials=13)
    @test attempts[] == 13

    callback_count = Ref(0)
    linear = z -> begin
        callback_count[] += 1
        (f=S3._point_round(z - C(R(2))),)
    end
    max_update_error = try
        safeguarded_newton(linear, C(R(1)), h, mu, 80;
            residual_passes=F -> false,
            correction_passes=(delta, z) -> true,
            max_updates=1, max_trials=13)
        nothing
    catch err
        err
    end
    @test max_update_error isa KernelFailure
    @test max_update_error.category == :MAX_UPDATES_NOT_CONVERGED
    @test callback_count[] == 7

    invalid_stencil = z -> begin
        abs(real(z) - R(Nemo.QQ(q(1)))) > h_real / 2 &&
            throw(KernelFailure(:DOMAIN_REJECTED, :synthetic_stencil,
                                "invalid finite-difference stencil"))
        (f=S3._point_round(z - C(R(2))),)
    end
    stencil_error = try
        safeguarded_newton(invalid_stencil, C(R(1)), h, mu, 80;
            residual_passes=F -> false,
            correction_passes=(delta, z) -> true)
        nothing
    catch err
        err
    end
    @test stencil_error isa KernelFailure
    @test stencil_error.category == :LOCAL_REFERENCE_LIMITED
    @test stencil_error.operation == :center_stencil
end

@testset "CYAX-0252 step 3 SuperRad Float64 formula surface" begin
    fits = S3.SuperRadFits(zeros(3, 4), zeros(4, 3), zeros(4, 3))
    @test S3.superrad_libm_identity().symbol == "pow"
    @test S3._SUPERRAD_LIBM_POW.symbol != C_NULL
    @test bitstring(S3._superrad_float64_pow(0.7745966692414834, 3.0)) ==
          "0011111111011101101111101001100001011000010011000010001010111101"
    @test S3._superrad_fit_operands(0.05, 0.7, fits).provenance == (
        O="Julia-computed", r_fit="Julia-computed", j_fit="Julia-computed",
        P="Julia-computed", B="Julia-computed", g="Julia-computed",
        alpha9="Julia-computed")

    diagnostic_points = (
        (id="irrational-1-2",
         alpha="0011111110010110101000001001111001100110011111110011101111001101",
         spin="0011111111101000110010010111111011110100001111110111001001001000",
         r_fit="0011111110010110101000000100001111011000000111110010111001011000",
         B="0011111111101110111100000111011001100111110011111010110101001000",
         j_fit="0011110001110010010011101010001001000001110001110100010110100100"),
        (id="irrational-2-2",
         alpha="0011111110100010011110011010011101000101100100000011001100011100",
         spin="0011111111101000110010010111111011110100001111110111001001001000",
         r_fit="0011111110100010011110001110000111101111001110100101000001101000",
         B="0011111111101110101100101110101010011101010100100010010000110100",
         j_fit="0011110011010100011001000110111010110100000101111011110000000100"),
        (id="irrational-3-2",
         alpha="0011111110110010000110100001100001010001111111110110001100001010",
         spin="0011111111101000110010010111111011110100001111110111001001001000",
         r_fit="0011111110110010000101110010111100001000010000110111011110111100",
         B="0011111111101111100110000000001100110000111000000010110010010000",
         j_fit="0011110101011000001101010000010011100001010111000111001011001010"),
        (id="irrational-4-2",
         alpha="0011111110111011101101100111101011101000010110000100110010101010",
         spin="0011111111101000110010010111111011110100001111110111001001001000",
         r_fit="0011111110111011101010111111011001111001010100000101010110000011",
         B="0011111111110001100010000110011111000100010000011110110010000000",
         j_fit="0011110110101000111110001111101111011100011110111010011110101100"),
        (id="irrational-5-2",
         alpha="0011111111000110101000001001111001100110011111110011101111001101",
         spin="0011111111101000110010010111111011110100001111110111001001001000",
         r_fit="0011111111000110100010010100001101000110100011111110111011010100",
         B="0011111111111000010010000101111110011001011111010101100110000000",
         j_fit="0011111000000000000110000100011101001011100100111111111111011011"))
    float64_from_bits(bits) = reinterpret(Float64, parse(UInt64, bits; base=2))
    for point in diagnostic_points
        alpha, spin = float64_from_bits(point.alpha), float64_from_bits(point.spin)
        r_fit, B = float64_from_bits(point.r_fit), float64_from_bits(point.B)
        spin_squared = S3._superrad_float64_pow(spin, 2.0)
        one_minus_spin_squared = 1.0 - spin_squared
        b = sqrt(one_minus_spin_squared)
        omega_h = spin / (2.0 * (1.0 + b))
        delta = spin - 2.0 * r_fit * (1.0 + b)
        g = one_minus_spin_squared + delta * delta
        j_fit = S3._superrad_fit_imaginary_from_B(
            alpha, b, g, r_fit, omega_h, B)
        @test bitstring(S3._superrad_float64_pow(spin, 3.0)) ==
              "0011111111011101101111101001100001011000010011000010001010111101"
        @test bitstring(j_fit) == point.j_fit
    end

    diagnostic_spin = float64_from_bits(first(diagnostic_points).spin)
    diagnostic_alpha = float64_from_bits(first(diagnostic_points).alpha)
    synthetic_bmat = zeros(4, 3)
    synthetic_cmat = zeros(4, 3)
    synthetic_bmat[3, 2] = 1.0
    synthetic_fits = S3.SuperRadFits(zeros(3, 4), synthetic_bmat,
                                     synthetic_cmat)
    synthetic_operands = S3._superrad_fit_operands(
        diagnostic_alpha, diagnostic_spin, synthetic_fits)
    synthetic_expected_B = 1.0 + S3._superrad_float64_pow(
        diagnostic_alpha, 2.0) * S3._superrad_float64_pow(diagnostic_spin, 3.0)
    @test bitstring(synthetic_operands.B) == bitstring(synthetic_expected_B)
    map = superrad_y(0.05, sqrt(0.5))
    @test map.y == 0.0
    @test isfinite(map.L)
    @test superrad_y(sqrt(2.0) / 64.0, sqrt(0.5)).y < 0

    rfit = fit_real(0.1, 0.5, fits)
    @test isfinite(rfit)
    @test isnan(fit_real(0.18, 0.5, fits))
    @test isfinite(fit_imaginary(0.1, 0.5, fits; real_fit=rfit))
    @test isnan(fit_imaginary(0.18, 0.5, fits))

    rg = 10.0
    map_at_switch = superrad_y(0.05, 0.7)
    grid = superrad_grid_point(0.05, 0.7, rg,
        (y, a) -> (wr=0.98, wi=-10.0))
    expected_r = 0.05 * 0.98
    expected_w = -exp(-10.0) * (expected_r - map_at_switch.omega_h) / rg
    @test grid.status == :FINITE
    @test isapprox(grid.omega_r_eV, expected_r / rg; rtol=8eps(Float64))
    @test isapprox(grid.w_eV, expected_w; rtol=8eps(Float64))
    @test isfinite(grid.w_eV)
    @test grid.detail == :ok

    bad_interp = superrad_grid_point(0.05, 0.7, rg,
        (y, a) -> (wr=NaN, wi=NaN))
    @test bad_interp.status == :UNRESOLVED
    @test bad_interp.detail in (:unexpected_grid_nan, :boundary_nan)

    coords = [(alpha=0.051, spin=0.71)]
    compared = S3.compare_superrad_batch(coords,
        x -> (y=1.0, omega_r=0.2), x -> (y=1.0, omega_r=0.2 + eps(Float64));
        collision_guard=xs -> true)
    @test length(compared.results) == 1
    @test compared.failure_count == 0
    @test compared.results[1].relative_errors[:omega_r] > 0
    @test_throws Step3Error S3.compare_superrad_batch(coords,
        x -> (y=1.0,), x -> (y=1.0,);
        collision_guard=xs -> false)

    signed_zero = S3.compare_superrad_batch(coords,
        x -> (ordinate=0.0,), x -> (ordinate=-0.0,);
        collision_guard=xs -> true)
    @test signed_zero.failure_count == 0
    @test signed_zero.results[1].julia_output_identities.ordinate !=
          signed_zero.results[1].reference_output_identities.ordinate
    @test isempty(signed_zero.results[1].failures)
end

@testset "CYAX-0252 step 3 hash-bound SuperRad resource adapters" begin
    fits = SuperRadFits(zeros(3, 4), zeros(4, 3), zeros(4, 3))
    fits_bytes = test_npz_archive((amat1=fits.amat1, bmat1=fits.bmat1,
                                  cmat1=fits.cmat1, amat2=zeros(3, 4),
                                  bmat2=zeros(3, 11), cmat2=zeros(11)))
    fits_sha = bytes2hex(SHA.sha256(fits_bytes))
    n = prod(S3.SUPERRAD_GRID_SHAPE)
    y = reshape(Float64.(1:n), S3.SUPERRAD_GRID_SHAPE)
    spin = fill(0.5, S3.SUPERRAD_GRID_SHAPE)
    alpha = fill(0.05, S3.SUPERRAD_GRID_SHAPE)
    wr = fill(0.98, S3.SUPERRAD_GRID_SHAPE)
    wi = fill(-10.0, S3.SUPERRAD_GRID_SHAPE)
    wr[1, 1] = NaN
    dwr = zeros(S3.SUPERRAD_GRID_SHAPE)
    grid_bytes = test_npz_archive((y=y, a=spin, alpha=alpha, wr=wr, wi=wi,
                                   dwr=dwr))
    grid_sha = bytes2hex(SHA.sha256(grid_bytes))

    mktempdir(CYAX252_TEST_TMPDIR) do directory
        fits_path = joinpath(directory, "fits.synthetic")
        grid_path = joinpath(directory, "grid.synthetic")
        write(fits_path, fits_bytes)
        write(grid_path, grid_bytes)
        frozen_preflight = S3.preflight_superrad_archives(
            fits_path, grid_path; fits_sha256=fits_sha, grid_sha256=grid_sha)
        @test frozen_preflight.fits.source_sha256 == fits_sha
        @test frozen_preflight.grid.source_sha256 == grid_sha
        @test frozen_preflight.duplicate_points.count == 0
        @test size(frozen_preflight.duplicate_points.rows) == (0, 2)
        @test Set(keys(frozen_preflight.grid.members)) ==
              Set(("y", "a", "alpha", "wr", "wi", "dwr"))
        @test all(member -> member.shape == (320, 320) &&
                            member.descriptor == "<f8",
                  values(frozen_preflight.grid.members))
        @test frozen_preflight.grid.members["dwr"].shape == (320, 320)
        loaded_fits = S3.load_superrad_fits(fits_path; expected_sha256=fits_sha)
        loaded_grid = S3.load_superrad_grid(grid_path; expected_sha256=grid_sha)

        fits_preflight = S3.preflight_superrad_npz(fits_path;
            expected_sha256=fits_sha,
            expected_members=Dict(
                "amat1" => (shape=(3, 4), descriptor="<f8"),
                "bmat1" => (shape=(4, 3), descriptor="<f8"),
                "cmat1" => (shape=(4, 3), descriptor="<f8"),
                "amat2" => (shape=(3, 4), descriptor="<f8"),
                "bmat2" => (shape=(3, 11), descriptor="<f8"),
                "cmat2" => (shape=(11,), descriptor="<f8")))
        @test fits_preflight.source_sha256 == fits_sha
        @test fits_preflight.members["amat1"] ==
              (shape=(3, 4), descriptor="<f8", fortran_order=false)
        @test fits_preflight.members["amat2"].shape == (3, 4)
        @test fits_preflight.members["bmat2"].shape == (3, 11)
        @test fits_preflight.members["cmat2"].shape == (11,)
        @test !hasproperty(fits_preflight, :arrays)
        @test_throws Step3Error S3.preflight_superrad_npz(fits_path;
            expected_sha256=fits_sha,
            expected_members=Dict("amat1" => (shape=(4, 3), descriptor="<f8"),
                                  "bmat1" => (shape=(4, 3), descriptor="<f8"),
                                  "cmat1" => (shape=(4, 3), descriptor="<f8")))

        duplicate_y = copy(y)
        duplicate_y[2] = duplicate_y[1]
        duplicate_grid_path = joinpath(directory, "duplicate-coordinate-grid.synthetic.npz")
        duplicate_grid_bytes = test_npz_archive((y=duplicate_y, a=spin, alpha=alpha,
                                                 wr=wr, wi=wi, dwr=dwr))
        write(duplicate_grid_path, duplicate_grid_bytes)
        duplicate_grid_sha = bytes2hex(SHA.sha256(duplicate_grid_bytes))
        duplicate_grid_preflight = S3.preflight_superrad_archives(
            fits_path, duplicate_grid_path; fits_sha256=fits_sha,
            grid_sha256=duplicate_grid_sha)
        @test duplicate_grid_preflight.duplicate_points.count == 1
        @test duplicate_grid_preflight.duplicate_points.rows == Int64[321 1]

        missing_dwr_path = joinpath(directory, "missing-dwr-grid.synthetic.npz")
        missing_dwr_bytes = test_npz_archive((y=y, a=spin, alpha=alpha,
                                              wr=wr, wi=wi))
        write(missing_dwr_path, missing_dwr_bytes)
        @test_throws Step3Error S3.preflight_superrad_archives(
            fits_path, missing_dwr_path; fits_sha256=fits_sha,
            grid_sha256=bytes2hex(SHA.sha256(missing_dwr_bytes)))

        duplicate_bytes = test_npz_archive([
            "same" => zeros(1), "same" => ones(1)])
        duplicate_path = joinpath(directory, "duplicate-members.synthetic.npz")
        write(duplicate_path, duplicate_bytes)
        duplicate_sha = bytes2hex(SHA.sha256(duplicate_bytes))
        duplicate_error = try
            S3.preflight_superrad_npz(duplicate_path; expected_sha256=duplicate_sha)
            nothing
        catch err
            err
        end
        @test duplicate_error isa Step3Error
        @test duplicate_error.category == :INVALID_SUPERRAD_NPZ

        @test loaded_fits.source_sha256 == fits_sha
        @test loaded_fits.fits.amat1 == fits.amat1
        @test S3.verify_superrad_fits_data(loaded_fits)
        @test loaded_grid.source_sha256 == grid_sha
        @test loaded_grid.shape == (320, 320)
        @test length(loaded_grid.y) == 102400
        @test loaded_grid.y[1:2] == [1.0, 321.0]
        @test isnan(loaded_grid.wr[1])
        @test length(loaded_grid.ordered_data_sha256) == 64
        @test S3.verify_superrad_grid_data(loaded_grid) == loaded_grid.ordered_data_sha256
        point = superrad_grid_point(0.05, 0.7, 10.0, loaded_grid,
            (data, yy, aa) -> begin
                @test data === loaded_grid
                @test isfinite(yy) && aa == 0.7
                (wr=0.98, wi=-10.0)
            end)
        @test point.status == :FINITE

        loaded_grid.wr[2] = 0.97
        callback_calls = Ref(0)
        mutated_point = superrad_grid_point(0.05, 0.7, 10.0, loaded_grid,
            (data, yy, aa) -> begin
                callback_calls[] += 1
                (wr=0.98, wi=-10.0)
            end)
        @test mutated_point.status == :UNRESOLVED
        @test mutated_point.detail == :SUPERRAD_DATA_MUTATED
        @test callback_calls[] == 0

        loaded_fits.fits.amat1[1, 1] = 1.0
        @test_throws Step3Error S3.verify_superrad_fits_data(loaded_fits)

        malformed_path = joinpath(directory, "malformed.synthetic.npz")
        write(malformed_path, "not an NPZ archive")
        mismatch = try
            S3.load_superrad_grid(malformed_path; expected_sha256=repeat("0", 64))
            nothing
        catch err
            err
        end
        @test mismatch isa Step3Error
        @test mismatch.category == :SUPERRAD_IDENTITY_MISMATCH
    end
end

@testset "CYAX-0252 step 3 raw DEFLATE reader" begin
    # A synthetic final stored block containing three bytes exercises zlib's
    # raw-DEFLATE path independently of any SuperRad resource.
    compressed = UInt8[0x01, 0x03, 0x00, 0xfc, 0xff, 0x61, 0x62, 0x63]
    @test S3._inflate_superrad_deflate(compressed, 3) == UInt8[0x61, 0x62, 0x63]
    source = Vector{UInt8}(codeunits("synthetic ZIP member"))
    @test S3._inflate_superrad_deflate(test_raw_deflate(source), length(source)) == source
end

@testset "CYAX-0252 step 3 frozen synthetic SuperRad batch manifest" begin
    guard_calls = Ref(0)
    manifest = S3.superrad_validation_manifest(collision_guard=coordinates -> begin
        guard_calls[] += 1
        @test length(coordinates) == 22
        true
    end)
    @test guard_calls[] == 1
    @test length(manifest.coordinates) == 22
    @test length(unique(getfield.(manifest.coordinates, :id))) == 22
    @test all(c -> c.mu_eV == sqrt(2.0) && c.rg_eV_inverse == c.alpha / c.mu_eV,
              manifest.coordinates)
    @test length(manifest.sha256) == 64
    @test all(isfinite, manifest.boundary_y)

    comparisons = S3.compare_superrad_manifest(manifest,
        coordinate -> (omega_r=0.2, w=0.0, branch=:fit, status=:FINITE,
                       saturation_strip=false, non_superradiant=false),
        coordinate -> (omega_r=0.2 + eps(Float64), w=0.0, branch=:fit,
                       status=:FINITE, saturation_strip=false,
                       non_superradiant=false);
        collision_guard=coordinates -> begin
            guard_calls[] += 1
            true
        end)
    @test length(comparisons.results) == 22
    @test comparisons.point_count == 22
    @test comparisons.failure_count == 0
    @test guard_calls[] == 2
    @test all(c -> haskey(c.relative_errors, :omega_r), comparisons.results)
    @test comparisons.maximum_relative_errors[:omega_r] > 0
    @test comparisons.results[1].reference_values.omega_r == 0.2 + eps(Float64)

    field_mismatch = S3.compare_superrad_batch(
        manifest.coordinates, x -> (omega_r=1.0, branch=:grid),
        x -> (omega_r=1.0, branch=:fit);
        collision_guard=xs -> true)
    @test field_mismatch.failure_count == 22
    @test all(c -> first(c.failures).category == :COMPARISON_LABEL_MISMATCH,
              field_mismatch.results)
    @test_throws Step3Error S3.compare_superrad_batch(
        manifest.coordinates, x -> (omega_r=1.0,), x -> (omega_r=1.0,);
        collision_guard=xs -> true, relative_tolerance=1e-12)

    callback_count = Ref(0)
    unavailable = S3.compare_superrad_batch(manifest.coordinates,
        x -> begin
            callback_count[] += 1
            callback_count[] == 4 && error("synthetic callback failure")
            (omega_r=1.0,)
        end,
        x -> (omega_r=1.0,);
        collision_guard=xs -> true)
    @test callback_count[] == length(manifest.coordinates)
    @test unavailable.point_count == length(manifest.coordinates)
    @test unavailable.failure_count == 1
    @test unavailable.results[4].julia_output_identities === nothing
    @test only(unavailable.results[4].failures).category == :JULIA_UNAVAILABLE
end

@testset "CYAX-0252 step 3 exact SR-1 collision guard" begin
    frozen_coordinates = [(0.20 + index / 100_000.0,
                           0.20 + index / 10_000.0) for index in 1:177]
    exclusions = [(name="excluded-$(index)", alpha=0.45 + index / 10_000.0,
                   spin=0.45 + index / 10_000.0) for index in 1:7]
    frozen_lists = (
        identity_sha256=S3.FROZEN_IDENTITY_SHA256,
        compressed_identity_sha256=repeat("c", 64),
        reference_coordinates=frozen_coordinates,
        named_exclusions=exclusions,
        reference_count=177,
        exclusion_count=7)
    batch = S3.superrad_validation_coordinates()
    public_spins = fill("0.31", S3.SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT)
    public_sample_bytes = Vector{UInt8}(codeunits(join(
        ["# synthetic two-column source"; ["1.0 $(spin)" for spin in public_spins]], "\n")))
    fixture_sha = bytes2hex(SHA.sha256(public_sample_bytes))
    public_sample = S3.parse_superrad_public_sample_spins(public_sample_bytes;
        expected_sha256=fixture_sha,
        expected_row_count=S3.SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT)

    guard = S3.verify_superrad_collision_guard(
        batch, frozen_lists, public_sample;
        expected_public_sample_sha256=fixture_sha)
    @test guard.status == "PASSED"
    @test guard.frozen_reference_count == 177
    @test guard.named_exclusion_count == 7
    @test guard.public_sample_row_count == 1838
    @test length(guard.batch_coordinates) == length(batch)
    @test length(guard.public_spin_match_counts) == length(batch)
    @test all(record.public_match_count == 0 for record in guard.public_spin_match_counts)
    @test bytes2hex(SHA.sha256(guard.bytes)) == guard.sha256
    @test guard.bytes == S3._canonical_json_bytes(guard.manifest)

    frozen_collision = merge(batch[1],
        (alpha=frozen_coordinates[1][1], spin=frozen_coordinates[1][2]))
    @test_throws Step3Error S3.verify_superrad_collision_guard(
        [frozen_collision], frozen_lists, public_sample;
        expected_public_sample_sha256=fixture_sha)

    named_collision = merge(batch[1],
        (alpha=exclusions[1].alpha, spin=exclusions[1].spin))
    @test_throws Step3Error S3.verify_superrad_collision_guard(
        [named_collision], frozen_lists, public_sample;
        expected_public_sample_sha256=fixture_sha)

    public_collision_spins = copy(public_spins)
    public_collision_spins[1] = string(batch[1].spin)
    collision_sample_bytes = Vector{UInt8}(codeunits(join(
        ["# synthetic two-column source";
         ["1.0 $(spin)" for spin in public_collision_spins]], "\n")))
    collision_sample_sha = bytes2hex(SHA.sha256(collision_sample_bytes))
    public_collision_sample = S3.parse_superrad_public_sample_spins(
        collision_sample_bytes; expected_sha256=collision_sample_sha,
        expected_row_count=S3.SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT)
    @test_throws Step3Error S3.verify_superrad_collision_guard(
        batch, frozen_lists, public_collision_sample;
        expected_public_sample_sha256=collision_sample_sha)

    wrong_sample = merge(public_sample,
        (bytes=Vector{UInt8}(codeunits("wrong fixture")),))
    @test_throws Step3Error S3.verify_superrad_collision_guard(
        batch, frozen_lists, wrong_sample;
        expected_public_sample_sha256=fixture_sha)
    short_sample = merge(public_sample,
        (spin_decimals=public_spins[1:10], row_count=10))
    @test_throws Step3Error S3.verify_superrad_collision_guard(
        batch, frozen_lists, short_sample;
        expected_public_sample_sha256=fixture_sha)
end

@testset "CYAX-0252 step 3 pinned public sample spin parser" begin
    source = Vector{UInt8}(codeunits(
        "# Posterior samples for M33_X-7\n# Columns: mass | spin\n" *
        "1.095393879e+01 6.054591336e-01\n" *
        "1.150074412e+01 6.433491772e-01\n"))
    source_sha = bytes2hex(SHA.sha256(source))
    parsed = S3.parse_superrad_public_sample_spins(source;
        expected_sha256=source_sha, expected_row_count=2)
    @test parsed.row_count == 2
    @test parsed.spin_decimals == ["6.054591336e-01", "6.433491772e-01"]
    @test reinterpret(UInt64,
                      Float64(S3._superrad_decimal_rational(parsed.spin_decimals[1], "fixture"))) ==
          reinterpret(UInt64, Float64(q(6054591336, 10^10)))
    @test_throws Step3Error S3.parse_superrad_public_sample_spins(source;
        expected_sha256=repeat("0", 64), expected_row_count=2)
    malformed = Vector{UInt8}(codeunits("1.0 0.7 unexpected\n"))
    @test_throws Step3Error S3.parse_superrad_public_sample_spins(malformed;
        expected_sha256=bytes2hex(SHA.sha256(malformed)), expected_row_count=1)
    malformed_mass = Vector{UInt8}(codeunits("not-a-mass 0.7\n"))
    @test_throws Step3Error S3.parse_superrad_public_sample_spins(malformed_mass;
        expected_sha256=bytes2hex(SHA.sha256(malformed_mass)), expected_row_count=1)
    nonfinite_mass = Vector{UInt8}(codeunits("1e1000 0.7\n"))
    @test_throws Step3Error S3.parse_superrad_public_sample_spins(nonfinite_mass;
        expected_sha256=bytes2hex(SHA.sha256(nonfinite_mass)), expected_row_count=1)
end

@testset "CYAX-0252 step 3 canonical JSON serialization" begin
    bytes = S3._canonical_json_bytes((z=1, a="quote \" slash \\ newline\n"))
    @test String(copy(bytes)) == "{\"a\":\"quote \\\" slash \\\\ newline\\n\",\"z\":1}"
    @test S3.parse_step3_json(bytes) == Dict{String,Any}("a" =>
        "quote \" slash \\ newline\n", "z" => BigInt(1))
    @test String(S3._canonical_json_bytes(Dict{String,Any}())) == "{}"
    @test String(S3._canonical_json_bytes(NamedTuple{()}(()))) == "{}"
    @test String(S3._canonical_json_bytes((empty=Dict{String,Any}(),))) ==
          "{\"empty\":{}}"
    encoded_array = S3._superrad_json_safe(reshape(Int32[1, 2, 3, 4], 2, 2))
    @test encoded_array.values isa Vector
    @test encoded_array.values == Int32[1, 2, 3, 4]
end

@testset "CYAX-0252 step 3 frozen SuperRad session manifest" begin
    manifest = S3.superrad_validation_manifest(collision_guard=coordinates -> true)
    verified = S3.verify_superrad_validation_manifest(manifest)
    @test verified.sha256 == manifest.sha256
    @test length(verified.coordinates) == 22

    altered_coordinates = copy(manifest.coordinates)
    altered_coordinates[1] = merge(altered_coordinates[1],
                                   (alpha=nextfloat(altered_coordinates[1].alpha),))
    altered_bytes = S3._superrad_manifest_bytes(altered_coordinates,
                                                 Float64(sqrt(1.0 / 2.0)))
    altered = merge(manifest, (coordinates=altered_coordinates,
        bytes=altered_bytes, sha256=bytes2hex(SHA.sha256(altered_bytes))))
    @test_throws Step3Error S3.verify_superrad_validation_manifest(altered)
end

function test_superrad_guard_record(manifest)
    batch_coordinates = [(id=String(coordinate.id),
        alpha_bits=string(reinterpret(UInt64, Float64(coordinate.alpha)), base=16, pad=16),
        spin_bits=string(reinterpret(UInt64, Float64(coordinate.spin)), base=16, pad=16))
        for coordinate in manifest.coordinates]
    spin_match_counts = [(id=String(coordinate.id),
        spin_bits=string(reinterpret(UInt64, Float64(coordinate.spin)), base=16, pad=16),
        public_match_count=0) for coordinate in manifest.coordinates]
    body = (schema="cyax252-superrad-preentry-guard-v1", status="PASSED",
            frozen_identity_sha256=S3.FROZEN_IDENTITY_SHA256,
            compressed_identity_sha256=repeat("c", 64),
            frozen_reference_count=S3.SUPERRAD_FROZEN_REFERENCE_COUNT,
            named_exclusion_count=S3.SUPERRAD_NAMED_EXCLUSION_COUNT,
            public_sample_sha256=S3.SUPERRAD_PUBLIC_SAMPLE_SHA256,
            public_sample_row_count=S3.SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT,
            batch_coordinates, public_spin_match_counts=spin_match_counts)
    bytes = S3._canonical_json_bytes(body)
    return merge(body, (bytes=bytes, sha256=bytes2hex(SHA.sha256(bytes)),
                        manifest=body))
end

@testset "CYAX-0252 step 3 PyCall-free session driver" begin
    manifest = S3.superrad_validation_manifest(collision_guard=coordinates -> true)
    guard_record = test_superrad_guard_record(manifest)
    grid = S3.SuperRadGridData(Float64[], Float64[], Float64[], Float64[],
                               "synthetic-grid",
                               S3._ordered_superrad_grid_sha256(Float64[], Float64[],
                                                               Float64[], Float64[]),
                               (320, 320))
    function callbacks(reference_evaluator; persist_stage!::Union{Nothing,Function}=nothing)
        counts = (preflight=Ref(0), factory=Ref(0), identity=Ref(0),
                  geometry=Ref(0), fail_geometry=Ref(false))
        stages = NamedTuple[]
        reference_session_factory = () -> begin
            counts.factory[] += 1
            (instance=:stub_reference, forced_fit_instance=:stub_forced_fit,
             evaluator=reference_evaluator)
        end
        preflight = () -> (counts.preflight[] += 1)
        reference_instance_check = instance -> instance === :stub_reference
        runtime_identity = () -> begin
            counts.identity[] += 1
            (superrad_version="0.3.0", source_sha256=repeat("a", 64),
             package_manifest_sha256=repeat("b", 64),
             resource_manifest_sha256=repeat("c", 64),
             python_version="synthetic", numpy_version="synthetic",
             scipy_version="1.18.0", qhull_version="synthetic",
             libm_identity=(path="synthetic-libm", symbol="pow"),
             qhull_identity=(classification="INFERENCE", source="synthetic",
                 version="synthetic", version_matches=(),
                 extension_sha256=repeat("d", 64), extension_bytes=1,
                 license_sha256=repeat("e", 64), license_bytes=1),
             qhull_options=(state="NOT_READ_FROM_LIVE_OBJECT",
                 classification="INFERENCE", source="synthetic",
                 options=("Qbb", "Qc", "Qz", "Q12", "Qt")),
             module_paths=(superrad_package="synthetic", rel_sca_cloud="synthetic",
                           numpy="synthetic", scipy="synthetic"),
             runtime_files=(), runtime_manifest_sha256=repeat("f", 64),
             scipy_source_receipt=(receipt_sha256=repeat("1", 64),
                 sdist_sha256=repeat("2", 64), interpnd_sha256=repeat("3", 64),
                 qhull_source_sha256=repeat("4", 64),
                 interpnd_locators="synthetic", qhull_locators="synthetic"),
             launcher_identity=(wheel_sha256=repeat("5", 64),
                 package_root="synthetic", pythonpath_before_sha256=repeat("6", 64),
                 pythonpath_after_sha256=repeat("7", 64),
                 pythonpath_prepend="synthetic"))
        end
        prepare_geometry = function (instance, geometry_grid, identity;
                                     boundary_binding, boundary_evidence,
                                     boundary_interpolators=nothing,
                                     record_stage)
            counts.geometry[] += 1
            @test instance === :stub_reference
            @test geometry_grid === grid
            @test identity.superrad_version == "0.3.0"
            @test boundary_binding === :shared_hull
            @test boundary_evidence == "synthetic boundary fixture"
            @test isnothing(boundary_interpolators)
            record_stage(:synthetic_inventory,
                         (role="wr", inventory_sha256=repeat("a", 64)))
            counts.fail_geometry[] && error("synthetic geometry failure")
            geometry_identity = (content_sha256=repeat("a", 64),
                point_count=4, simplex_count=2, inventory_sha256=repeat("b", 64),
                qhull_object_inventory_sha256=repeat("c", 64),
                coplanar_count=0, duplicate_point_count=0,
                nonincident_point_count=0, ledger_sha256=repeat("d", 64),
                code_sha256=repeat("d", 64))
            return (triangulations=:stub_triangulations,
                    boundary=(binding=:shared_hull,),
                    identities=Dict(:wr => geometry_identity))
        end
        reference_instance_check = session -> session.instance === :stub_reference &&
                                              session.forced_fit_instance === :stub_forced_fit
        stage_writer = (record, bytes) -> begin
            @test bytes isa Vector{UInt8}
            @test bytes2hex(SHA.sha256(S3._canonical_json_bytes(
                Base.structdiff(record, (record_sha256=record.record_sha256,))))) ==
                  record.record_sha256
            if !isnothing(persist_stage!)
                persist_stage!(record, bytes)
            end
            push!(stages, record)
        end
        return (; counts, stages, reference_session_factory, preflight,
                reference_instance_check, runtime_identity, prepare_geometry,
                stage_writer)
    end

    function run_driver(driver, run_manifest=manifest, run_guard=guard_record;
                        julia_evaluator=((coordinate, geometry_grid, triangulations) -> output))
        return S3.run_superrad_pycall_triangulation_validation(
            driver.reference_session_factory, grid, run_manifest, julia_evaluator;
            guard_record=run_guard, preflight=driver.preflight,
            reference_instance_check=driver.reference_instance_check,
            runtime_identity=driver.runtime_identity,
            prepare_geometry=driver.prepare_geometry,
            boundary_binding=:shared_hull,
            boundary_evidence="synthetic boundary fixture",
            reference_boundary_expectation=(coordinate, values) ->
                values.y > 1.0,
            stage_writer=driver.stage_writer)
    end

    persisted_comparison_directory = mktempdir(CYAX252_TEST_TMPDIR;
        prefix="i12-comparison-start-")
    persisted_writers = Cyax252PyCallHarnessLoadStub.superrad_pycall_scratch_writers(
        persisted_comparison_directory)
    comparison_start_checks = Ref(0)
    assert_comparison_start_persisted = () -> begin
        start_files = filter(name -> occursin("-comparison_start.json", name),
                             readdir(persisted_writers.stage_directory))
        @test length(start_files) == 1
        start_bytes = read(joinpath(persisted_writers.stage_directory,
                                    only(start_files)))
        @test occursin("\"stage\":\"comparison_start\"",
                       String(start_bytes))
        comparison_start_checks[] += 1
    end
    reference_evaluator = coordinate -> begin
        assert_comparison_start_persisted()
        s1_test_output(coordinate)
    end
    success_driver = callbacks(reference_evaluator;
        persist_stage! = persisted_writers.stage_writer)
    success = run_driver(success_driver; julia_evaluator=
        ((coordinate, geometry_grid, triangulations) -> begin
            assert_comparison_start_persisted()
            s1_test_output(coordinate)
        end))
    @test success.point_count == 22
    @test length(success.comparisons) == 22
    @test success.failure_count == 0
    @test success.status == :COMPLETE
    @test success.session_consumed
    @test comparison_start_checks[] == 2 * length(manifest.coordinates)
    @test all(isempty(record.failures) for record in success.comparisons)
    @test success_driver.counts.preflight[] == 1
    @test success_driver.counts.factory[] == 1
    @test success_driver.counts.identity[] == 1
    @test success_driver.counts.geometry[] == 1
    stage_names = String[record.stage for record in success_driver.stages]
    @test findfirst(==("runtime_identity"), stage_names) <
          findfirst(==("reference_factory"), stage_names)
    runtime_identity_record = only(filter(
        record -> record.stage == "runtime_identity", success_driver.stages))
    @test runtime_identity_record.payload.libm_identity ==
          (path="synthetic-libm", symbol="pow")
    @test "synthetic_inventory" in stage_names
    @test count(==("comparison_start"), stage_names) == 1
    @test count(==("comparison_point_outputs"), stage_names) == 22
    @test count(==("comparison_reference_boundary_expectation"), stage_names) ==
          count(coordinate -> startswith(String(coordinate.id), "map-boundary-"),
                manifest.coordinates)
    @test findfirst(==("comparison_start"), stage_names) <
          findfirst(==("comparison_point_outputs"), stage_names) <
          findfirst(==("comparison"), stage_names)
    @test maximum(findall(==("comparison_point_outputs"), stage_names)) <
          findfirst(==("comparison"), stage_names)
    @test all(success_driver.stages[index].predecessor_sha256 ==
              success_driver.stages[index - 1].record_sha256
              for index in 2:length(success_driver.stages))

    missing_identity_driver = callbacks(s1_test_output)
    incomplete_runtime_identity = () -> Base.structdiff(
        missing_identity_driver.runtime_identity(),
        (scipy_source_receipt=nothing,))
    missing_identity_result = run_driver(merge(missing_identity_driver,
        (runtime_identity=incomplete_runtime_identity,)))
    @test missing_identity_result.status == :FAILED
    @test missing_identity_result.failed_stage == "runtime_identity"
    @test occursin("scipy_source_receipt", missing_identity_result.failure.detail)
    @test !missing_identity_result.session_consumed

    missing_geometry_driver = callbacks(s1_test_output)
    incomplete_geometry_adapter = function (instance, geometry_grid, identity;
            boundary_binding, boundary_evidence, boundary_interpolators=nothing,
            record_stage)
        return (triangulations=:stub_triangulations,)
    end
    missing_geometry_result = run_driver(merge(missing_geometry_driver,
        (prepare_geometry=incomplete_geometry_adapter,)))
    @test missing_geometry_result.status == :FAILED
    @test missing_geometry_result.failed_stage == "geometry"
    @test occursin("boundary, identities", missing_geometry_result.failure.detail)
    @test !missing_geometry_result.session_consumed

    geometry_failure_driver = callbacks(s1_test_output)
    geometry_failure_driver.counts.fail_geometry[] = true
    geometry_failure = run_driver(geometry_failure_driver)
    @test geometry_failure.status == :FAILED
    @test geometry_failure.failed_stage == "geometry"
    @test !geometry_failure.session_consumed
    @test any(record -> record.stage == "synthetic_inventory",
              geometry_failure.stage_records)
    @test last(geometry_failure.stage_records).status == "FAILED"

    failing_coordinate = manifest.coordinates[6]
    exception_driver = callbacks(coordinate -> begin
        coordinate.id == failing_coordinate.id && error("stub reference failure")
        s1_test_output(coordinate)
    end)
    exception_result = run_driver(exception_driver; julia_evaluator=
        ((coordinate, geometry_grid, triangulations) -> s1_test_output(coordinate)))
    @test length(exception_result.comparisons) == 22
    @test exception_result.failure_count == 1
    @test only(exception_result.comparisons[6].failures).category == :REFERENCE_UNAVAILABLE

    mismatch_driver = callbacks(coordinate ->
        coordinate.id == first(manifest.coordinates).id ?
            merge(s1_test_output(coordinate),
                  (fit_real_eV=s1_test_output(coordinate).fit_real_eV + 0.001,)) :
            s1_test_output(coordinate))
    mismatch_result = run_driver(mismatch_driver; julia_evaluator=
        ((coordinate, geometry_grid, triangulations) -> s1_test_output(coordinate)))
    @test length(mismatch_result.comparisons) == 22
    @test mismatch_result.failure_count == 1
    @test only(mismatch_result.comparisons[1].failures).category == :VALUE_MISMATCH
    @test mismatch_result.comparisons[2].status == :COMPARED

    altered_coordinates = copy(manifest.coordinates)
    altered_coordinates[1] = merge(altered_coordinates[1],
                                   (alpha=nextfloat(altered_coordinates[1].alpha),))
    altered_bytes = S3._superrad_manifest_bytes(altered_coordinates,
                                                 Float64(sqrt(1.0 / 2.0)))
    altered_manifest = merge(manifest, (coordinates=altered_coordinates,
        bytes=altered_bytes, sha256=bytes2hex(SHA.sha256(altered_bytes))))
    guard_driver = callbacks(s1_test_output)
    guard_failure = run_driver(
        guard_driver, manifest, merge(guard_record, (status="COLLISION",)))
    @test guard_failure.status == :FAILED
    @test guard_failure.failed_stage == "preentry_guard"
    @test guard_driver.counts.factory[] == 0
    @test guard_driver.counts.preflight[] == 0

    manifest_driver = callbacks(coordinate -> output)
    manifest_failure = run_driver(manifest_driver, altered_manifest, guard_record)
    @test manifest_failure.status == :FAILED
    @test manifest_failure.failed_stage == "manifest"
    @test !manifest_failure.session_consumed
    @test manifest_driver.counts.factory[] == 0
    @test manifest_driver.counts.preflight[] == 0
end

@testset "CYAX-0252 step 3 hash-bound Qhull geometry port" begin
    points = Float64[0 0; 1 0; 1 1; 0 1]
    wr_simplices = Int64[0 1 2; 0 2 3]
    wi_simplices = Int64[0 1 3; 1 2 3]
    wr_bytes = S3.encode_superrad_triangulation(:wr, points, wr_simplices)
    wi_bytes = S3.encode_superrad_triangulation(:wi, points, wi_simplices)
    wr_sha = bytes2hex(SHA.sha256(wr_bytes))
    wi_sha = bytes2hex(SHA.sha256(wi_bytes))
    wr = S3.parse_superrad_triangulation(wr_bytes; expected_role=:wr)
    wi = S3.parse_superrad_triangulation(wi_bytes; expected_role=:wi)

    @test S3.SUPERRAD_TRIANGULATION_HEADER_BYTES ==
          length(S3.SUPERRAD_TRIANGULATION_MAGIC) + 24
    @test wr.role == :wr && wi.role == :wi
    @test reinterpret(UInt64, vec(wr.points)) == reinterpret(UInt64, vec(points))
    @test wr.simplices == UInt64.(wr_simplices)
    @test wr.content_sha256 == wr_sha
    @test S3.verify_superrad_triangulation(wi) == wi_sha
    @test_throws Step3Error S3.parse_superrad_triangulation(wr_bytes; expected_role=:wi)
    @test_throws Step3Error S3.parse_superrad_triangulation(wr_bytes[1:end-1]; expected_role=:wr)
    @test_throws Step3Error S3.encode_superrad_triangulation(:wr, points,
                                                              Int64[0 1 5])

    n = prod(S3.SUPERRAD_GRID_SHAPE)
    y = Vector{Float64}(undef, n)
    spin = fill(0.5, n)
    y[1:4] .= points[:, 1]
    spin[1:4] .= points[:, 2]
    for index in 5:n
        y[index] = index + 4.0
    end
    spin[1:4] .= points[:, 2]
    wr_values = 2.0 .* y .+ 3.0 .* spin
    wi_values = zeros(Float64, n)
    wi_values[4] = 1.0
    grid = SuperRadGridData(y, spin, wr_values, wi_values, repeat("a", 64),
        S3._ordered_superrad_grid_sha256(y, spin, wr_values, wi_values),
        S3.SUPERRAD_GRID_SHAPE)

    wr_bound = S3.bind_superrad_triangulation(wr, grid)
    wi_bound = S3.bind_superrad_triangulation(wi, grid)
    @test S3.verify_superrad_ordinate_binding(wr_bound, grid) ==
          wr_bound.ordinate_indices
    @test S3.verify_superrad_ordinate_identity(wr_bound)
    @test wr_bound.ordinate_indices == Int64[1, 2, 3, 4]
    ordinate_sha = S3.verify_superrad_ordinate_values(grid.wr, grid.wr; role=:wr)
    @test ordinate_sha == bytes2hex(SHA.sha256(reinterpret(UInt8, grid.wr)))
    changed_ordinates = copy(grid.wr)
    changed_ordinates[3] = nextfloat(changed_ordinates[3])
    @test_throws Step3Error S3.verify_superrad_ordinate_values(
        changed_ordinates, grid.wr; role=:wr)
    shifted_y = copy(grid.y)
    shifted_y[1] = nextfloat(shifted_y[1])
    shifted_grid = SuperRadGridData(shifted_y, copy(grid.spin), copy(grid.wr),
        copy(grid.wi), grid.source_sha256,
        S3._ordered_superrad_grid_sha256(shifted_y, grid.spin, grid.wr, grid.wi),
        grid.shape)
    @test_throws Step3Error S3.verify_superrad_ordinate_binding(wr_bound, shifted_grid)
    triangulations = S3.SuperRadTriangulationSet(
        wr_bound, wi_bound; boundary_binding=:shared_hull)
    center = S3.interpolate_superrad_grid(grid, triangulations, 0.5, 0.5)
    @test center.wr == 2.5
    @test center.wi == 0.5
    @test S3.interpolate_superrad_grid(grid, triangulations, 0.0, 0.0).wr == 0.0
    @test isnan(S3.interpolate_superrad_grid(grid, triangulations, -1e-12, 0.5).wr)
    @test isfinite(S3.interpolate_superrad_grid(
        grid, triangulations, -S3.SUPERRAD_FIND_SIMPLEX_TOLERANCE / 2, 0.5).wr)
    @test isnan(S3.interpolate_superrad_grid(
        grid, triangulations, -2 * S3.SUPERRAD_FIND_SIMPLEX_TOLERANCE, 0.5).wr)
    test_spin = 0.7
    test_map = superrad_y(0.05, test_spin)
    test_alpha = 0.05 + 0.5 * (test_map.L - 0.05)
    @test superrad_grid_point(test_alpha, test_spin, 10.0, grid,
                              triangulations).status == :FINITE
    @test triangulations.boundary_binding === :shared_hull
    @test_throws Step3Error S3.SuperRadTriangulationSet(
        wr_bound, wi_bound; boundary_binding=:shared_hull, wr_boundary=wr_bound)

    wr_boundary = S3.bind_superrad_triangulation(
        S3.parse_superrad_triangulation(
            S3.encode_superrad_triangulation(:wr_boundary, points, Int64[1 2 3]);
            expected_role=:wr_boundary), grid)
    wi_boundary = S3.bind_superrad_triangulation(
        S3.parse_superrad_triangulation(
            S3.encode_superrad_triangulation(:wi_boundary, points, Int64[1 2 3]);
            expected_role=:wi_boundary), grid)
    separate_boundary = S3.SuperRadTriangulationSet(
        wr_bound, wi_bound; boundary_binding=:separate_triangulations,
        wr_boundary, wi_boundary)
    @test separate_boundary.boundary_binding === :separate_triangulations
    @test S3.interpolate_superrad_grid(grid, separate_boundary, 1.0, 0.5).wr == 3.5
    @test superrad_grid_point(test_map.L, test_spin, 10.0, grid,
                              separate_boundary).status == :FINITE

    # The reference has a degenerate row first. A point just beyond its shared
    # face must be found through the valid neighboring row using the broad
    # opposite-face tolerance, while an unusable seed must fall back to source
    # row order. The unreferenced point at the center exercises that fallback.
    invalid_points = Float64[0 0; 1 0; 0 1; 1 1; 0.5 0.5]
    invalid_bytes = S3.encode_superrad_triangulation(
        :wr, invalid_points, Int64[0 3 4; 0 1 3])
    invalid = S3.parse_superrad_triangulation(invalid_bytes; expected_role=:wr)
    @test invalid.zero_area_simplices == [1]
    @test invalid.invalid_transform_simplices == [1]
    inventory_metadata = (source_sha256=repeat("c", 64),
        python_version="3.11.synthetic", numpy_version="1.synthetic",
        scipy_version="1.synthetic", qhull_version="1.synthetic",
        qhull_options="synthetic")
    scipy_invalid_neighbors = map(index -> index == 0 ? -1 : index - 1,
                                  invalid.neighbors)
    inventory = S3.SuperRadReferenceInventory(:wr, [1],
        invalid.nonincident_points, invalid.simplices,
        zeros(Int64, 0, 3), inventory_metadata;
        neighbors=scipy_invalid_neighbors)
    inventory_sha = S3.verify_superrad_reference_inventory(invalid, inventory)
    @test occursin(r"^[0-9a-f]{64}$", inventory_sha)
    bad_scipy_neighbors = copy(scipy_invalid_neighbors)
    bad_scipy_neighbors[1, 1] = 0
    @test_throws Step3Error S3.verify_superrad_reference_inventory(invalid,
        S3.SuperRadReferenceInventory(:wr, [1], invalid.nonincident_points,
            invalid.simplices, zeros(Int64, 0, 3), inventory_metadata;
            neighbors=bad_scipy_neighbors))
    @test_throws Step3Error S3.verify_superrad_reference_inventory(invalid,
        S3.SuperRadReferenceInventory(:wr, Int64[], Int64[], invalid.simplices,
            zeros(Int64, 0, 3), inventory_metadata))
    broad_probe = 0.5 * S3.SUPERRAD_BROAD_SIMPLEX_TOLERANCE
    invalid_location = S3._locate_superrad_simplex(
        invalid, 0.5 - broad_probe / 2, 0.5 + broad_probe / 2)
    @test invalid_location !== nothing
    @test invalid_location.simplex == 2
    @test invalid_location.weights[2] < -S3.SUPERRAD_FIND_SIMPLEX_TOLERANCE
    @test invalid_location.weights[2] >= -S3.SUPERRAD_BROAD_SIMPLEX_TOLERANCE
    @test S3._locate_superrad_simplex(
        invalid, 0.5 - 1.5 * broad_probe,
        0.5 + 1.5 * broad_probe) === nothing
    @test S3._locate_superrad_simplex(invalid, -1e-12, 0.5) === nothing

    orphan_points = Float64[points; 0.5 0.5]
    orphan = S3.parse_superrad_triangulation(
        S3.encode_superrad_triangulation(:wr, orphan_points, wr_simplices);
        expected_role=:wr)
    @test orphan.nonincident_points == [5]
    orphan_location = S3._locate_superrad_simplex(orphan, 0.5, 0.5)
    @test orphan_location !== nothing
    @test orphan_location.simplex == 1

    mktempdir(CYAX252_TEST_TMPDIR) do directory
        path = joinpath(directory, "wr.synthetic.cyaxt")
        write(path, wr_bytes)
        loaded = S3.load_superrad_triangulation(path;
            expected_role=:wr,
            expected_schema_version=Int(S3.SUPERRAD_TRIANGULATION_VERSION),
            expected_content_sha256=wr_sha)
        @test loaded.content_sha256 == wr_sha
        @test isempty(loaded.compressed_sha256)
        @test S3.read_superrad_triangulation_asset(wr_bytes;
            expected_role=:wr,
            expected_schema_version=Int(S3.SUPERRAD_TRIANGULATION_VERSION),
            expected_content_sha256=wr_sha).content_sha256 == wr_sha
        @test S3.bind_superrad_triangulation(loaded, grid).ordinate_indices ==
              wr_bound.ordinate_indices
        @test_throws Step3Error S3.load_superrad_triangulation(path;
            expected_role=:wr,
            expected_schema_version=Int(S3.SUPERRAD_TRIANGULATION_VERSION),
            expected_content_sha256=repeat("0", 64))
        @test_throws Step3Error S3.read_superrad_triangulation_asset(wr_bytes;
            expected_role=:wr, expected_schema_version=0,
            expected_content_sha256=wr_sha)
    end

    wr_bound.origins[1, 1] += 0.1
    @test_throws Step3Error S3.verify_superrad_triangulation(wr_bound)

    structured_points = Matrix{Float64}(undef, 16, 2)
    for j in 0:3, i in 0:3
        index = 4j + i + 1
        structured_points[index, 1] = i / 3
        structured_points[index, 2] = j / 3
    end
    structured_simplices = Matrix{Int64}(undef, 18, 3)
    row = 0
    point_index(i, j) = 4j + i
    for j in 0:2, i in 0:2
        p00, p10 = point_index(i, j), point_index(i + 1, j)
        p11, p01 = point_index(i + 1, j + 1), point_index(i, j + 1)
        row += 1
        structured_simplices[row, :] .= (p00, p10, p11)
        row += 1
        structured_simplices[row, :] .= (p00, p11, p01)
    end
    structured_y = Vector{Float64}(undef, n)
    structured_spin = fill(0.5, n)
    structured_y[1:16] .= structured_points[:, 1]
    structured_spin[1:16] .= structured_points[:, 2]
    for index in 17:n
        structured_y[index] = index + 4.0
    end
    structured_wr = 2.0 .* structured_y .+ 3.0 .* structured_spin
    structured_wi = zeros(Float64, n)
    structured_grid = SuperRadGridData(
        structured_y, structured_spin, structured_wr, structured_wi, repeat("b", 64),
        S3._ordered_superrad_grid_sha256(structured_y, structured_spin,
                                         structured_wr, structured_wi),
        S3.SUPERRAD_GRID_SHAPE)
    structured = S3.bind_superrad_triangulation(
        S3.parse_superrad_triangulation(
            S3.encode_superrad_triangulation(:wr, structured_points,
                                             structured_simplices);
            expected_role=:wr), structured_grid)
    for (yy, aa) in ((0.13, 0.22), (0.37, 0.76), (0.88, 0.41),
                     (0.51, 0.5), (0.02, 0.99), (0.97, 0.03))
        interpolated = S3.interpolate_superrad_triangulation(
            structured, structured_wr, yy, aa)
        @test isapprox(interpolated, 2yy + 3aa; rtol=16eps(Float64), atol=1e-15)
    end
end
