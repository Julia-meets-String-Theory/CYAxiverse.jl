using Test
using Nemo
using SHA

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

function test_npz_archive(arrays::NamedTuple)
    archive = IOBuffer()
    entries = Tuple[]
    for (key, array) in pairs(arrays)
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
        return KernelObservation(:ROOT_QUALIFIED, q(1, 2), 2 * carrier;
                                 diagnostics=(depth=job.depth, precision=job.precision,
                                              synthetic=true))
    end
    table = build_r_table(node_list, grid;
        expected_identity_sha256=node_list.content_sha256,
        mass_for_node=node -> q(1),
        mu_for_node=node -> q(1, 100),
        threshold_for_node=node -> q(1, 1000),
        kernel_job,
        builder_identity=repeat("a", 64),
        kernel_config_identity=repeat("b", 64))
    return table, calls
end

@testset "CYAX-0252 step 3 local validation environment" begin
    @test ENV["TMPDIR"] == CYAX252_TEST_TMPDIR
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

    grid, node_list = synthetic_grid(BR[q(1, 50), q(1, 25)],
                                     BR[q(3, 5), q(4, 5)])
    contexts = NamedTuple[]
    kernel_job = function (node, job, context)
        push!(contexts, context)
        return KernelObservation(:ROOT_QUALIFIED, q(1), q(1, 100))
    end
    table = build_r_table(node_list, grid;
        mu_for_node=node -> q(1, 100), kernel_job,
        builder_identity=repeat("c", 64), kernel_config_identity=repeat("d", 64))
    @test length(contexts) == length(node_list.nodes) * length(S3.KERNEL_JOBS)
    @test all(row -> row.mass_msun == S3.PREREGISTERED_NODE_MASS_MSUN, table.rows)
    @test all(row -> Nemo.overlaps(row.threshold_eV,
                                  S3.pair_threshold_eV(parent(row.threshold_eV))),
              table.rows)
end

@testset "CYAX-0252 step 3 synthetic R table build and hash-before-use" begin
    grid, node_list = synthetic_grid(BR[q(1, 50), q(1, 25)], BR[q(3, 5), q(4, 5)])
    table, calls = synthetic_table(grid, node_list)
    @test calls[] == 4 * length(node_list.nodes)
    @test all(row -> row.status == :QUALIFIED, table.rows)
    @test all(row -> row.mass_msun == q(1), table.rows)
    @test all(row -> row.mu_eV == q(1, 100), table.rows)
    @test all(row -> row.threshold_eV == q(1, 1000), table.rows)
    @test all(row -> Nemo.contains_zero(row.r_value - parent(row.r_value)(2)), table.rows)
    @test verify_table(table) == table.sha256

    interpolated = interpolate_r(table, q(3, 100), q(7, 10))
    @test Nemo.contains_zero(interpolated.r - parent(interpolated.r)(2))
    @test Nemo.contains_zero(interpolated.margin)
    @test length(interpolated.vertices) == 4

    push!(table.bytes, 0x00)
    @test_throws Step3Error verify_table(table)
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
end

@testset "CYAX-0252 step 3 safeguarded Newton controls" begin
    R = Nemo.ArbField(192)
    C = Nemo.AcbField(192)
    h_real = R(Nemo.QQ(q(1, BigInt(2)^80)))
    h = C(h_real)
    mu = R(1)
    start = C(R(Nemo.QQ(q(1, 10))))

    trial_points = BR[q(1, 10) + q(999, 20) / (2^k) for k in 0:12]
    residual = function (z)
        for (k, x) in enumerate(trial_points)
            target = R(Nemo.QQ(x))
            if iszero(real(z) - target) && iszero(imag(z))
                if k < 5
                    throw(KernelFailure(:DOMAIN_REJECTED, :synthetic_domain,
                                        "manufactured line-search trial is outside the domain"))
                end
            end
        end
        Nemo.is_positive(real(z) - R(4)) &&
            throw(KernelFailure(:DOMAIN_REJECTED, :synthetic_domain,
                                "manufactured root-search domain"))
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
    @test stencil_error.category == :DOMAIN_REJECTED
    @test stencil_error.operation == :synthetic_stencil
end

@testset "CYAX-0252 step 3 SuperRad Float64 formula surface" begin
    fits = S3.SuperRadFits(zeros(3, 4), zeros(4, 3), zeros(4, 3))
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
    @test length(compared) == 1
    @test_throws Step3Error S3.compare_superrad_batch(coords,
        x -> (y=1.0,), x -> (y=1.0,);
        collision_guard=xs -> false)
end

@testset "CYAX-0252 step 3 hash-bound SuperRad resource adapters" begin
    fits = SuperRadFits(zeros(3, 4), zeros(4, 3), zeros(4, 3))
    fits_bytes = test_npz_archive((amat1=fits.amat1, bmat1=fits.bmat1,
                                  cmat1=fits.cmat1))
    fits_sha = bytes2hex(SHA.sha256(fits_bytes))
    n = prod(S3.SUPERRAD_GRID_SHAPE)
    y = reshape(Float64.(1:n), S3.SUPERRAD_GRID_SHAPE)
    spin = fill(0.5, S3.SUPERRAD_GRID_SHAPE)
    alpha = fill(0.05, S3.SUPERRAD_GRID_SHAPE)
    wr = fill(0.98, S3.SUPERRAD_GRID_SHAPE)
    wi = fill(-10.0, S3.SUPERRAD_GRID_SHAPE)
    wr[1, 1] = NaN
    grid_bytes = test_npz_archive((y=y, a=spin, alpha=alpha, wr=wr, wi=wi))
    grid_sha = bytes2hex(SHA.sha256(grid_bytes))

    mktempdir(CYAX252_TEST_TMPDIR) do directory
        fits_path = joinpath(directory, "fits.synthetic")
        grid_path = joinpath(directory, "grid.synthetic")
        write(fits_path, fits_bytes)
        write(grid_path, grid_bytes)
        loaded_fits = S3.load_superrad_fits(fits_path; expected_sha256=fits_sha)
        loaded_grid = S3.load_superrad_grid(grid_path; expected_sha256=grid_sha)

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
    @test length(comparisons) == 22
    @test guard_calls[] == 2
    @test all(c -> haskey(c.relative_errors, :omega_r), comparisons)
    @test comparisons[1].reference_values.omega_r == 0.2 + eps(Float64)

    @test_throws Step3Error S3.compare_superrad_batch(
        manifest.coordinates, x -> (omega_r=1.0, branch=:grid),
        x -> (omega_r=1.0, branch=:fit);
        collision_guard=xs -> true)
    @test_throws Step3Error S3.compare_superrad_batch(
        manifest.coordinates, x -> (omega_r=1.0,), x -> (omega_r=1.0,);
        collision_guard=xs -> true, relative_tolerance=1e-12)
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
    triangulations = S3.SuperRadTriangulationSet(
        wr_bound, wi_bound; boundary_binding=:shared_hull)
    center = S3.interpolate_superrad_grid(grid, triangulations, 0.5, 0.5)
    @test center.wr == 2.5
    @test center.wi == 0.5
    @test S3.interpolate_superrad_grid(grid, triangulations, 0.0, 0.0).wr == 0.0
    @test isnan(S3.interpolate_superrad_grid(grid, triangulations, -1e-12, 0.5).wr)
    @test isfinite(S3.interpolate_superrad_grid(grid, triangulations, -1e-15, 0.5).wr)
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

    wr_compressed_sha = bytes2hex(SHA.sha256(wr_bytes))
    mktempdir(CYAX252_TEST_TMPDIR) do directory
        path = joinpath(directory, "wr.synthetic.zst")
        write(path, wr_bytes) # synthetic identity codec; no zstd package is loaded
        loaded = S3.load_superrad_triangulation(path;
            decompress_zstd=identity,
            expected_role=:wr,
            expected_content_sha256=wr_sha,
            expected_compressed_sha256=wr_compressed_sha)
        @test loaded.content_sha256 == wr_sha
        @test loaded.compressed_sha256 == wr_compressed_sha
        @test S3.bind_superrad_triangulation(loaded, grid).ordinate_indices ==
              wr_bound.ordinate_indices
        @test_throws Step3Error S3.load_superrad_triangulation(path;
            decompress_zstd=identity,
            expected_role=:wr,
            expected_content_sha256=repeat("0", 64),
            expected_compressed_sha256=wr_compressed_sha)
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
