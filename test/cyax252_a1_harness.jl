using Test
using Nemo
using SHA
using Dates
using InteractiveUtils

const CYAX252_A1_TMPDIR = get(ENV, "CYAX252_STEP3_TMPDIR", "")
isempty(CYAX252_A1_TMPDIR) &&
    error("CYAX252_STEP3_TMPDIR must be set before loading A1 tests")
isabspath(CYAX252_A1_TMPDIR) || error("CYAX252_STEP3_TMPDIR must be absolute")
mkpath(CYAX252_A1_TMPDIR)

include(joinpath(@__DIR__, "..", "scripts", "cyax252_step3", "a1_harness.jl"))
using .Cyax252A1Harness

const A1H = Cyax252A1Harness
const A1S3 = A1H.S3
const A1BR = Rational{BigInt}
aq(n::Integer, d::Integer=1) = BigInt(n)//BigInt(d)
sha_token(char::Char) = repeat(string(char), 64)

function synthetic_a1_table()
    alpha_axis = A1BR[aq(1, 10), aq(1, 5)]
    spin_axis = A1BR[aq(1, 2), aq(3, 5)]
    nodes = A1S3.TensorNode[]
    for alpha in alpha_axis, spin in spin_axis
        push!(nodes, A1S3.TensorNode("s$(length(nodes) + 1)", alpha, spin))
    end
    node_list = A1S3.synthetic_node_list(nodes)
    grid = A1S3.GridSpec(alpha_axis, spin_axis, length(nodes), node_list.content_sha256)
    kernel_job = (node, job, context) -> A1S3.KernelObservation(
        :ROOT_QUALIFIED, context.mu_eV/2,
        context.mu_eV * node.alpha^8 * node.spin / 48;
        diagnostics=(synthetic=true, depth=job.depth, bits=job.bits))
    return A1S3.build_r_table(node_list, grid;
        expected_identity_sha256=node_list.content_sha256,
        mass_for_node=node -> aq(1),
        threshold_for_node=node -> A1S3.pair_threshold_eV(Nemo.ArbField(402);
                                                         mass_msun=aq(1)),
        kernel_job, builder_identity=sha_token('a'),
        kernel_config_identity=sha_token('b'), comparison_bits=402)
end

function synthetic_full_a1_table(; matching_synthetic_r::Bool=false)
    nodes = [A1S3.TensorNode("fixture-node-$index", alpha, spin)
        for (index, (alpha, spin)) in enumerate(
            [(alpha, spin) for alpha in A1H.A1_NODE_ALPHAS for spin in A1H.A1_SPINS])]
    node_list = A1S3.synthetic_node_list(nodes)
    grid = A1S3.GridSpec(A1H.A1_NODE_ALPHAS, A1H.A1_SPINS, 77,
                         node_list.content_sha256)
    kernel_job = (node, job, context) -> begin
        growth = matching_synthetic_r ?
            context.mu_eV * node.alpha^8 * node.spin / 48 : context.mu_eV / 2
        growth *= 1 + BigInt(job.depth)//BigInt(10)^9
        A1S3.KernelObservation(:ROOT_QUALIFIED, context.mu_eV / 2, growth;
            diagnostics=(synthetic=true, job=[job.bits, job.depth]))
    end
    return A1S3.build_r_table(node_list, grid;
        expected_identity_sha256=node_list.content_sha256,
        mass_for_node=node -> aq(1),
        threshold_for_node=node -> A1S3.pair_threshold_eV(Nemo.ArbField(402);
                                                         mass_msun=aq(1)),
        kernel_job, builder_identity=sha_token('a'),
        kernel_config_identity=sha_token('b'), comparison_bits=402)
end

function synthetic_fixture_runner(input, job)
    node = A1S3.TensorNode(A1H._coordinate_id((input.alpha, input.spin)),
                           input.alpha, input.spin)
    mu = A1S3._node_mu_eV(node, input.mass_msun, 402)
    growth = mu * input.alpha^8 * input.spin / 48 *
             (1 + BigInt(job.depth)//BigInt(10)^9)
    return A1S3.KernelObservation(:ROOT_QUALIFIED, mu / 2, growth;
        diagnostics=(synthetic=true, depth=job.depth, bits=job.bits))
end

function synthetic_a1_coverage()
    node_coordinates = [(alpha=alpha, spin=spin) for alpha in A1H.A1_NODE_ALPHAS
                        for spin in A1H.A1_SPINS]
    nodes = [A1S3.TensorNode("coverage-node-$index", point.alpha, point.spin)
             for (index, point) in enumerate(node_coordinates)]
    heldout_coordinates = [(alpha=alpha, spin=spin) for alpha in A1H.A1_HELDOUT_ALPHAS
                           for spin in A1H.A1_MIDPOINT_SPINS]
    heldouts = [(id="coverage-heldout-$index", alpha=point.alpha, spin=point.spin)
                for (index, point) in enumerate(heldout_coordinates)]
    fake_table = (node_list=(nodes=nodes,),
        rows=[(node=node, status=:QUALIFIED) for node in nodes])
    seed_presence = Dict((node.alpha, node.spin) => :present for node in nodes)
    selection = A1H.frozen_a1_memberships(nodes, heldouts;
                                           presence_by_coordinate=seed_presence)
    seams = [A1H.A1SeamComparison(point.id, :present, aq(1), aq(1), aq(0))
             for point in (selection.a1_3_seams..., selection.pr1_seams...)]
    grid_rows = [A1H.A1GridComparison(point.id, point.alpha, point.spin, :present,
        aq(1), aq(1), aq(1), aq(1)) for point in selection.a1_4_grid]
    heldout_rows = [A1H.A1HeldoutComparison(point.id, point.alpha, point.spin,
        :present, aq(1), aq(1)) for point in selection.heldouts]
    runtime_inputs = (heldouts=heldouts,)
    return A1H._coverage_from_outputs(fake_table, runtime_inputs, seams,
                                       grid_rows, heldout_rows)
end

function synthetic_a1_superrad()
    fits = A1S3.SuperRadFits(zeros(3, 4), zeros(4, 3), zeros(4, 3))
    fit_data = A1S3.SuperRadFitData(fits, repeat("a", 64),
        A1S3._superrad_float_arrays_sha256(fits.amat1, fits.bmat1, fits.cmat1))
    points = Float64[0.0 0.6; 1.0 0.6; 0.0 0.995; 1.0 0.995]
    simplices = Int64[0 1 3; 0 3 2]
    y = [0.0, 1.0, 0.0, 1.0]
    spins = [0.6, 0.6, 0.995, 0.995]
    wr = [1.0, 2.0, 1.0, 2.0]
    wi = [-2.0, -3.0, -2.0, -3.0]
    order_sha = A1S3._ordered_superrad_grid_sha256(y, spins, wr, wi)
    grid = A1S3.SuperRadGridData(y, spins, wr, wi, repeat("b", 64),
        order_sha, (320, 320))
    wr_tri = A1S3.bind_superrad_triangulation(
        A1S3.parse_superrad_triangulation(
            A1S3.encode_superrad_triangulation(:wr, points, simplices);
            expected_role=:wr), grid)
    wi_tri = A1S3.bind_superrad_triangulation(
        A1S3.parse_superrad_triangulation(
            A1S3.encode_superrad_triangulation(:wi, points, simplices);
            expected_role=:wi), grid)
    triangulations = A1S3.SuperRadTriangulationSet(wr_tri, wi_tri;
        boundary_binding=:shared_hull)
    return (grid, triangulations, fit_data)
end

function evidence(compatible::Bool)
    return A1S3.RowEvidence(true, true, true, true, true, 0.5, false, true,
        false, compatible ? (true, true) : (false, false), false, :synthetic)
end

@testset "CYAX-0252 A1 harness checks and identity boundaries" begin
    expected = Dict{String,String}(key => sha_token('a') for key in A1H.A1_IDENTITY_FIELDS)
    observed = copy(expected)
    check1 = A1H.a1_check_1(expected, observed;
        expected_table_sha256=sha_token('b'),
        recorded_table_sha256=sha_token('b'),
        consumed_table_sha256=sha_token('b'))
    @test check1.status == :PASS
    observed["builder"] = sha_token('c')
    @test A1H.a1_check_1(expected, observed;
        expected_table_sha256=sha_token('b'),
        recorded_table_sha256=sha_token('b'),
        consumed_table_sha256=sha_token('b')).status == :FAIL

    fit = [A1H.A1RateComparison("fit-1", :present, aq(101, 100), aq(1), "node")]
    nlo = [A1H.A1RateComparison("nlo-1", :present, aq(104, 100), aq(1), "node")]
    check2 = A1H.a1_check_2(fit, nlo; expected_fit_count=1, expected_nlo_count=1)
    @test check2.status == :PASS
    @test check2.details["census_root_supplementary_comparison"] == "NONE_BOUND"
    limited_fit = [A1H.A1RateComparison("fit-limited", :reference_limited, nothing, nothing,
                                          "census")]
    @test A1H.a1_check_2(limited_fit, nlo).status == :FAIL

    comparison_field = Nemo.ArbField(128)
    ambiguous_zero = A1S3._parse_canonical_arb("1p-1+/-1p0", comparison_field)
    ambiguous_fit = [A1H.A1RateComparison("ambiguous-fit", :present,
        comparison_field(1) + comparison_field(Nemo.QQ(aq(1, 50))) + ambiguous_zero,
        comparison_field(1), "node")]
    ambiguous_fit_check = A1H.a1_check_2(ambiguous_fit, nlo;
        expected_fit_count=1, expected_nlo_count=1)
    @test ambiguous_fit_check.status == :FAIL
    @test only(ambiguous_fit_check.details["superrad_fit"]["results"])["status"] ==
          "AMBIGUOUS"
    @test A1H._endpoint_compatibility(comparison_field(Nemo.QQ(aq(1, 2))),
        comparison_field(Nemo.QQ(aq(3, 4))), comparison_field(1)) == (true, true)
    @test A1H._endpoint_compatibility(comparison_field(Nemo.QQ(aq(5, 4))),
        comparison_field(Nemo.QQ(aq(3, 2))), comparison_field(1)) == (false, false)
    @test A1H._endpoint_compatibility(ambiguous_zero, ambiguous_zero,
        comparison_field(1)) == (nothing, nothing)
    @test A1H._registered_domain(aq(1, 2), aq(3, 4))
    @test !A1H._registered_domain(aq(1000), aq(3, 4))

    seams = [A1H.A1SeamComparison("seam-1", :present, aq(1), aq(101, 100), aq(1, 1000))]
    check3 = A1H.a1_check_3(seams; expected_count=1)
    @test check3.status == :PASS
    encoded_d = check3.details["D"]
    @test encoded_d isa String
    @test occursin("+/-", encoded_d)
    parsed_d = A1H._parse_c2_scalar(encoded_d)
    @test parsed_d isa Nemo.ArbFieldElem
    @test A1S3.canonical_scalar(parsed_d) == encoded_d
    @test A1H.a1_check_3([A1H.A1SeamComparison("seam-missing", :reference_limited,
        nothing, nothing, nothing)]).status == :FAIL
    ambiguous_seam = [A1H.A1SeamComparison("ambiguous-seam", :present,
        comparison_field(1), comparison_field(1) + ambiguous_zero,
        comparison_field(0))]
    ambiguous_seam_check = A1H.a1_check_3(ambiguous_seam; expected_count=1)
    @test ambiguous_seam_check.status == :FAIL
    @test only(ambiguous_seam_check.details["results"])["status"] == "AMBIGUOUS"

    grid_checks = [A1H.A1GridComparison("grid-1", aq(1, 10), aq(96, 100), :present,
        aq(1001, 1000), aq(1), aq(100001, 100000), aq(1))]
    @test A1H.a1_check_4(grid_checks; expected_count=1).status == :PASS
    ambiguous_grid = [A1H.A1GridComparison("ambiguous-grid", aq(1, 10), aq(4, 5),
        :present, comparison_field(1) + ambiguous_zero, comparison_field(1),
        comparison_field(1), comparison_field(1))]
    ambiguous_grid_check = A1H.a1_check_4(ambiguous_grid; expected_count=1)
    @test ambiguous_grid_check.status == :FAIL
    @test only(ambiguous_grid_check.details["results"])["status"] == "AMBIGUOUS"
    high_spin_bad = [A1H.A1GridComparison("blind", aq(85, 1000), aq(9725, 10000),
        :present, aq(1), aq(1), aq(1), aq(1); high_spin_provenance_ok=false)]
    high_spin_diagnostic = A1H.a1_check_4(high_spin_bad; expected_count=1)
    @test high_spin_diagnostic.status == :PASS
    @test only(high_spin_diagnostic.details["results"])["high_spin_provenance_diagnostic"] == false
    check5 = A1H.a1_check_5()
    @test check5.status == :UNGATED
    @test check5.details["label"] == "RECON_SATURATION_EDGE_SINGLE_SOURCE"

    converged = [
        A1H.A1NodeResidual("n1", aq(2, 100), aq(60, 100), :QUALIFIED,
                           aq(1), aq(1), aq(1, 1000)),
        A1H.A1NodeResidual("n2", aq(3, 100), aq(60, 100), :QUALIFIED,
                           aq(101, 100), aq(1), aq(1, 1000)),
        A1H.A1NodeResidual("n3", aq(4, 100), aq(60, 100), :QUALIFIED,
                           aq(98, 100), aq(1), aq(1, 1000)),
        A1H.A1NodeResidual("n4", aq(5, 100), aq(60, 100), :QUALIFIED,
                           aq(975, 1000), aq(1), aq(1, 1000)),
    ]
    small_alphas = A1BR[aq(2, 100), aq(3, 100), aq(4, 100), aq(5, 100)]
    check6 = A1H.a1_check_6(converged; expected_spins=1,
                            expected_alphas=small_alphas)
    @test check6.status == :PASS
    @test any(item -> get(item, "status", "") == "EXEMPT_SIGN_CROSSING",
              only(check6.details["rows"])["adjacent"])

    limited_row = [converged[1],
        A1H.A1NodeResidual("limited", aq(3, 100), aq(60, 100), :REFERENCE_LIMITED,
                           nothing, nothing, nothing), converged[3], converged[4]]
    limited_check = A1H.a1_check_6(limited_row; expected_spins=1,
                                   expected_alphas=small_alphas)
    @test limited_check.status == :FAIL
    @test limited_check.details["unavailable_count"] == 2
    @test only(limited_check.details["rows"])["adjacent"][end]["status"] == "PASS"
    first_limited = [
        A1H.A1NodeResidual("first-limited", aq(2, 100), aq(60, 100),
                           :REFERENCE_LIMITED, nothing, nothing, nothing),
        converged[2]]
    first_limited_check = A1H.a1_check_6(first_limited; expected_spins=1,
                                         expected_alphas=small_alphas[1:2])
    @test first_limited_check.status == :FAIL
    @test first_limited_check.details["unavailable_count"] == 2

    ambiguous_residuals = [
        A1H.A1NodeResidual("ambiguous", aq(2, 100), aq(60, 100), :QUALIFIED,
            comparison_field(1) + ambiguous_zero, comparison_field(1),
            comparison_field(Nemo.QQ(aq(1, 1000)))),
        A1H.A1NodeResidual("known", aq(3, 100), aq(60, 100), :QUALIFIED,
            comparison_field(2), comparison_field(1),
            comparison_field(Nemo.QQ(aq(1, 1000))))]
    ambiguous_check = A1H.a1_check_6(ambiguous_residuals; expected_spins=1,
        expected_alphas=A1BR[aq(2, 100), aq(3, 100)])
    @test ambiguous_check.status == :FAIL
    @test only(ambiguous_check.details["rows"])["first_test"]["status"] == "UNAVAILABLE"
    @test only(ambiguous_check.details["rows"])["adjacent"][1]["status"] == "UNAVAILABLE"
    ambiguous_margin = [
        A1H.A1NodeResidual("margin-a", aq(2, 100), aq(60, 100), :QUALIFIED,
            comparison_field(1), comparison_field(1), ambiguous_zero),
        A1H.A1NodeResidual("margin-b", aq(3, 100), aq(60, 100), :QUALIFIED,
            comparison_field(1), comparison_field(1),
            comparison_field(Nemo.QQ(aq(1, 1000))))]
    ambiguous_margin_check = A1H.a1_check_6(ambiguous_margin; expected_spins=1,
        expected_alphas=A1BR[aq(2, 100), aq(3, 100)])
    @test only(ambiguous_margin_check.details["rows"])["adjacent"][1]["status"] == "UNAVAILABLE"

    replay = A1H.a1_check_7([evidence(true), evidence(false)];
        multiplicities=[1, 1], expected_count=2, target=1,
        overlap_ids=["synthetic-overlap"], original_status="SYNTHETIC_PASS")
    @test replay.status == :PASS
    @test replay.details["tally"]["counts"]["C"] == 1
    @test replay.details["overlap_ids"] == ["synthetic-overlap"]

    replay_mu = aq(27, 10^14)
    replay_alpha = replay_mu * A1H.WP.c13_g_ev_inverse_per_msun()
    overlap_nodes = [A1S3.TensorNode("replay-overlap", replay_alpha, aq(3, 5))]
    overlap_rows = [(row_id="synthetic-overlap", mass_msun=aq(1), spin=aq(3, 5)),
                    (row_id="synthetic-nonoverlap", mass_msun=aq(1), spin=aq(2, 3))]
    @test A1H._replay_node_overlap_ids(overlap_rows, overlap_nodes, replay_mu) ==
          ["synthetic-overlap"]

    held = [A1H.A1HeldoutComparison("hold-1", aq(3, 20), aq(9, 20), :present,
                                    aq(10005, 10000), aq(1))]
    held_check = A1H.a1_check_8(held; expected_count=1)
    @test held_check.status == :PASS
    @test_throws A1H.A1Error A1H.a1_check_8(held; expected_count=1,
        node_coordinates=Set([(aq(3, 20), aq(9, 20))]))

    coverage = [A1H.A1CoverageCoordinate("limited-node", aq(1, 10), aq(1, 2),
                                        ["node"], :reference_limited)]
    coverage_check = A1H.nb4_coverage(coverage; expected_distinct=1,
        expected_membership_counts=Dict("node" => 1))
    @test coverage_check.status == :PASS
    @test coverage_check.details["reference_limited"] == 1
    missing_coverage = [A1H.A1CoverageCoordinate("missing", aq(1, 10), aq(1, 2),
                                                ["node"], :absent)]
    @test A1H.nb4_coverage(missing_coverage; expected_distinct=1).status == :FAIL

    node_coordinates = [(alpha=alpha, spin=spin) for alpha in A1H.A1_NODE_ALPHAS
                        for spin in A1H.A1_SPINS]
    nodes = [A1S3.TensorNode("node-$index", coordinate.alpha, coordinate.spin)
             for (index, coordinate) in enumerate(node_coordinates)]
    heldout_coordinates = [(alpha=alpha, spin=spin) for alpha in A1H.A1_HELDOUT_ALPHAS
                           for spin in A1H.A1_MIDPOINT_SPINS]
    heldouts = [(id="heldout-$index", alpha=coordinate.alpha, spin=coordinate.spin)
                for (index, coordinate) in enumerate(heldout_coordinates)]
    all_coordinates = Set((coordinate.alpha, coordinate.spin) for coordinate in node_coordinates)
    union!(all_coordinates, ((alpha, spin) for alpha in A1H.A1_SEAM_ALPHAS
                              for spin in A1H.A1_MIDPOINT_SPINS))
    union!(all_coordinates, ((alpha, spin) for alpha in A1H.A1_GRID_ALPHAS
                              for spin in A1H.A1_SPINS))
    push!(all_coordinates, A1H.A1_BLIND_COORDINATE)
    union!(all_coordinates, ((coordinate.alpha, coordinate.spin)
                              for coordinate in heldout_coordinates))
    presence = Dict(coordinate => :present for coordinate in all_coordinates)
    frozen = A1H.frozen_a1_memberships(nodes, heldouts;
                                       presence_by_coordinate=presence)
    @test length(frozen.a1_3_seams) == 21
    @test length(frozen.pr1_seams) == 18
    @test length(frozen.a1_4_grid) == 43
    @test length(frozen.higher_alpha_grid) == 21
    expected_membership_counts = Dict("node" => 77, "A1-3-seam" => 21,
        "PR-1-seam" => 18, "A1-4-grid" => 43,
        "A1-4-higher-alpha" => 21, "blind" => 1, "A1-8-heldout" => 60)
    frozen_coverage = A1H.nb4_coverage(frozen.coverage;
        expected_membership_counts)
    @test frozen_coverage.status == :PASS
    @test frozen_coverage.details["distinct"] == 177
    integrated_coverage = synthetic_a1_coverage()
    @test integrated_coverage.check.status == :PASS
    @test integrated_coverage.check.details["distinct"] == 177
    limited_presence = copy(presence)
    limited = first(heldout_coordinates)
    limited_presence[(limited.alpha, limited.spin)] = :reference_limited
    limited_frozen = A1H.frozen_a1_memberships(nodes, heldouts;
        presence_by_coordinate=limited_presence)
    @test A1H.nb4_coverage(limited_frozen.coverage;
        expected_membership_counts).status == :PASS
    missing_presence = copy(presence)
    missing = last(heldout_coordinates)
    delete!(missing_presence, (missing.alpha, missing.spin))
    missing_frozen = A1H.frozen_a1_memberships(nodes, heldouts;
        presence_by_coordinate=missing_presence)
    @test A1H.nb4_coverage(missing_frozen.coverage;
        expected_membership_counts).status == :FAIL

    tally = A1S3.tally_rows([evidence(true)]; multiplicities=[1838])
    all_checks = [check1, check2, check3,
        A1H.a1_check_4(grid_checks; expected_count=1), check5, check6,
        replay, held_check]
    verdict = A1H.joint_verdict(all_checks, coverage_check, [tally]; expected_mu_count=1)
    @test verdict.status == :PASS
    @test verdict.details["owner_disposition"] == "PENDING"
end

@testset "CYAX-0252 Grant 2 verifies the Grant 1 build record" begin
    table = synthetic_full_a1_table()
    recipe = A1H._r_table_recipe()
    identities = Dict{String,String}(key => sha_token('a')
        for key in A1H.A1_IDENTITY_FIELDS)
    identities["recipe"] = bytes2hex(SHA.sha256(A1S3._canonical_json_bytes(recipe)))
    build_record = Dict{String,Any}(
        "table_canonical_sha256" => table.sha256,
        "identities" => identities, "recipe" => recipe,
        "node_list_content_sha256" => table.node_list.content_sha256,
        "node_list_compressed_sha256" => table.node_list.compressed_sha256,
        "node_list_canonical_sha256" => table.node_list.canonical_sha256)
    custody = Dict{String,Any}("identity_sha256s" => identities)
    options = Dict{String,String}("--table-canonical-sha256" => table.sha256)
    @test A1H._verify_grant1_build_record(build_record, custody, options, table)
    changed_build = copy(build_record)
    changed_build["node_list_content_sha256"] = sha_token('f')
    @test_throws A1H.A1Error A1H._verify_grant1_build_record(
        changed_build, custody, options, table)

    runtime_nodes = A1S3.synthetic_node_list(
        [A1S3.TensorNode("runtime-node", aq(1, 3), aq(3, 5))])
    runtime_inputs = (node_list=runtime_nodes,
        fit_identity=(source_sha256=sha_token('b'),),
        grid_identity=(source_sha256=sha_token('c'),),
        geometry=Dict("wr" => Dict("plain_sha256" => sha_token('d')),
                      "wi" => Dict("plain_sha256" => sha_token('e'))))
    source_identity = (file_sha256s=Dict(path => sha_token('f')
        for path in A1H.A1_BOUND_FILES),)
    identity_values = A1H._a1_identity_values(
        (node_list=(content_sha256=sha_token('0'),),), runtime_inputs, source_identity)
    @test identity_values["node_list"] == runtime_nodes.content_sha256
    @test identity_values["node_list"] != table.node_list.content_sha256
end

@testset "CYAX-0252 A1 ordered first-failure closure" begin
    mktempdir(CYAX252_A1_TMPDIR) do root
        recorder = A1H.begin_phase_log(joinpath(root, "grant2"), "grant2",
                                       "synthetic-closure")
        for phase in ("launcher_start", "runtime_load", "pre_entry_checks",
                      "input_and_geometry_verification",
                      "frozen_table_digest_verification")
            A1H.with_phase!(() -> nothing, recorder, phase)
        end
        checks = A1H.A1CheckResult[]
        closed = Ref{Union{Nothing,String}}(nothing)
        calls = Ref(0)
        first = A1H._evaluate_ordered_check!(checks, recorder, root, "A1-1", closed,
            () -> A1H._check_result("A1-1", :PASS))
        failing = A1H._evaluate_ordered_check!(checks, recorder, root, "A1-3", closed,
            () -> A1H._check_result("A1-3", :FAIL; diagnosis="synthetic failure"))
        later_ids = ("A1-2", "A1-4", "A1-5", "A1-6", "A1-7", "A1-8")
        later = [A1H._evaluate_ordered_check!(checks, recorder, root, id, closed,
            () -> (calls[] += 1; A1H._check_result(id, :PASS))) for id in later_ids]
        @test first.status == :PASS
        @test failing.status == :FAIL
        @test getfield.(later, :status) == fill(:NOT_RUN, length(later_ids))
        @test calls[] == 0
        @test all(check.details["reason"] == closed[] for check in later)
        coverage = A1H._not_run_check("NB-4"; reason=closed[])
        @test A1H.joint_verdict(checks, coverage, Any[]).status == :FAIL
    end
end

@testset "CYAX-0252 A1 synthetic fixture qualification and projection" begin
    table = synthetic_full_a1_table()
    heldouts = [(id="heldout-$index", alpha=alpha, spin=spin)
        for (index, (alpha, spin)) in enumerate(
            [(alpha, spin) for alpha in A1H.A1_HELDOUT_ALPHAS
                            for spin in A1H.A1_MIDPOINT_SPINS])]
    runtime_inputs = (heldouts=heldouts,)
    membership = A1H.frozen_a1_memberships(table.node_list.nodes, heldouts;
        presence_by_coordinate=Dict((node.alpha, node.spin) => :present
            for node in table.node_list.nodes))
    node_keys = Set((node.alpha, node.spin) for node in table.node_list.nodes)
    @test count(point -> (point.alpha, point.spin) ∉ node_keys, membership.pr1_seams) == 18
    @test count(point -> (point.alpha, point.spin) ∉ node_keys, membership.a1_4_grid) == 22
    @test length(membership.heldouts) == 60

    calls = Ref(0)
    runner = (input, job) -> (calls[] += 1; synthetic_fixture_runner(input, job))
    fixtures = A1H._qualify_fixtures(table, runtime_inputs; job_runner=runner, mass=aq(1))
    @test length(fixtures) == 100
    @test calls[] == 400
    @test all(result.status == :QUALIFIED && length(result.jobs) == 4 &&
              length(result.pairs) == 4 for result in values(fixtures))
    @test A1H._verify_fixture_coverage(table, runtime_inputs, fixtures)
    mismatched_fixtures = copy(fixtures)
    fixture_key = first(keys(mismatched_fixtures))
    fixture = mismatched_fixtures[fixture_key]
    mismatched_fixtures[fixture_key] = A1S3.NodeBuildResult(
        A1S3.TensorNode("wrong-fixture-id", fixture.node.alpha, fixture.node.spin),
        fixture.mass_msun, fixture.mu_eV, fixture.threshold_eV, fixture.status,
        fixture.jobs, fixture.pairs, fixture.r_value, fixture.margin, fixture.failure)
    @test_throws A1H.A1Error A1H._verify_fixture_coverage(
        table, runtime_inputs, mismatched_fixtures)
    fixture_records = A1H._fixture_qualification_records(fixtures)
    @test length(fixture_records) == 100
    @test all(length(record["jobs"]) == 4 && length(record["pairs"]) == 4 &&
              record["qualified_component"]["bits"] == 402 &&
              record["qualified_component"]["depth"] == 16000
              for record in fixture_records)
    roundtripped_fixture = A1H._fixture_from_record(first(fixture_records))
    @test length(roundtripped_fixture.jobs) == 4
    @test length(roundtripped_fixture.pairs) == 4
    @test A1S3.canonical_scalar(roundtripped_fixture.jobs[4].w_eV) ==
          A1S3.canonical_scalar(
              fixtures[(roundtripped_fixture.node.alpha,
                        roundtripped_fixture.node.spin)].jobs[4].w_eV)

    mktempdir(CYAX252_A1_TMPDIR) do root
        qualification = Dict("schema" => "cyax-0252-a1-grant1-qualification-v2",
            "work_id" => A1H.WORK_ID, "run_id" => "synthetic-grant1",
            "fixtures" => fixture_records)
        qualification_sha = A1H.write_record!(root,
            "records/grant1-qualification.json", qualification)
        custody = Dict{String,Any}("run_id" => "synthetic-grant1",
            "qualification_record_reference" => "records/grant1-qualification.json",
            "qualification_record_sha256" => qualification_sha)
        context = (custody,
            options=Dict("--grant1-custody" => joinpath(root, "records",
                                                         "grant1-custody.json")))
        verified = A1H._load_grant1_qualification(context)
        @test length(verified.fixtures) == 100
        @test all(length(row.jobs) == 4 && length(row.pairs) == 4
                  for row in values(verified.fixtures))
        @test Set(keys(verified.record)) == Set(("schema", "work_id", "run_id", "fixtures"))
    end

    cache = Dict{Tuple{Int,Int},A1S3.RTable}()
    projection = A1H._interpolation_projection(table, aq(55, 1000), aq(62, 100), cache)
    @test length(projection.rows) == 4
    @test length(table.rows) == 77
end

@testset "CYAX-0252 A1 synthetic grant-2 paths and population" begin
    table = synthetic_full_a1_table(matching_synthetic_r=true)
    grid, triangulations, fits = synthetic_a1_superrad()
    comparison_field = Nemo.ArbField(402)
    seam_discrepancy = comparison_field(Nemo.QQ(aq(1, 100)))
    empty_w_index = A1S3.FrozenWBindingIndex(
        Dict{Tuple{A1BR,Int},A1S3.WBinding}(),
        A1S3.FROZEN_W_IDENTITIES.run_record_content_sha256,
        A1S3.FROZEN_W_IDENTITIES.results_content_sha256,
        A1S3.FROZEN_W_IDENTITIES.run_record_compressed_sha256,
        A1S3.FROZEN_W_IDENTITIES.results_compressed_sha256, 0)
    runtime = (grid=grid, triangulations=triangulations, fits=fits,
               w_index=empty_w_index)
    w_lookup = A1S3.production_w_lookup(empty_w_index)
    grid_input = A1H._point_rate_input(aq(1, 10), aq(4, 5),
                                       A1S3.PREREGISTERED_NODE_MASS_MSUN)
    dispatched = @which A1S3.production_rate(grid_input, table, grid,
        triangulations, fits; w_lookup, seam_discrepancy)
    @test dispatched.module == A1S3
    @test dispatched.sig.parameters[end - 2] == typeof(grid)
    @test dispatched.sig.parameters[end - 1] == typeof(triangulations)
    @test dispatched.sig.parameters[end] == typeof(fits)
    grid_rate = A1H._production_result(grid_input, table, runtime,
        seam_discrepancy, w_lookup)
    @test grid_rate.status == :finite
    @test grid_rate.source == :superrad_grid

    low_input = A1H._point_rate_input(aq(1, 100), aq(4, 5),
                                      A1S3.PREREGISTERED_NODE_MASS_MSUN)
    identities = A1S3.FROZEN_W_IDENTITIES
    low_w_lookup = (key, row_id) -> A1S3.WBinding(:COMPLETE, key, row_id,
        low_input.mu_origins, comparison_field(0), 402,
        identities.run_record_content_sha256, identities.run_record_compressed_sha256,
        identities.results_content_sha256, identities.results_compressed_sha256)
    low_rate = A1H._production_result(low_input, table, runtime,
        seam_discrepancy, low_w_lookup)
    expected_real = comparison_field(A1S3.fit_real(Float64(low_input.alpha),
        Float64(low_input.spin), fits.fits)) * low_input.mu_eV /
        comparison_field(Nemo.QQ(low_input.alpha))
    @test low_rate.status == :finite
    @test low_rate.source == :low_table
    @test Nemo.contains_zero(low_rate.omega_r_eV - expected_real)

    heldouts = [(id="dispatch-heldout-$index", alpha=alpha, spin=spin)
        for (index, (alpha, spin)) in enumerate(
            [(alpha, spin) for alpha in A1H.A1_HELDOUT_ALPHAS
                            for spin in A1H.A1_MIDPOINT_SPINS])]
    fixture_calls = Ref(0)
    fixture_runner = (input, job) -> begin
        fixture_calls[] += 1
        synthetic_fixture_runner(input, job)
    end
    fixtures = A1H._qualify_fixtures(table, (heldouts=heldouts,);
        job_runner=fixture_runner, mass=A1S3.PREREGISTERED_NODE_MASS_MSUN)
    @test fixture_calls[] == 400
    comparison_runtime = merge(runtime, (heldouts=heldouts,))

    seam_reference_calls = Ref(0)
    synthetic_grid_reference = (alpha, spin, r_g, inputs) -> begin
        seam_reference_calls[] += 1
        low_rate = A1H._table_low_rate(table, alpha, spin,
            A1S3.PREREGISTERED_NODE_MASS_MSUN)
        (; status=:FINITE, w_eV=low_rate, detail=:synthetic_reference)
    end
    seam_cache = Dict{Tuple{Int,Int},A1S3.RTable}()
    seam_rows = A1H._seam_comparisons(table, comparison_runtime, fixtures;
        projection_cache=seam_cache, grid_reference=synthetic_grid_reference)
    seam_check = A1H.a1_check_3(seam_rows)
    @test length(seam_rows) == 39
    @test seam_reference_calls[] == length(seam_rows)
    @test seam_check.status == :PASS
    @test seam_check.details["discrepancy_eligible"]
    @test !isnothing(A1H._seam_discrepancy(seam_rows))

    unavailable_grid_reference = (alpha, spin, r_g, inputs) -> nothing
    unavailable_seams = A1H._seam_comparisons(table, comparison_runtime, fixtures;
        grid_reference=unavailable_grid_reference)
    unavailable_seam_check = A1H.a1_check_3(unavailable_seams)
    @test unavailable_seam_check.status == :FAIL
    @test !unavailable_seam_check.details["discrepancy_eligible"]
    @test isnothing(unavailable_seam_check.details["D"])
    @test isnothing(A1H._seam_discrepancy(unavailable_seams))

    frozen_replay_mu = aq(27, 10^14)
    fit_replay_point = A1S3.WP.MuPoint(frozen_replay_mu^25,
        frozen_replay_mu, ["synthetic-frozen-replay"])
    fit_replay_keys = A1S3.MuKey[A1S3.MuKey(frozen_replay_mu^25,
        ["synthetic-frozen-replay"], 1)]
    fit_mu_keys = A1S3.FrozenMuKeyList(fit_replay_keys, sha_token('d'),
        "synthetic://a1-fit-replay-keys")
    fit_runtime = merge(comparison_runtime, (mu_points=[fit_replay_point],
        mu_keys=fit_mu_keys,
        replay_key=A1S3.mu_key_for(fit_mu_keys, frozen_replay_mu^25)))
    synthetic_census_rows = [(row_id=index,
        mass_msun=A1S3.PREREGISTERED_NODE_MASS_MSUN, spin=aq(4, 5))
        for index in 1:1822]
    fit_evaluator_calls = Ref(0)
    rate_evaluator_calls = Ref(0)
    node_rate_calls = Ref(0)
    census_rate_calls = Ref(0)
    nlo_evaluator_calls = Ref(0)
    synthetic_fit_evaluator = (alpha, spin, r_g, fits) -> begin
        fit_evaluator_calls[] += 1
        1.0
    end
    synthetic_nlo_evaluator = (node, mass) -> begin
        nlo_evaluator_calls[] += 1
        1.0
    end
    synthetic_node_rate = (input, local_table, local_runtime, discrepancy,
                           lookup; projection_cache) -> begin
        rate_evaluator_calls[] += 1
        if isempty(input.mu_origins)
            node_rate_calls[] += 1
        else
            census_rate_calls[] += 1
        end
        A1S3.RateResult(:finite, :synthetic, 1.0, 1.0, 1.0, 1.0,
            0.0, nothing, false, :synthetic_rate)
    end
    fit_and_nodes = A1H._a1_fit_and_nodes(
        (table=table, options=Dict{String,String}()), fit_runtime,
        A1H._seam_discrepancy(seam_rows);
        census_rows=synthetic_census_rows,
        projection_cache=Dict{Tuple{Int,Int},A1S3.RTable}(),
        fit_evaluator=synthetic_fit_evaluator,
        nlo_evaluator=synthetic_nlo_evaluator,
        rate_evaluator=synthetic_node_rate)
    node_check = A1H.a1_check_6(fit_and_nodes.residuals)
    @test fit_and_nodes.check.status == :PASS
    @test fit_and_nodes.check.details["superrad_fit"]["count"] == 1899
    @test fit_and_nodes.check.details["nlo"]["count"] == 77
    @test fit_and_nodes.check.details["census_root_supplementary_comparison"] == "NONE_BOUND"
    @test node_check.status == :PASS
    @test length(fit_and_nodes.residuals) == 77
    @test fit_evaluator_calls[] == 1899
    @test rate_evaluator_calls[] == 1899
    @test node_rate_calls[] == 77
    @test census_rate_calls[] == 1822
    @test nlo_evaluator_calls[] == 77

    heldout_rows = A1H._heldout_comparisons(table, comparison_runtime, fixtures;
        projection_cache=Dict{Tuple{Int,Int},A1S3.RTable}())
    heldout_check = A1H.a1_check_8(heldout_rows;
        node_coordinates=Set((node.alpha, node.spin) for node in table.node_list.nodes))
    @test length(heldout_rows) == 60
    @test all(row -> row.status == :present, heldout_rows)
    @test heldout_check.status == :PASS
    @test heldout_check.details["failed"] == 0
    @test heldout_check.details["unavailable"] == 0

    comparison_cache = Dict{Tuple{Int,Int},A1S3.RTable}()
    seams = A1H.A1SeamComparison[]
    grid_stub_calls = Ref(0)
    grid_rate_stub = (input, local_table, local_runtime, discrepancy, lookup;
                      projection_cache) -> begin
        grid_stub_calls[] += 1
        A1S3.RateResult(:finite, :superrad_grid, comparison_field(1),
            comparison_field(1), comparison_field(1), comparison_field(1),
            comparison_field(0), nothing, false, :synthetic_grid)
    end
    grid_rows, _ = A1H._grid_comparisons(table, comparison_runtime,
        seams, fixtures; seam_discrepancy, w_lookup, projection_cache=comparison_cache,
        rate_evaluator=grid_rate_stub)
    @test length(grid_rows) == 43
    @test grid_stub_calls[] == length(grid_rows)
    @test any(row -> row.status == :present, grid_rows)

    sample_rows = A1S3.WP.SampleRow[A1S3.WP.SampleRow(1, aq(1), aq(4, 5))]
    replay_mu = aq(31, 10^14)
    target_alpha = aq(1, 10)
    target_mu = target_alpha / (A1S3.WP.c13_g_ev_inverse_per_msun() * aq(1))
    mu_points = A1S3.WP.MuPoint[
        A1S3.WP.MuPoint(replay_mu^25, replay_mu, ["synthetic-nonfrozen-replay"]),
        A1S3.WP.MuPoint(target_mu^25, target_mu, ["synthetic-grid-branch"])]
    population_keys = A1S3.MuKey[A1S3.MuKey(point.mu25_ev25, point.origins, ordinal)
        for (ordinal, point) in enumerate(mu_points)]
    population_mu_keys = A1S3.FrozenMuKeyList(population_keys, sha_token('d'), "synthetic")
    population_runtime = merge(runtime, (rows=sample_rows, mu_points=mu_points,
        mu_keys=population_mu_keys, replay_mu,
        replay_key=A1S3.mu_key_for(population_mu_keys, replay_mu^25),
        w_index=empty_w_index))
    @test replay_mu != aq(27, 10^14)
    @test all(point -> point.mu_ev != aq(27, 10^14), population_runtime.mu_points)
    frozen_heldouts = [(id="frozen-heldout-$index", alpha=alpha, spin=spin)
        for (index, (alpha, spin)) in enumerate(
            [(alpha, spin) for alpha in A1H.A1_HELDOUT_ALPHAS
                            for spin in A1H.A1_MIDPOINT_SPINS])]
    frozen_membership = A1H.frozen_a1_memberships(table.node_list.nodes,
        frozen_heldouts;
        presence_by_coordinate=Dict((node.alpha, node.spin) => :present
            for node in table.node_list.nodes))
    frozen_coordinates = Set((node.alpha, node.spin) for node in table.node_list.nodes)
    union!(frozen_coordinates, ((point.alpha, point.spin) for point in
        (frozen_membership.a1_3_seams..., frozen_membership.pr1_seams...,
         frozen_membership.a1_4_grid..., frozen_membership.heldouts...)))
    push!(frozen_coordinates, A1H.A1_BLIND_COORDINATE)
    population_coordinates = [(point.mu_ev * A1S3.WP.c13_g_ev_inverse_per_msun() *
                               row.mass_msun, row.spin)
        for point in mu_points for row in sample_rows]
    @test all(coordinate -> coordinate ∉ frozen_coordinates, population_coordinates)
    population_grid_branch_hits = Ref(0)
    population_evaluated_mu25 = A1BR[]
    population_evaluated_nodes = Tuple{A1BR,A1BR}[]
    population_rate_evaluator = (input, local_table, local_runtime,
        discrepancy, lookup; projection_cache) -> begin
            push!(population_evaluated_mu25, input.mu25_eV25)
            push!(population_evaluated_nodes, (input.alpha25, input.spin))
            result = A1H._production_result(input, local_table, local_runtime,
                discrepancy, lookup; projection_cache)
            result.source == :superrad_grid && (population_grid_branch_hits[] += 1)
            result
        end
    population_cache = Dict{Tuple{Int,Int},A1S3.RTable}()
    population = A1H._population_evidence(population_runtime, table,
        seam_discrepancy; projection_cache=population_cache,
        rate_evaluator=population_rate_evaluator)
    @test length(population.tallies) == length(population_runtime.mu_points)
    @test !isempty(population_cache)
    @test population.projection_cache_entries == length(population_cache)
    @test population_grid_branch_hits[] > 0
    @test all(mu25 -> mu25 != aq(27, 10^14)^25, population_evaluated_mu25)
    frozen_alpha25_coordinates = Set((alpha^25, spin) for (alpha, spin) in frozen_coordinates)
    @test all(coordinate -> coordinate ∉ frozen_alpha25_coordinates,
              population_evaluated_nodes)
end

@testset "CYAX-0252 A1 archive, phase and table custody helpers" begin
    mktempdir(CYAX252_A1_TMPDIR) do root
        runtime_identity = A1H._runtime_identity(normpath(joinpath(@__DIR__, "..")))
        @test runtime_identity["schema"] == "cyax-0252-a1-runtime-identity-v1"
        @test !isempty(runtime_identity["os_build"])
        @test !isempty(runtime_identity["architecture"])
        @test A1H._valid_sha(runtime_identity["julia_binary_sha256"])
        @test !occursin(Base.Filesystem.path_separator,
                        runtime_identity["libm"]["library"])

        compressed = UInt8[0x01, 0x02, 0x03]
        plain = UInt8[0x10, 0x20, 0x30]
        compressed_sha = bytes2hex(SHA.sha256(compressed))
        plain_sha = bytes2hex(SHA.sha256(plain))
        calls = Ref(0)
        decompressor = bytes -> (calls[] += 1; copy(plain))

        @test_throws A1H.A1Error A1H.verify_asset_bytes("synthetic", compressed,
            sha_token('0'), plain_sha, decompressor)
        @test calls[] == 0
        @test_throws A1H.A1Error A1H.verify_asset_bytes("synthetic", compressed,
            compressed_sha, sha_token('1'), decompressor)
        @test calls[] == 1
        destination = joinpath(root, "geometry", "synthetic.cyaxt")
        verified = A1H.verify_asset_bytes("synthetic", compressed, compressed_sha,
            plain_sha, decompressor; destination)
        @test verified.plain_sha256 == plain_sha
        @test verified.bytes == plain
        @test_throws A1H.A1Error A1H.relative_reference(root, joinpath(dirname(root), "escape"))

        clock = Ref(0)
        now = () -> begin
            clock[] += 1
            string("2026-12-02T00:00:", lpad(string(clock[]), 2, '0'), "Z")
        end
        recorder = A1H.begin_phase_log(joinpath(root, "run"), "grant1", "synthetic-run"; now)
        A1H.with_phase!(() -> :synthetic_success, recorder, "launcher_start")
        A1H.with_phase!(() -> :synthetic_success, recorder, "runtime_load")
        A1H.with_phase!(() -> :synthetic_success, recorder, "pre_entry_checks")
        A1H.with_phase!(() -> :synthetic_success, recorder, "exit"; exit_status=0)
        events = recorder.events
        @test length(events) == 8
        @test [entry["outcome"] for entry in events] ==
              ["STARTED", "COMPLETE", "STARTED", "COMPLETE",
               "STARTED", "COMPLETE", "STARTED", "COMPLETE"]
        @test issorted([entry["sequence"] for entry in events])
        @test all(occursin("Z", entry["timestamp_utc"]) for entry in events)

        refused_recorder = A1H.begin_phase_log(joinpath(root, "refused-run"),
            "grant1", "synthetic-refused"; now)
        A1H.with_phase!(() -> nothing, refused_recorder, "launcher_start")
        A1H.with_phase!(() -> nothing, refused_recorder, "runtime_load")
        ledger_root = joinpath(root, "ledger")
        scratch_root = joinpath(root, "scratch")
        mkpath(ledger_root)
        mkpath(scratch_root)
        dummy_input = joinpath(ledger_root, "synthetic-input.json")
        write(dummy_input, "synthetic input bytes")
        dummy_sha = bytes2hex(SHA.sha256(read(dummy_input)))
        entrypoint_file = normpath(joinpath(@__DIR__, "cyax252_a1_harness.jl"))
        refused_args = [
            "--work-id", A1H.WORK_ID,
            "--run-id", "synthetic-refused",
            "--grant-record", dummy_input, "--grant-sha256", dummy_sha,
            "--candidate-file", dummy_input, "--candidate-sha256", dummy_sha,
            "--review-record", dummy_input, "--review-sha256", dummy_sha,
            "--input-manifest", dummy_input, "--input-manifest-sha256", dummy_sha,
            "--ledger-root", ledger_root,
            "--scratch-root", scratch_root,
            "--output-dir", joinpath(root, "refused-run"),
            "--harness-sha256", sha_token('0'),
            "--entrypoint-sha256", A1H._sha256_file(entrypoint_file)]
        refusal_status = redirect_stderr(devnull) do
            A1H.grant1_main(refused_args; entrypoint_file,
                            recorder=refused_recorder)
        end
        @test refusal_status == 2
        refusal_events = refused_recorder.events
        @test only(filter(event -> event["phase"] == "pre_entry_checks" &&
            event["outcome"] == "REFUSED", refusal_events))["outcome"] == "REFUSED"
        refusal_root = dirname(dirname(refused_recorder.event_path))
        refusal_exit = A1S3.parse_step3_json(read(
            joinpath(refusal_root, "records", "grant1-exit.json")))
        @test refusal_exit["exit_status"] == 2
        refusal_record = A1S3.parse_step3_json(read(
            joinpath(refusal_root, "records", "pre-entry-refusal.json")))
        @test refusal_record["reason"] == "CODE_IDENTITY_MISMATCH"
        refusal_claim_path = joinpath(ledger_root, "team-evidence", "step3", "a1",
            "attempts", string(A1H.WORK_ID, "-grant-1-synthetic-refused.json"))
        @test !ispath(refusal_claim_path)

        table = synthetic_a1_table()
        canonical_sha = A1S3.verify_table(table)
        serialized = A1H.table_object_bytes(table)
        object_sha = bytes2hex(SHA.sha256(serialized))
        loaded = A1H.load_verified_table(serialized, object_sha, canonical_sha)
        @test loaded.sha256 == canonical_sha
        @test_throws A1H.A1Error A1H.load_verified_table(serialized,
            sha_token('f'), canonical_sha)

        table_path = joinpath(root, "synthetic-r-table.c2")
        write(table_path, serialized)
        child_script = joinpath(root, "read-c2-in-fresh-process.jl")
        repo_root = normpath(joinpath(@__DIR__, ".."))
        write(child_script, """
            ENV["CYAX252_STEP3_TMPDIR"] = ARGS[1]
            include(joinpath(ARGS[2], "scripts", "cyax252_step3", "a1_harness.jl"))
            loaded = Cyax252A1Harness.load_verified_table(read(ARGS[3]), ARGS[4], ARGS[4])
            println(loaded.sha256)
            """)
        child_output = read(`$(Base.julia_cmd()) --startup-file=no --project=$repo_root --compiled-modules=strict $child_script $root $repo_root $table_path $object_sha`, String)
        @test strip(child_output) == canonical_sha

        for (grant, launcher) in (("grant1", "a1_build_qualify.jl"),
                                  ("grant2", "a1_run_checks.jl"))
            output_root = joinpath(root, string("launcher-", grant))
            ledger_for_launcher = joinpath(root, string("launcher-ledger-", grant))
            mkpath(ledger_for_launcher)
            launcher_path = joinpath(repo_root, "scripts", "cyax252_step3", launcher)
            command = addenv(`$(Base.julia_cmd()) --startup-file=no --project=$repo_root --compiled-modules=strict $launcher_path --run-id synthetic-launcher --output-dir $output_root --ledger-root $ledger_for_launcher --invalid value`,
                             "CYAX252_STEP3_TMPDIR" => root)
            process = run(pipeline(ignorestatus(command), stdout=devnull, stderr=devnull))
            @test process.exitcode == 2
            event_path = joinpath(output_root, "events", string(grant, ".jsonl"))
            event_rows = [A1S3.parse_step3_json(Vector{UInt8}(codeunits(line)))
                          for line in split(read(event_path, String), '\n'; keepempty=false)]
            @test length(event_rows) == 8
            @test [event["phase"] for event in event_rows] ==
                ["launcher_start", "launcher_start", "runtime_load", "runtime_load",
                 "pre_entry_checks", "pre_entry_checks", "exit", "exit"]
            @test [event["outcome"] for event in event_rows] ==
                ["STARTED", "COMPLETE", "STARTED", "COMPLETE",
                 "STARTED", "REFUSED", "STARTED", "COMPLETE"]
            exit_record = A1S3.parse_step3_json(read(joinpath(output_root,
                "records", string(grant, "-exit.json"))))
            @test exit_record["exit_status"] == process.exitcode
        end

        record = Dict("schema" => "synthetic", "relative_reference" => "records/result.json")
        digest = A1H.write_record!(root, "record.json", record)
        expected_record_bytes = vcat(A1S3._canonical_json_bytes(record), UInt8('\n'))
        @test bytes2hex(SHA.sha256(expected_record_bytes)) == digest
        @test_throws A1H.A1Error A1H.write_record!(root, "private.json",
            Dict("path" => joinpath(root, "secret")))

        ledger_root = joinpath(root, "ledger")
        mkpath(joinpath(ledger_root, "owner"))
        owner_bytes = Vector{UInt8}(codeunits("synthetic owner decision"))
        owner_path = joinpath(ledger_root, "owner", "synthetic-owner-decision.json")
        write(owner_path, owner_bytes)
        common = Dict{String,Any}(
            "schema" => A1H.GRANT_RECORD_SCHEMA,
            "work_id" => A1H.WORK_ID,
            "grant" => 1,
            "run_id" => "synthetic-grant-run",
            "scope" => A1H.GRANT1_SCOPE,
            "attempt_limit" => 1,
            "expires_utc" => "2026-12-03T00:00:00Z",
            "commit" => repeat("a", 40),
            "tree" => repeat("b", 40),
            "file_sha256s" => Dict(path => sha_token('c') for path in A1H.A1_BOUND_FILES),
            "owner_record" => Dict("locator" => "owner/synthetic-owner-decision.json",
                                   "sha256" => bytes2hex(SHA.sha256(owner_bytes))),
            "candidate_sha256" => sha_token('d'),
            "review_sha256" => sha_token('e'),
            "input_manifest_sha256" => sha_token('f'))
        options = Dict{String,String}(
            "--work-id" => A1H.WORK_ID,
            "--run-id" => "synthetic-grant-run",
            "--grant-sha256" => sha_token('a'),
            "--candidate-sha256" => common["candidate_sha256"],
            "--review-sha256" => common["review_sha256"],
            "--input-manifest-sha256" => common["input_manifest_sha256"])
        grant_bytes = A1S3._canonical_json_bytes(common)
        grant = A1H._validate_grant_record(grant_bytes, options, :grant1, ledger_root;
            now=() -> DateTime(2026, 12, 2))
        @test_throws A1H.A1Error A1H._validate_grant_record(grant_bytes,
            options, :grant1, ledger_root; now=() -> DateTime(2026, 12, 4))
        @test grant["grant"] == 1
        @test grant["file_sha256s"][first(A1H.A1_BOUND_FILES)] == sha_token('c')
        claim_context = (; ledger_root, grant, options)
        claimed_context = A1H._claim_attempt!(claim_context, :grant1)
        @test claimed_context.attempt_claim.relative_path ==
              string("team-evidence/step3/a1/attempts/", A1H.WORK_ID,
                     "-grant-1-synthetic-grant-run.json")
        @test_throws A1H.A1Error A1H._claim_attempt!(claim_context, :grant1)

        preentry_ledger = joinpath(root, "preentry-ledger")
        preentry_scratch = joinpath(root, "preentry-scratch")
        geometry_archive = UInt8[0x01, 0x02, 0x03]
        geometry_plain = UInt8[0x10, 0x20, 0x30]
        geometry_sha = bytes2hex(SHA.sha256(geometry_archive))
        geometry_dir = joinpath(preentry_ledger, "geometry")
        mkpath(geometry_dir)
        mkpath(preentry_scratch)
        write(joinpath(geometry_dir, "synthetic.zst"), geometry_archive)
        geometry_asset = (relative_path="geometry/synthetic.zst",
            compressed_sha256=geometry_sha, plain_sha256=sha_token('1'))
        preentry_context = (; ledger_root=preentry_ledger, grant, options)
        claim_path = joinpath(preentry_ledger, "team-evidence", "step3", "a1",
            "attempts", string(A1H.WORK_ID, "-grant-1-synthetic-grant-run.json"))
        claim_calls = Ref(0)
        @test_throws A1H.A1Error A1H._verify_before_claim(
            () -> A1H._verify_geometry_asset(:wr, preentry_ledger,
                preentry_scratch, geometry_asset;
                decompress=bytes -> (bytes == geometry_archive ? geometry_plain : UInt8[])),
            verified -> (claim_calls[] += 1; A1H._claim_attempt!(preentry_context, :grant1)))
        @test claim_calls[] == 0
        @test !ispath(claim_path)

        grant2_record = copy(common)
        grant2_record["grant"] = 2
        grant2_record["scope"] = A1H.GRANT2_SCOPE
        grant2_record["grant1_table_object_sha256"] = sha_token('3')
        grant2_record["grant1_table_canonical_sha256"] = sha_token('4')
        grant2_record["grant1_build_record_sha256"] = sha_token('5')
        grant2_record["grant1_custody_sha256"] = sha_token('6')
        options2 = copy(options)
        options2["--table-object-sha256"] = grant2_record["grant1_table_object_sha256"]
        options2["--table-canonical-sha256"] = grant2_record["grant1_table_canonical_sha256"]
        options2["--build-record-sha256"] = grant2_record["grant1_build_record_sha256"]
        options2["--grant1-custody-sha256"] = grant2_record["grant1_custody_sha256"]
        validated_grant2 = A1H._validate_grant_record(
            A1S3._canonical_json_bytes(grant2_record), options2, :grant2, ledger_root;
            now=() -> DateTime(2026, 12, 2))
        @test validated_grant2["grant"] == 2
        extra_field = copy(common)
        extra_field["unbound"] = true
        @test_throws A1H.A1Error A1H._validate_grant_record(
            A1S3._canonical_json_bytes(extra_field), options, :grant1, ledger_root)
    end
end
