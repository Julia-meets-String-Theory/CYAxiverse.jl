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
const A1_TEST_ROOT_VALUE_SENTINEL = "CENSUS_ROOT_VALUE_SENTINEL"
aq(n::Integer, d::Integer=1) = BigInt(n)//BigInt(d)
# Coordinator direction #2083: keep the 2 MiB/call regression alarm. The fix
# measured 1.46 MiB/call, down from about 94 MB/call; gc_live_bytes is an alarm
# only, not an RSS or acceptance measurement.
const A1_TEST_SERIALIZATION_LIVE_GROWTH_LIMIT = 2 * 1024^2
const A1_TEST_FROZEN_SEAM_ALPHAS = A1BR[aq(1, 20), aq(3, 50), aq(7, 100)]
const A1_TEST_FROZEN_PUBLIC_MASSES = A1BR[
    aq(1095393879, 10^8), aq(1566121950, 10^8), aq(2120064482, 10^8)]
const A1_TEST_NEVER_REACHED = (args...; kwargs...) ->
    error("synthetic test reached a production Grant 2 evaluator")
const A1_TEST_RSS_GUARD_BYTES = 4 * 1024^3
const A1_TEST_ENFORCE_RSS_GUARD =
    get(ENV, "CYAX252_A1_ENFORCE_RSS_GUARD", "0") == "1"
const A1_TEST_METRICS_FILE = get(ENV, "CYAX252_A1_METRICS_FILE", "")
sha_token(char::Char) = repeat(string(char), 64)

function a1_test_old_dyadic_text(q::Rational)
    n = BigInt(numerator(q))
    d = BigInt(denominator(q))
    q == 0 && return "0p0"
    exponent = 0
    while d > 1 && iseven(d)
        d ÷= 2
        exponent -= 1
    end
    d == 1 || throw(A1S3.Step3Error(:NON_DYADIC_SERIALIZATION,
                                   "Arb endpoint is not an exact dyadic"))
    while iseven(n)
        n ÷= 2
        exponent += 1
    end
    return string(n, "p", exponent)
end

mutable struct A1TestDyadicRNG
    state::UInt64
end

function a1_test_next_u64!(rng::A1TestDyadicRNG)
    value = rng.state
    value = xor(value, value << 13)
    value = xor(value, value >> 7)
    value = xor(value, value << 17)
    rng.state = value
    return value
end

function a1_test_random_odd_bigint!(rng::A1TestDyadicRNG)
    value = BigInt(0)
    for _ in 1:8
        value = (value << 64) + BigInt(a1_test_next_u64!(rng))
    end
    return value | BigInt(1)
end

function a1_test_dyadic_exponent!(rng::A1TestDyadicRNG, index::Int)
    index == 99_999 && return 10_000
    index == 100_000 && return -10_000
    if index % 1_000 == 0
        return Int(a1_test_next_u64!(rng) % UInt64(20_001)) - 10_000
    end
    return Int(a1_test_next_u64!(rng) % UInt64(65)) - 32
end

function a1_test_discard_canonical_serializations(table, count::Int)
    for _ in 1:count
        A1S3.canonical_table_bytes(table)
    end
    return nothing
end

function a1_test_record_metric!(record::AbstractDict)
    isempty(A1_TEST_METRICS_FILE) && return nothing
    open(A1_TEST_METRICS_FILE, "a") do io
        write(io, A1S3._canonical_json_bytes(record))
        write(io, UInt8('\n'))
    end
    return nothing
end

function a1_test_grant2_evaluator_keywords(; nlo_evaluator::Function=A1_TEST_NEVER_REACHED,
        fit_evaluator::Function=A1_TEST_NEVER_REACHED,
        rate_evaluator::Function=A1_TEST_NEVER_REACHED,
        grid_reference::Function=A1_TEST_NEVER_REACHED,
        seam_discrepancy_evaluator::Function=A1_TEST_NEVER_REACHED,
        ymap_evaluator::Function=A1_TEST_NEVER_REACHED)
    return (; nlo_evaluator, fit_evaluator, rate_evaluator, grid_reference,
            seam_discrepancy_evaluator, ymap_evaluator)
end

function a1_test_with_persistent_tempdir(f::Function, parent::AbstractString)
    return f(mktempdir(parent; cleanup=false))
end

function a1_test_assert_error_category(expected::Symbol, action::Function)
    failure = try
        action()
        nothing
    catch err
        err
    end
    @test failure isa A1H.A1Error
    @test failure isa A1H.A1Error && failure.category == expected
    return failure
end

function a1_test_assert_no_claim(expected_category::Symbol, verify::Function;
                                 prepare::Function=identity)
    claim_calls = Ref(0)
    a1_test_assert_error_category(expected_category, () ->
        A1H._verify_before_claim(verify,
            verified -> (claim_calls[] += 1; :claimed);
            runtime_identity_check=(() -> nothing), prepare=prepare))
    @test claim_calls[] == 0
    return nothing
end

function a1_test_main_args(grant::Symbol, run_id::AbstractString,
                           ledger_root::AbstractString, scratch_root::AbstractString,
                           output_root::AbstractString)
    args = String[
        "--work-id", A1H.WORK_ID,
        "--run-id", String(run_id),
        "--grant-record", joinpath(ledger_root, "grant.json"),
        "--grant-sha256", sha_token('a'),
        "--candidate-file", joinpath(ledger_root, "candidate.json"),
        "--candidate-sha256", sha_token('b'),
        "--review-record", joinpath(ledger_root, "review.json"),
        "--review-sha256", sha_token('c'),
        "--input-manifest", joinpath(ledger_root, "manifest.json"),
        "--input-manifest-sha256", sha_token('d'),
        "--ledger-root", String(ledger_root),
        "--scratch-root", String(scratch_root),
        "--output-dir", String(output_root),
        "--harness-sha256", sha_token('e'),
        "--entrypoint-sha256", sha_token('f')]
    if grant == :grant2
        append!(args, [
            "--table-object", joinpath(ledger_root, "table.c2"),
            "--table-object-sha256", sha_token('1'),
            "--table-canonical-sha256", sha_token('2'),
            "--build-record", joinpath(ledger_root, "build.json"),
            "--build-record-sha256", sha_token('3'),
            "--grant1-custody", joinpath(ledger_root, "custody.json"),
            "--grant1-custody-sha256", sha_token('4')])
    end
    return args
end

function a1_test_main_verified_context(options, grant::Symbol, ledger_root,
                                       scratch_root, output_root)
    grant_record = Dict{String,Any}(
        "run_id" => options["--run-id"],
        "scope" => grant == :grant1 ? A1H.GRANT1_SCOPE : A1H.GRANT2_SCOPE,
        "candidate_sha256" => options["--candidate-sha256"],
        "review_sha256" => options["--review-sha256"])
    source = (commit=repeat("a", 40), tree=repeat("b", 40),
        file_sha256s=Dict(path => sha_token('c') for path in A1H.A1_BOUND_FILES))
    verified_base = (; grant=grant_record, source, options, ledger_root,
        scratch_root, output_root, recorder=nothing)
    preflight = (run_scratch_root=String(scratch_root),)
    return A1H._with_verified_preflight(verified_base, preflight)
end

function a1_test_frozen_coordinates()
    nodes = [A1S3.TensorNode("guard-node-$index", alpha, spin)
        for (index, (alpha, spin)) in enumerate(
            [(alpha, spin) for alpha in A1H.A1_NODE_ALPHAS for spin in A1H.A1_SPINS])]
    heldouts = [(id="guard-heldout-$index", alpha=alpha, spin=spin)
        for (index, (alpha, spin)) in enumerate(
            [(alpha, spin) for alpha in A1H.A1_HELDOUT_ALPHAS
                            for spin in A1H.A1_MIDPOINT_SPINS])]
    memberships = A1H.frozen_a1_memberships(nodes, heldouts;
        presence_by_coordinate=Dict((node.alpha, node.spin) => :present for node in nodes))
    coordinates = Set{Tuple{A1BR,A1BR}}()
    frozen_points = (nodes..., memberships.a1_3_seams..., memberships.pr1_seams...,
        memberships.a1_4_grid..., memberships.higher_alpha_grid...,
        memberships.heldouts...)
    for point in frozen_points
        push!(coordinates, (A1H.exact_rational(point.alpha),
                            A1H.exact_rational(point.spin)))
    end
    push!(coordinates, (A1H.exact_rational(A1H.A1_BLIND_COORDINATE[1]),
                        A1H.exact_rational(A1H.A1_BLIND_COORDINATE[2])))
    return coordinates
end

function a1_test_frozen_mu_guard()
    mu_values = Set(Float64(10.0^(-14 + 4 * index / 100)) for index in 0:100)
    replay_mu = aq(27, 10^14)
    push!(mu_values, Float64(replay_mu))
    gravitational_scale = A1S3.WP.c13_g_ev_inverse_per_msun()
    seam_mu_values = A1BR[seam_alpha / (gravitational_scale * mass)
        for seam_alpha in A1_TEST_FROZEN_SEAM_ALPHAS
        for mass in A1_TEST_FROZEN_PUBLIC_MASSES]
    union!(mu_values, Float64.(seam_mu_values))
    mu25_values = Set{A1BR}(A1S3.WP.power_of_ten(index - 350) for index in 0:100)
    push!(mu25_values, replay_mu^25)
    union!(mu25_values, (mu^25 for mu in seam_mu_values))
    return (; mu_values, mu25_values, seam_mu_values)
end

struct A1TestEvaluatorGuard
    coordinates25::Set{Tuple{A1BR,A1BR}}
    coordinates64::Set{Tuple{Float64,Float64}}
    mu_values::Set{Float64}
    mu25_values::Set{A1BR}
    trips::Base.RefValue{Int}
end

a1_test_evaluator_guard() = begin
    mus = a1_test_frozen_mu_guard()
    coordinates = a1_test_frozen_coordinates()
    coordinates25 = Set((alpha^25, spin) for (alpha, spin) in coordinates)
    coordinates64 = Set((Float64(alpha), Float64(spin))
        for (alpha, spin) in coordinates)
    A1TestEvaluatorGuard(coordinates25, coordinates64, mus.mu_values,
                         mus.mu25_values, Ref(0))
end

function a1_test_guard_violation!(guard::A1TestEvaluatorGuard,
                                  evaluator::Symbol, message::AbstractString)
    guard.trips[] += 1
    throw(A1H.A1Error(:FROZEN_EVALUATOR_GUARD,
        string(evaluator, " ", message)))
end

function a1_test_exact_coordinate_key(guard::A1TestEvaluatorGuard,
        evaluator::Symbol, coordinate, coordinate25)
    exact(value) = try
        A1H.exact_rational(value)
    catch
        a1_test_guard_violation!(guard, evaluator,
            "received a coordinate that cannot be checked exactly")
    end
    if !isnothing(coordinate25)
        return (exact(coordinate25[1]), exact(coordinate25[2]))
    end
    alpha, spin = coordinate
    return (exact(alpha)^25, exact(spin))
end

function a1_test_within_ulps(value::Float64, reference::Float64, ulps::Int=4)
    isfinite(value) && isfinite(reference) || return false
    lower, upper = reference, reference
    for _ in 1:ulps
        lower = prevfloat(lower)
        upper = nextfloat(upper)
    end
    return lower <= value <= upper
end

function a1_test_float_coordinate_is_frozen(guard::A1TestEvaluatorGuard,
                                            coordinate, evaluator::Symbol)
    isnothing(coordinate) && return false
    length(coordinate) == 2 ||
        a1_test_guard_violation!(guard, evaluator,
            "received a malformed Float64 coordinate pair")
    value = try
        (Float64(coordinate[1]), Float64(coordinate[2]))
    catch
        a1_test_guard_violation!(guard, evaluator,
            "received a coordinate that cannot be checked as Float64")
    end
    all(isfinite, value) ||
        a1_test_guard_violation!(guard, evaluator,
            "received a nonfinite Float64 coordinate")
    return any(reference ->
        a1_test_within_ulps(value[1], reference[1]) &&
        a1_test_within_ulps(value[2], reference[2]), guard.coordinates64)
end

function assert_a1_test_evaluator_allowed(guard::A1TestEvaluatorGuard,
        evaluator::Symbol; coordinate=nothing, coordinate25=nothing,
        mu_eV=nothing,
        mu25_eV25=nothing, mu_origins=())
    if !isnothing(coordinate) || !isnothing(coordinate25)
        a1_test_float_coordinate_is_frozen(guard, coordinate, evaluator) &&
            a1_test_guard_violation!(guard, evaluator,
                "received Float64 arguments at a frozen coordinate")
        key = a1_test_exact_coordinate_key(guard, evaluator, coordinate,
                                           coordinate25)
        key in guard.coordinates25 &&
            a1_test_guard_violation!(guard, evaluator,
                "reached a frozen (alpha^25, spin) coordinate")
    end
    frozen_origin(origin) = startswith(String(origin), "grid:j=") ||
        startswith(String(origin), "replay:mu=") ||
        startswith(String(origin), "seam:s0=")
    frozen_mu_origin = any(frozen_origin, mu_origins)
    frozen_mu25 = false
    if !isnothing(mu25_eV25)
        exact_mu25 = try
            A1H.exact_rational(mu25_eV25)
        catch
            a1_test_guard_violation!(guard, evaluator,
                "received a μ25 value that cannot be checked exactly")
        end
        frozen_mu25 = exact_mu25 in guard.mu25_values
    end
    frozen_mu = false
    if !isnothing(mu_eV)
        mu64 = try
            Float64(mu_eV)
        catch
            a1_test_guard_violation!(guard, evaluator,
                "received a μ that cannot be checked")
        end
        frozen_mu = isfinite(mu64) && any(guard.mu_values) do frozen
            isapprox(mu64, frozen; rtol=32 * eps(Float64), atol=0)
        end
    end
    (frozen_mu_origin || frozen_mu25 || frozen_mu) &&
        a1_test_guard_violation!(guard, evaluator, "reached a frozen μ input")
    return nothing
end

function a1_test_guarded_evaluator(guard, evaluator_name, evaluator, input_details)
    function guarded_evaluator(args...; kwargs...)
        details = input_details(args...)
        assert_a1_test_evaluator_allowed(guard, evaluator_name; details...)
        return evaluator(args...; kwargs...)
    end
    return guarded_evaluator
end

function a1_test_guarded_real_evaluators(guard::A1TestEvaluatorGuard;
        active_input=Ref{Any}(nothing),
        kernel_evaluator::Function=A1H._a1_production_kernel_evaluator,
        nlo_evaluator::Function=A1H._nlo_node_value,
        fit_evaluator::Function=A1H._fit_rate,
        production_rate_evaluator::Function=A1H._production_result,
        grid_point_evaluator::Function=A1S3.superrad_grid_point,
        grid_reference_evaluator::Function=A1H._grid_reference,
        fit_real_evaluator::Function=A1S3.fit_real,
        ymap_evaluator::Function=A1S3.superrad_y)
    kernel = a1_test_guarded_evaluator(guard, :kernel,
        kernel_evaluator,
        (node, job, context) -> (; coordinate=(node.alpha, node.spin),
                                  mu_eV=context.mu_eV))
    nlo = a1_test_guarded_evaluator(guard, :nlo, nlo_evaluator,
        (node, mass) -> (; coordinate=(node.alpha, node.spin),
            mu_eV=node.alpha / (A1H.WP.c13_g_ev_inverse_per_msun() * mass)))
    fit = a1_test_guarded_evaluator(guard, :fit, fit_evaluator,
        (alpha, spin, r_g, fits) -> (; coordinate=(alpha, spin),
                                     mu_eV=alpha / r_g))
    grid_point = function(alpha, spin, r_g, grid, triangulations;
                          coordinate25=nothing)
        mu_eV = alpha / r_g
        assert_a1_test_evaluator_allowed(guard, :superrad_grid_point;
            coordinate=(alpha, spin), coordinate25, mu_eV)
        assert_a1_test_evaluator_allowed(guard, :superrad_y;
            coordinate=(alpha, spin), coordinate25, mu_eV)
        return grid_point_evaluator(alpha, spin, r_g, grid, triangulations)
    end
    grid_reference = a1_test_guarded_evaluator(guard, :superrad_grid_point,
        grid_reference_evaluator,
        (alpha, spin, r_g, runtime) -> (; coordinate=(alpha, spin),
                                        mu_eV=alpha / r_g))
    fit_real = function(alpha, spin, fits; input=nothing)
        coordinate25 = isnothing(input) ? nothing :
            (input.alpha25, input.spin)
        assert_a1_test_evaluator_allowed(guard, :fit_real;
            coordinate=(alpha, spin), coordinate25,
            mu_eV=isnothing(input) ? nothing : input.mu_eV,
            mu25_eV25=isnothing(input) ? nothing : input.mu25_eV25,
            mu_origins=isnothing(input) ? () : input.mu_origins)
        return fit_real_evaluator(alpha, spin, fits)
    end
    ymap = function(alpha, spin)
        input = active_input[]
        coordinate25 = isnothing(input) ? nothing :
            (input.alpha25, input.spin)
        assert_a1_test_evaluator_allowed(guard, :superrad_y;
            coordinate=(alpha, spin), coordinate25,
            mu_eV=isnothing(input) ? nothing : input.mu_eV,
            mu25_eV25=isnothing(input) ? nothing : input.mu25_eV25,
            mu_origins=isnothing(input) ? () : input.mu_origins)
        return ymap_evaluator(alpha, spin)
    end
    rate = function(input, table, runtime_inputs, seam_discrepancy, w_lookup;
                    kwargs...)
        metadata = (; coordinate=(input.alpha, input.spin), mu_eV=input.mu_eV,
                    coordinate25=(input.alpha25, input.spin),
                    mu25_eV25=input.mu25_eV25, mu_origins=input.mu_origins)
        assert_a1_test_evaluator_allowed(guard, :production_rate; metadata...)
        if input.alpha25 < A1S3.GRID_SWITCH^25
            assert_a1_test_evaluator_allowed(guard, :fit_real; metadata...)
        else
            assert_a1_test_evaluator_allowed(guard, :superrad_grid_point; metadata...)
            assert_a1_test_evaluator_allowed(guard, :superrad_y; metadata...)
        end
        active_input[] = input
        return production_rate_evaluator(input, table, runtime_inputs,
            seam_discrepancy, w_lookup; kwargs...)
    end
    return (; kernel, nlo, fit, rate, ymap, grid_point, grid_reference, fit_real,
            active_input)
end

function synthetic_a1_private_identity_strings()
    hostname = try
        strip(read(`hostname`, String))
    catch
        strip(get(ENV, "HOSTNAME", get(ENV, "COMPUTERNAME", "")))
    end
    short_hostname = try
        strip(read(`hostname -s`, String))
    catch
        ""
    end
    isempty(short_hostname) &&
        (short_hostname = isempty(hostname) ? "" : first(split(hostname, '.')))
    username = try
        strip(read(`id -un`, String))
    catch
        strip(get(ENV, "USER", get(ENV, "USERNAME", "")))
    end
    return filter(value -> !isempty(value), [hostname, short_hostname, username])
end

const A1_TEST_PRIVATE_IDENTITIES = synthetic_a1_private_identity_strings()

synthetic_a1_contains_private_identity(text, identities) =
    any(identity -> occursin(identity, text), identities)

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
        diagnostics=(synthetic=true, precision=job.precision,
                     depth=job.depth, bits=job.bits))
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

function synthetic_a1_coverage_from_table(table, runtime_inputs)
    nodes = table.node_list.nodes
    heldouts = runtime_inputs.heldouts
    seed_presence = Dict((node.alpha, node.spin) => :present for node in nodes)
    selection = A1H.frozen_a1_memberships(nodes, heldouts;
        presence_by_coordinate=seed_presence)
    seams = [A1H.A1SeamComparison(point.id, :present, aq(1), aq(1), aq(0))
             for point in (selection.a1_3_seams..., selection.pr1_seams...)]
    grid_rows = [A1H.A1GridComparison(point.id, point.alpha, point.spin, :present,
        aq(1), aq(1), aq(1), aq(1)) for point in selection.a1_4_grid]
    heldout_rows = [A1H.A1HeldoutComparison(point.id, point.alpha, point.spin,
        :present, aq(1), aq(1)) for point in selection.heldouts]
    return A1H._coverage_from_outputs(table, runtime_inputs, seams,
                                       grid_rows, heldout_rows)
end

function synthetic_a1_superrad()
    fits = A1S3.SuperRadFits(zeros(3, 4), zeros(4, 3), zeros(4, 3))
    fit_data = A1S3.SuperRadFitData(fits, repeat("a", 64),
        A1S3._superrad_float_arrays_sha256(fits.amat1, fits.bmat1, fits.cmat1))
    points = Float64[0.0 0.6; 1.0 0.6; 0.0 0.995; 1.0 0.995]
    simplices = Int64[0 1 3; 0 3 2]
    y_axis = collect(range(0.0, 1.0; length=320))
    spin_axis = collect(range(0.6, 0.995; length=320))
    y = repeat(y_axis, outer=320)
    spins = repeat(spin_axis, inner=320)
    wr = 1.0 .+ y .* 0.5 .+ spins .* 0.1
    wi = -2.0 .- y .* 0.25 .- spins .* 0.1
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

function synthetic_a1_w_index(runtime_inputs; record_count::Int=57_500)
    identity = A1S3.FROZEN_W_IDENTITIES
    entries = Dict{Tuple{A1BR,Int},A1S3.WBinding}()
    sizehint!(entries, record_count)
    w_value = Nemo.ArbField(402)(0)
    for (point_index, point) in enumerate(runtime_inputs.mu_points)
        row_limit = point_index == 1 ? 520 : 518
        for row_id in 1:row_limit
            length(entries) == record_count && break
            key = point.mu25_ev25
            origin_tuple = Tuple(point.origins)
            entry = A1S3.WBinding(:COMPLETE, key, row_id, origin_tuple, w_value, 402,
                identity.run_record_content_sha256,
                identity.run_record_compressed_sha256,
                identity.results_content_sha256,
                identity.results_compressed_sha256)
            entries[(key, row_id)] = entry
        end
        length(entries) == record_count && break
    end
    length(entries) == record_count || error("synthetic w index has the wrong record count")
    return A1S3.FrozenWBindingIndex(entries,
        identity.run_record_content_sha256,
        identity.results_content_sha256,
        identity.run_record_compressed_sha256,
        identity.results_compressed_sha256, record_count)
end

function evidence(compatible::Bool)
    return A1S3.RowEvidence(true, true, true, true, true, 0.5, false, true,
        false, compatible ? (true, true) : (false, false), false, :synthetic)
end

@testset "CYAX-0252 A1 canonical record values" begin
    rational = aq(2, 4)
    arb_value = Nemo.ArbField(402)(Nemo.QQ(aq(1, 3)))
    acb_field = Nemo.AcbField(402)
    acb_value = acb_field(arb_value, Nemo.ArbField(402)(2))
    values = Dict{String,Any}(
        "rational" => rational,
        "bigint" => BigInt(2)^100,
        "symbol" => :synthetic_status,
        "arb" => arb_value,
        "acb" => acb_value,
        "not_finite" => NaN)
    safe = A1H._json_safe(values)
    @test safe["rational"] == Dict("numerator" => "1", "denominator" => "2")
    @test safe["bigint"] == string(BigInt(2)^100)
    @test safe["symbol"] == "synthetic_status"
    @test safe["arb"] == A1S3.canonical_scalar(arb_value)
    @test safe["acb"] == A1S3.canonical_scalar(acb_value)
    @test safe["not_finite"] == "NaN"
    @test A1H.exact_rational(safe["rational"]) == aq(1, 2)
    a1_test_assert_error_category(:INVALID_RATIONAL, () -> A1H.exact_rational(
        Dict("numerator" => "2", "denominator" => "4")))
    @test A1H._canonical_record_rational(safe["rational"]) == aq(1, 2)
    a1_test_assert_error_category(:INVALID_RATIONAL, () ->
        A1H._canonical_record_rational("1/2"))
    @test A1S3.parse_step3_json(A1S3._canonical_json_bytes(safe))["bigint"] ==
          string(BigInt(2)^100)

    table = synthetic_a1_table()
    job = first(A1H._table_job_record(table))
    @test job["alpha"] == Dict("numerator" => "1", "denominator" => "10")
    @test job["spin"] == Dict("numerator" => "1", "denominator" => "2")
    @test A1S3.parse_step3_json(A1S3._canonical_json_bytes(job))["alpha"] ==
          job["alpha"]

    tally = A1S3.tally_rows([evidence(true), evidence(false)]; multiplicities=[1, 2])
    point = A1S3.WP.MuPoint(aq(3, 7)^25, aq(3, 7), ["synthetic-canonical-tally"])
    tally_record = A1H._tally_record(tally, 1, point)
    @test tally_record["mu25_eV25"] == A1H._json_safe(point.mu25_ev25)
    @test A1H._canonical_record_rational(tally_record["mu25_eV25"]) ==
          point.mu25_ev25
    @test A1H._canonical_record_rational(tally_record["lower_compatible_weight"]) ==
          tally.lower_compatible_weight
    @test A1H._canonical_record_rational(tally_record["upper_compatible_weight"]) ==
          tally.upper_compatible_weight
    @test A1H._canonical_record_rational(tally_record["unresolved_weight"]) ==
          tally.unresolved_weight
end

@testset "CYAX-0252 A1 test guard blocks frozen evaluator inputs" begin
    guard = a1_test_evaluator_guard()
    @test length(A1_TEST_PRIVATE_IDENTITIES) == 3
    @test !isempty(A1_TEST_PRIVATE_IDENTITIES[2])
    frozen_mu_construction = a1_test_frozen_mu_guard()
    gravitational_scale = A1S3.WP.c13_g_ev_inverse_per_msun()
    expected_seam_mu_values = Set{A1BR}(
        seam_alpha / (gravitational_scale * mass)
        for seam_alpha in A1_TEST_FROZEN_SEAM_ALPHAS
        for mass in A1_TEST_FROZEN_PUBLIC_MASSES)
    expected_mu25_values = Set{A1BR}(
        A1S3.WP.power_of_ten(index - 350) for index in 0:100)
    replay_mu = aq(27, 10^14)
    push!(expected_mu25_values, replay_mu^25)
    union!(expected_mu25_values, (mu^25 for mu in expected_seam_mu_values))
    expected_mu_values = Set(Float64(10.0^(-14 + 4 * index / 100))
        for index in 0:100)
    push!(expected_mu_values, Float64(replay_mu))
    union!(expected_mu_values, Float64.(expected_seam_mu_values))
    @test length(expected_seam_mu_values) == 9
    @test Set(frozen_mu_construction.seam_mu_values) == expected_seam_mu_values
    @test length(guard.mu25_values) == 111
    @test guard.mu25_values == expected_mu25_values
    @test length(guard.mu_values) == 111
    @test guard.mu_values == expected_mu_values

    frozen_coordinate = (first(A1H.A1_NODE_ALPHAS), first(A1H.A1_SPINS))
    blocked_calls = Ref(0)
    never_reached = (args...; kwargs...) -> begin
        blocked_calls[] += 1
        error("frozen-input self-test reached its evaluator stub")
    end
    coordinate_guarded = a1_test_guarded_evaluator(guard, :fit_real,
        never_reached, args -> (; coordinate=frozen_coordinate))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD,
        () -> coordinate_guarded(:synthetic))
    @test blocked_calls[] == 0

    midpoint_coordinate_guarded = a1_test_guarded_evaluator(guard, :fit_real,
        never_reached, args -> (; coordinate=(nextfloat(Float64(frozen_coordinate[1])),
            Float64(frozen_coordinate[2])),
            coordinate25=(frozen_coordinate[1]^25, frozen_coordinate[2])))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD,
        () -> midpoint_coordinate_guarded(:synthetic))
    @test blocked_calls[] == 0

    nonfrozen_coordinate25_guarded = a1_test_guarded_evaluator(guard, :fit_real,
        never_reached, args -> (; coordinate=(Float64(frozen_coordinate[1]),
            Float64(frozen_coordinate[2])),
            coordinate25=(frozen_coordinate[1]^25 + aq(1, 10^40),
                          frozen_coordinate[2])))
    trips_before_nonfrozen_coordinate25 = guard.trips[]
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD,
        () -> nonfrozen_coordinate25_guarded(:synthetic))
    @test guard.trips[] == trips_before_nonfrozen_coordinate25 + 1
    @test blocked_calls[] == 0

    frozen_mu25 = A1S3.WP.power_of_ten(-350)
    mu_guarded = a1_test_guarded_evaluator(guard, :production_rate,
        never_reached, args -> (; coordinate=(aq(111, 1000), aq(203, 250)),
                                 mu25_eV25=frozen_mu25))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () -> mu_guarded(:synthetic))
    @test blocked_calls[] == 0

    malformed_mu25 = a1_test_guarded_evaluator(guard, :production_rate,
        never_reached, args -> (; coordinate=(aq(111, 1000), aq(203, 250)),
                                 mu25_eV25="malformed"))
    trips_before_malformed = guard.trips[]
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD,
        () -> malformed_mu25(:synthetic))
    @test guard.trips[] == trips_before_malformed + 1
    @test blocked_calls[] == 0

    seam_mu_guarded = a1_test_guarded_evaluator(guard, :production_rate,
        never_reached, args -> (; coordinate=(aq(111, 1000), aq(203, 250)),
            mu_origins=("seam:s0=0.05:mass_ref=min",)))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD,
        () -> seam_mu_guarded(:synthetic))
    @test blocked_calls[] == 0

    real_evaluators = a1_test_guarded_real_evaluators(guard;
        kernel_evaluator=never_reached,
        nlo_evaluator=never_reached,
        fit_evaluator=never_reached,
        production_rate_evaluator=never_reached,
        grid_point_evaluator=never_reached,
        grid_reference_evaluator=never_reached,
        fit_real_evaluator=never_reached,
        ymap_evaluator=never_reached)
    frozen_node = A1S3.TensorNode("guard-self-test",
        frozen_coordinate[1], frozen_coordinate[2])
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () ->
        real_evaluators.kernel(frozen_node, nothing, (mu_eV=1.0,)))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () ->
        real_evaluators.nlo(frozen_node, aq(1)))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () ->
        real_evaluators.fit(frozen_coordinate[1], frozen_coordinate[2], 1.0, nothing))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () ->
        real_evaluators.ymap(frozen_coordinate[1], frozen_coordinate[2]))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () ->
        real_evaluators.grid_point(frozen_coordinate[1], frozen_coordinate[2],
            1.0, nothing, nothing))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () ->
        real_evaluators.grid_reference(frozen_coordinate[1], frozen_coordinate[2],
            1.0, nothing))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () ->
        real_evaluators.fit_real(frozen_coordinate[1], frozen_coordinate[2], nothing))

    untagged_seam_mu = first(A1_TEST_FROZEN_SEAM_ALPHAS) /
        (gravitational_scale * first(A1_TEST_FROZEN_PUBLIC_MASSES))
    untagged_seam_node = A1S3.TensorNode("untagged-seam-mu",
        aq(111, 1000), aq(203, 250))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () ->
        real_evaluators.kernel(untagged_seam_node, nothing,
            (mu_eV=Float64(untagged_seam_mu),)))
    @test blocked_calls[] == 0

    frozen_mu_input = (alpha=aq(111, 1000), spin=aq(203, 250),
        alpha25=aq(111, 1000)^25,
        mu_eV=Float64(aq(1, 10^14)), mu25_eV25=A1S3.WP.power_of_ten(-350),
        mu_origins=("grid:j=0",))
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD, () ->
        real_evaluators.rate(frozen_mu_input, nothing, nothing, nothing, nothing))
    real_evaluators.active_input[] = frozen_mu_input
    a1_test_assert_error_category(:FROZEN_EVALUATOR_GUARD,
        () -> real_evaluators.ymap(0.111, 0.812))
    @test blocked_calls[] == 0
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
    a1_test_assert_error_category(:HELDOUT_IS_NODE, () ->
        A1H.a1_check_8(held; expected_count=1,
            node_coordinates=Set([(aq(3, 20), aq(9, 20))])))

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
    limited = first(node_coordinates)
    limited_presence[(limited.alpha, limited.spin)] = :reference_limited
    limited_frozen = A1H.frozen_a1_memberships(nodes, heldouts;
        presence_by_coordinate=limited_presence)
    @test A1H.nb4_coverage(limited_frozen.coverage;
        expected_membership_counts).status == :PASS
    heldout_limited_presence = copy(presence)
    heldout_limited = first(heldout_coordinates)
    heldout_limited_presence[(heldout_limited.alpha, heldout_limited.spin)] =
        :reference_limited
    heldout_limited_frozen = A1H.frozen_a1_memberships(nodes, heldouts;
        presence_by_coordinate=heldout_limited_presence)
    heldout_limited_coverage = A1H.nb4_coverage(heldout_limited_frozen.coverage;
        expected_membership_counts)
    @test heldout_limited_coverage.status == :PASS
    @test heldout_limited_coverage.details["distinct"] == 177
    @test heldout_limited_coverage.details["reference_limited"] == 1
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
    a1_test_assert_error_category(:NODE_LIST_IDENTITY_MISMATCH, () ->
        A1H._verify_grant1_build_record(changed_build, custody, options, table))

    runtime_nodes = A1S3.synthetic_node_list(
        [A1S3.TensorNode("runtime-node", aq(1, 3), aq(3, 5))])
    runtime_inputs = (node_list=runtime_nodes,
        superrad_source_bytes=UInt8[0x53, 0x52, 0x43],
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
    @test identity_values["superrad_code"] == bytes2hex(SHA.sha256(runtime_inputs.superrad_source_bytes))
    @test identity_values["y_map"] == source_identity.file_sha256s[
        "scripts/cyax252_step3/superrad.jl"]
end

@testset "CYAX-0252 A1 ordered first-failure closure" begin
    a1_test_with_persistent_tempdir(CYAX252_A1_TMPDIR) do root
        recorder = A1H.begin_phase_log(joinpath(root, "grant2"), "grant2",
                                       "synthetic-closure")
        for phase in ("launcher_start", "runtime_load", "pre_entry_checks",
                      "input_and_geometry_verification",
                      "frozen_table_digest_verification")
            A1H.with_phase!(() -> nothing, recorder, phase)
        end
        checks = A1H.A1CheckResult[]
        closed = Ref{Union{Nothing,String}}(nothing)
        diagnostics_stopped = Ref(false)
        calls = Ref(0)
        first = A1H._evaluate_ordered_check!(checks, recorder, root, "A1-1", closed,
            () -> A1H._check_result("A1-1", :PASS);
            diagnostic_stopped=diagnostics_stopped)
        failing = A1H._evaluate_ordered_check!(checks, recorder, root, "A1-3", closed,
            () -> A1H._check_result("A1-3", :FAIL; diagnosis="synthetic failure");
            diagnostic_stopped=diagnostics_stopped)
        later_ids = ("A1-2", "A1-4", "A1-5", "A1-6", "A1-7", "A1-8")
        later = [A1H._evaluate_ordered_check!(checks, recorder, root, id, closed,
            () -> begin
                calls[] += 1
                A1H._check_result(id, id == "A1-5" ? :UNGATED : :PASS)
            end; diagnostic_stopped=diagnostics_stopped) for id in later_ids]
        @test first.status == :PASS
        @test failing.status == :FAIL
        @test getfield.(later, :status) ==
              [:DIAGNOSTIC_PASS, :DIAGNOSTIC_PASS, :UNGATED,
               :DIAGNOSTIC_PASS, :DIAGNOSTIC_PASS, :DIAGNOSTIC_PASS]
        @test calls[] == length(later_ids) - 1
        coverage = A1H._diagnostic_check(A1H._check_result("NB-4", :PASS))
        verdict = A1H.joint_verdict(checks, coverage, Any[];
            closure_reason=closed[])
        @test verdict.status == :FAIL
        @test verdict.details["closing_check"] == "A1-3"
        @test verdict.details["closure_reason"] == closed[]

        technical_root = joinpath(root, "technical")
        technical_recorder = A1H.begin_phase_log(technical_root, "grant2",
                                                 "synthetic-diagnostic-technical")
        for phase in ("launcher_start", "runtime_load", "pre_entry_checks",
                      "input_and_geometry_verification",
                      "frozen_table_digest_verification")
            A1H.with_phase!(() -> nothing, technical_recorder, phase)
        end
        technical_checks = A1H.A1CheckResult[]
        technical_closed = Ref{Union{Nothing,String}}(nothing)
        technical_stop = Ref(false)
        for id in ("A1-1", "A1-3", "A1-2")
            A1H._evaluate_ordered_check!(technical_checks, technical_recorder,
                technical_root, id,
                technical_closed, () -> A1H._check_result(id, :PASS);
                diagnostic_stopped=technical_stop)
        end
        A1H._evaluate_ordered_check!(technical_checks, technical_recorder,
            technical_root, "A1-4",
            technical_closed, () -> A1H._check_result("A1-4", :FAIL);
            diagnostic_stopped=technical_stop)
        A1H._evaluate_ordered_check!(technical_checks, technical_recorder,
            technical_root, "A1-5",
            technical_closed, () -> A1H._check_result("A1-5", :UNGATED);
            diagnostic_stopped=technical_stop)
        technical = A1H._evaluate_ordered_check!(technical_checks, technical_recorder,
            technical_root,
            "A1-6", technical_closed,
            () -> error("synthetic post-closure technical failure");
            diagnostic_stopped=technical_stop)
        not_run = A1H._evaluate_ordered_check!(technical_checks, technical_recorder,
            technical_root,
            "A1-7", technical_closed,
            () -> error("must remain uncalled after diagnostic technical failure");
            diagnostic_stopped=technical_stop)
        later_not_run = A1H._evaluate_ordered_check!(technical_checks,
            technical_recorder, technical_root, "A1-8", technical_closed,
            () -> error("must remain uncalled after diagnostic technical failure");
            diagnostic_stopped=technical_stop)
        technical_coverage = A1H._evaluate_ordered_result!(technical_recorder,
            technical_root,
            "NB-4_distinct_coverage_count", "NB-4", technical_closed,
            technical_stop, () -> error("NB-4 must remain uncalled"))
        @test technical.status == :DIAGNOSTIC_TECHNICAL_FAILURE
        @test not_run.status == :DIAGNOSTIC_NOT_RUN
        @test later_not_run.status == :DIAGNOSTIC_NOT_RUN
        @test technical_coverage.status == :DIAGNOSTIC_NOT_RUN
        technical_checks = [technical_checks[1], technical_checks[2],
            technical_checks[3], technical_checks[4], technical_checks[5],
            technical, not_run, later_not_run]
        technical_verdict = A1H.joint_verdict(technical_checks,
            technical_coverage, Any[]; closure_reason=technical_closed[])
        @test technical_verdict.status == :FAIL
        @test technical_verdict.details["closing_check"] == "A1-4"

        valid_checks = [A1H._check_result(id,
            id == "A1-5" ? :UNGATED : :PASS) for id in A1H.A1_CHECK_IDS]
        valid_coverage = A1H._check_result("NB-4", :PASS)
        diagnostic_first = copy(valid_checks)
        diagnostic_first[1] = A1H._check_result("A1-1", :DIAGNOSTIC_PASS)
        a1_test_assert_error_category(:INVALID_DIAGNOSTIC_SEQUENCE, () ->
            A1H.joint_verdict(diagnostic_first, valid_coverage, Any[];
                expected_mu_count=0))

        first_failure_checks = [A1H._check_result(id,
            id == "A1-1" ? :FAIL : id == "A1-5" ? :UNGATED : :DIAGNOSTIC_PASS)
            for id in A1H.A1_CHECK_IDS]
        diagnostic_coverage = A1H._check_result("NB-4", :DIAGNOSTIC_PASS)
        a1_test_assert_error_category(:CLOSING_CHECK_MISMATCH, () ->
            A1H.joint_verdict(first_failure_checks, diagnostic_coverage, Any[];
                expected_mu_count=0, closing_check="A1-3"))

        wrong_ungated_checks = copy(valid_checks)
        wrong_ungated_checks[findfirst(==("A1-5"), A1H.A1_CHECK_IDS)] =
            A1H._check_result("A1-5", :PASS)
        a1_test_assert_error_category(:UNGATED_CHECK_MISMATCH, () ->
            A1H.joint_verdict(wrong_ungated_checks, valid_coverage, Any[];
                expected_mu_count=0))

        invalid_tally = (counts=(C=0, X=0, B=0, U=0), total=0,
            lower_compatible_weight=aq(0), upper_compatible_weight=aq(0),
            unresolved_weight=aq(0))
        a1_test_assert_error_category(:INVALID_TALLY, () ->
            A1H.joint_verdict(valid_checks, valid_coverage, [invalid_tally];
                expected_mu_count=1))
        diagnostic_tally_verdict = A1H.joint_verdict(first_failure_checks,
            diagnostic_coverage, [invalid_tally]; expected_mu_count=1)
        @test diagnostic_tally_verdict.status == :FAIL
        @test diagnostic_tally_verdict.details["closing_check"] == "A1-1"
        @test diagnostic_tally_verdict.details["tally_diagnostic_failure"]["status"] ==
              "DIAGNOSTIC_TECHNICAL_FAILURE"
        @test diagnostic_tally_verdict.details["tally_diagnostic_failure"]["error_category"] ==
              "INVALID_TALLY"

        nb4_tally_failure = A1H.A1Error(:INVALID_TALLY,
                                        "synthetic malformed tally")
        nb4_tally_verdict = A1H.joint_verdict(valid_checks,
            A1H._check_result("NB-4", :FAIL), Any[];
            expected_mu_count=1, tally_diagnostic_failure=nb4_tally_failure)
        @test nb4_tally_verdict.status == :FAIL
        @test nb4_tally_verdict.details["closing_check"] == "NB-4"
        @test nb4_tally_verdict.details["tally_diagnostic_failure"]["status"] ==
              "DIAGNOSTIC_TECHNICAL_FAILURE"
        @test nb4_tally_verdict.details["tally_diagnostic_failure"]["error_category"] ==
              "INVALID_TALLY"

        unavailable_nb4_verdict = A1H.joint_verdict(valid_checks,
            A1H._check_result("NB-4", :UNAVAILABLE), Any[];
            expected_mu_count=0)
        @test unavailable_nb4_verdict.status == :FAIL
        @test unavailable_nb4_verdict.details["closing_check"] == "NB-4"
        @test unavailable_nb4_verdict.details["coverage"] == "UNAVAILABLE"

        limited_nb4 = A1H._diagnostic_check(A1H._check_result("NB-4", :UNAVAILABLE;
            reference_status="REFERENCE_LIMITED"))
        limited_nb4_verdict = A1H.joint_verdict(first_failure_checks,
            limited_nb4, Any[]; expected_mu_count=0,
            closure_reason="synthetic A1-1 closure")
        @test limited_nb4.status == :DIAGNOSTIC_REFERENCE_LIMITED
        @test limited_nb4_verdict.status == :FAIL
        @test limited_nb4_verdict.details["closing_check"] == "A1-1"
        @test limited_nb4_verdict.details["coverage"] == "DIAGNOSTIC_REFERENCE_LIMITED"
    end
end

@testset "CYAX-0252 A1 dyadic serialization equivalence" begin
    rng = A1TestDyadicRNG(0x6a09e667f3bcc909)
    mismatch = nothing
    for index in 1:100_000
        q = if index % 997 == 0
            BigInt(0)//BigInt(1)
        else
            magnitude = a1_test_random_odd_bigint!(rng)
            signed_numerator = isodd(index) ? -magnitude : magnitude
            exponent = a1_test_dyadic_exponent!(rng, index)
            exponent >= 0 ?
                (signed_numerator << exponent)//BigInt(1) :
                signed_numerator//(BigInt(1) << -exponent)
        end
        actual = A1S3._dyadic_text(q)
        expected = a1_test_old_dyadic_text(q)
        if actual != expected
            mismatch = (index=index, q=q, actual=actual, expected=expected)
            break
        end
    end
    @test mismatch === nothing

    for q in (BigInt(1)//BigInt(3), BigInt(-10)//BigInt(7),
              BigInt(42)//BigInt(15), BigInt(1)//BigInt(0))
        actual_error = try
            A1S3._dyadic_text(q)
            nothing
        catch err
            err
        end
        expected_error = try
            a1_test_old_dyadic_text(q)
            nothing
        catch err
            err
        end
        @test actual_error isa A1S3.Step3Error
        @test expected_error isa A1S3.Step3Error
        @test actual_error.category == expected_error.category ==
              :NON_DYADIC_SERIALIZATION
        @test actual_error.message == expected_error.message
    end
end

@testset "CYAX-0252 A1 synthetic fixture qualification and projection" begin
    table = synthetic_full_a1_table()
    a1_test_discard_canonical_serializations(table, 1)
    GC.gc(true)
    GC.gc(true)
    yield()
    serialization_live_baseline = Base.gc_live_bytes()
    prior_serialization_count = 0
    for total_serialization_count in (1, 2, 4, 8)
        a1_test_discard_canonical_serializations(table,
            total_serialization_count - prior_serialization_count)
        GC.gc(true)
        GC.gc(true)
        yield()
        serialization_live = Base.gc_live_bytes()
        retained_growth = max(0, Int(serialization_live) -
                                Int(serialization_live_baseline))
        growth_per_call = retained_growth / total_serialization_count
        @test growth_per_call < A1_TEST_SERIALIZATION_LIVE_GROWTH_LIMIT
        prior_serialization_count = total_serialization_count
    end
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
    a1_test_assert_error_category(:FIXTURE_IDENTITY_MISMATCH, () ->
        A1H._verify_fixture_coverage(table, runtime_inputs, mismatched_fixtures))
    fixture_records = A1H._fixture_qualification_records(fixtures)
    @test length(fixture_records) == 100
    @test all(length(record["jobs"]) == 4 && length(record["pairs"]) == 4 &&
              record["qualified_component"]["bits"] == 402 &&
              record["qualified_component"]["depth"] == 16000
              for record in fixture_records)
    roundtripped_fixture = A1H._fixture_from_record(A1H._json_safe(first(fixture_records)))
    @test length(roundtripped_fixture.jobs) == 4
    @test length(roundtripped_fixture.pairs) == 4
    @test A1S3.canonical_scalar(roundtripped_fixture.jobs[4].w_eV) ==
          A1S3.canonical_scalar(
              fixtures[(roundtripped_fixture.node.alpha,
                        roundtripped_fixture.node.spin)].jobs[4].w_eV)

    a1_test_with_persistent_tempdir(CYAX252_A1_TMPDIR) do root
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
    full_value = A1S3.interpolate_r(table, aq(55, 1000), aq(62, 100))
    projected_value = A1S3.interpolate_r(projection, aq(55, 1000), aq(62, 100))
    @test Nemo.contains_zero(full_value.r - projected_value.r)
    @test Nemo.contains_zero(full_value.margin - projected_value.margin)
    @test full_value.vertices == projected_value.vertices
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
    real_evaluators = a1_test_guarded_real_evaluators(a1_test_evaluator_guard())
    w_lookup = A1S3.production_w_lookup(empty_w_index)
    grid_input = A1H._point_rate_input(aq(1, 10), aq(4, 5),
                                       A1S3.PREREGISTERED_NODE_MASS_MSUN)
    dispatched = @which A1S3.production_rate(grid_input, table, grid,
        triangulations, fits; w_lookup, seam_discrepancy)
    @test dispatched.module == A1S3
    @test dispatched.sig.parameters[end - 2] == typeof(grid)
    @test dispatched.sig.parameters[end - 1] == typeof(triangulations)
    @test dispatched.sig.parameters[end] == typeof(fits)
    grid_rate = real_evaluators.rate(grid_input, table, runtime,
        seam_discrepancy, w_lookup)
    @test grid_rate.status == :finite
    @test grid_rate.source == :superrad_grid
    grid_point = real_evaluators.grid_point(Float64(grid_input.alpha),
        Float64(grid_input.spin),
        Float64(grid_input.alpha) / Float64(grid_input.mu_eV),
        grid, triangulations;
        coordinate25=(grid_input.alpha25, grid_input.spin))
    @test grid_point.status == :FINITE

    low_input = A1H._point_rate_input(aq(1, 100), aq(4, 5),
                                      A1S3.PREREGISTERED_NODE_MASS_MSUN)
    identities = A1S3.FROZEN_W_IDENTITIES
    low_w_lookup = (key, row_id) -> A1S3.WBinding(:COMPLETE, key, row_id,
        low_input.mu_origins, comparison_field(0), 402,
        identities.run_record_content_sha256, identities.run_record_compressed_sha256,
        identities.results_content_sha256, identities.results_compressed_sha256)
    low_rate = real_evaluators.rate(low_input, table, runtime,
        seam_discrepancy, low_w_lookup)
    expected_real = comparison_field(real_evaluators.fit_real(Float64(low_input.alpha),
        Float64(low_input.spin), fits.fits; input=low_input)) * low_input.mu_eV /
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
    population_ymap_calls = Ref(0)
    population_guard = a1_test_evaluator_guard()
    population_evaluators = a1_test_guarded_real_evaluators(population_guard)
    population_evaluated_mu25 = A1BR[]
    population_evaluated_nodes = Tuple{A1BR,A1BR}[]
    population_rate_evaluator = (input, local_table, local_runtime,
        discrepancy, lookup; projection_cache) -> begin
        push!(population_evaluated_mu25, input.mu25_eV25)
        push!(population_evaluated_nodes, (input.alpha25, input.spin))
        result = population_evaluators.rate(input, local_table, local_runtime,
            discrepancy, lookup; projection_cache)
        result.source == :superrad_grid && (population_grid_branch_hits[] += 1)
        result
    end
    population_ymap_evaluator = (alpha, spin) -> begin
        population_ymap_calls[] += 1
        population_evaluators.ymap(alpha, spin)
    end
    population_cache = Dict{Tuple{Int,Int},A1S3.RTable}()
    population = A1H._population_evidence(population_runtime, table,
        seam_discrepancy; projection_cache=population_cache,
        rate_evaluator=population_rate_evaluator,
        ymap_evaluator=population_ymap_evaluator)
    @test hasproperty(population, :replay_evidence)
    @test !hasproperty(population, :evidence_by_mu)
    @test length(population.replay_evidence) == length(population_runtime.rows)
    @test length(population.tallies) == length(population_runtime.mu_points)
    @test !isempty(population_cache)
    @test population.projection_cache_entries == length(population_cache)
    @test population_grid_branch_hits[] > 0
    @test population_ymap_calls[] ==
          length(population_runtime.mu_points) * length(population_runtime.rows)
    @test population_guard.trips[] == 0
    @test all(mu25 -> mu25 != aq(27, 10^14)^25, population_evaluated_mu25)
    frozen_alpha25_coordinates = Set((alpha^25, spin) for (alpha, spin) in frozen_coordinates)
    @test all(coordinate -> coordinate ∉ frozen_alpha25_coordinates,
              population_evaluated_nodes)
end

@testset "CYAX-0252 A1 archive, phase and table custody helpers" begin
    a1_test_with_persistent_tempdir(CYAX252_A1_TMPDIR) do root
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

        a1_test_assert_error_category(:COMPRESSED_IDENTITY_MISMATCH, () ->
            A1H.verify_asset_bytes("synthetic", compressed,
                sha_token('0'), plain_sha, decompressor))
        @test calls[] == 0
        a1_test_assert_error_category(:PLAIN_IDENTITY_MISMATCH, () ->
            A1H.verify_asset_bytes("synthetic", compressed,
                compressed_sha, sha_token('1'), decompressor))
        @test calls[] == 1
        destination = joinpath(root, "geometry", "synthetic.cyaxt")
        verified = A1H.verify_asset_bytes("synthetic", compressed, compressed_sha,
            plain_sha, decompressor; destination)
        @test verified.plain_sha256 == plain_sha
        @test verified.bytes == plain
        a1_test_assert_error_category(:PATH_OUTSIDE_ROOT, () ->
            A1H.relative_reference(root, joinpath(dirname(root), "escape")))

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
            "--harness-sha256", A1H._sha256_file(normpath(joinpath(@__DIR__, "..",
                "scripts", "cyax252_step3", "a1_harness.jl"))),
            "--entrypoint-sha256", sha_token('0')]
        refusal_status = redirect_stderr(devnull) do
            A1H.grant1_main(refused_args; entrypoint_file,
                            recorder=refused_recorder,
                            runtime_identity_check=() -> nothing)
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

        for (grant, main) in ((:grant1, A1H.grant1_main),
                              (:grant2, A1H.grant2_main))
            run_id = string("synthetic-runtime-mismatch-", grant)
            run_root = joinpath(root, run_id)
            mismatch_recorder = A1H.begin_phase_log(run_root, String(grant), run_id; now)
            A1H.with_phase!(() -> nothing, mismatch_recorder, "launcher_start")
            A1H.with_phase!(() -> nothing, mismatch_recorder, "runtime_load")
            runtime_calls = Ref(0)
            status = redirect_stderr(devnull) do
                main(["--invalid", "synthetic"]; entrypoint_file,
                    recorder=mismatch_recorder,
                    runtime_identity_check=() -> begin
                        runtime_calls[] += 1
                        error("synthetic runtime mismatch")
                    end,
                    runtime_input_provider=(args...) ->
                        error("runtime input loader must not run"))
            end
            @test status == 2
            @test runtime_calls[] == 1
            refusal_path = joinpath(run_root, "records", "pre-entry-refusal.json")
            runtime_refusal = A1S3.parse_step3_json(read(refusal_path))
            @test runtime_refusal["reason"] == "RUNTIME_IDENTITY_MISMATCH"
            claim_path = joinpath(ledger_root, "team-evidence", "step3", "a1",
                "attempts", string(A1H.WORK_ID, "-grant-",
                    grant == :grant1 ? 1 : 2, "-", run_id, ".json"))
            @test !ispath(claim_path)
        end

        table = synthetic_a1_table()
        canonical_sha = A1S3.verify_table(table)
        serialized = A1H.table_object_bytes(table)
        object_sha = bytes2hex(SHA.sha256(serialized))
        loaded = A1H.load_verified_table(serialized, object_sha, canonical_sha)
        @test loaded.sha256 == canonical_sha
        a1_test_assert_error_category(:TABLE_OBJECT_IDENTITY_MISMATCH, () ->
            A1H.load_verified_table(serialized, sha_token('f'), canonical_sha))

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
        a1_test_assert_error_category(:PRIVATE_PATH_IN_RECORD, () ->
            A1H.write_record!(root, "private.json",
                Dict("path" => joinpath(root, "secret"))))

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
        a1_test_assert_error_category(:GRANT_EXPIRED, () ->
            A1H._validate_grant_record(grant_bytes, options, :grant1, ledger_root;
                now=() -> DateTime(2026, 12, 4)))
        @test grant["grant"] == 1
        @test grant["file_sha256s"][first(A1H.A1_BOUND_FILES)] == sha_token('c')

        grant_mutations = (
            (:GRANT_MISMATCH, record -> (record["grant"] = 2)),
            (:GRANT_SCOPE_MISMATCH, record -> (record["scope"] = A1H.GRANT2_SCOPE)),
            (:RUN_ID_MISMATCH, record -> (record["run_id"] = "synthetic-wrong-run")),
            (:INVALID_GRANT, record -> (record["attempt_limit"] = 2)),
            (:IDENTITY_MISMATCH,
                record -> (record["owner_record"]["sha256"] = sha_token('0'))))
        for (expected, mutate) in grant_mutations
            refused = deepcopy(common)
            mutate(refused)
            a1_test_assert_no_claim(expected, () -> A1H._validate_grant_record(
                A1S3._canonical_json_bytes(refused), options, :grant1, ledger_root;
                now=() -> DateTime(2026, 12, 2)))
        end

        manifest_options = Dict("--run-id" => "synthetic-grant-run")
        manifest_files = Dict{String,Any}(
            "selection_identity_zstd" => Dict("path" => "unused/selection.zst",
                "sha256" => sha_token('a'), "content_sha256" => A1S3.FROZEN_IDENTITY_SHA256),
            "superrad_fits" => Dict("path" => "unused/fits.json",
                "sha256" => A1S3.SUPERRAD_FITS_SHA256),
            "superrad_grid" => Dict("path" => "unused/grid.json",
                "sha256" => A1S3.SUPERRAD_GRID_SHA256),
            "superrad_source" => Dict("path" => "unused/rel_sca_cloud.py",
                "sha256" => sha_token('0')))
        manifest = Dict("schema" => A1H.INPUT_MANIFEST_SCHEMA,
            "work_id" => A1H.WORK_ID, "grant" => 1,
            "run_id" => "synthetic-grant-run", "files" => manifest_files)
        a1_test_assert_no_claim(:IDENTITY_MISMATCH, () -> A1H._validate_input_manifest(
            A1S3._canonical_json_bytes(manifest), manifest_options, :grant1, ledger_root))
        legacy_manifest = deepcopy(manifest)
        delete!(legacy_manifest["files"], "superrad_source")
        a1_test_assert_no_claim(:INVALID_INPUT_MANIFEST, () -> A1H._validate_input_manifest(
            A1S3._canonical_json_bytes(legacy_manifest), manifest_options,
            :grant1, ledger_root))

        wrong_source = Dict("commit" => repeat("f", 40), "tree" => repeat("b", 40))
        a1_test_assert_no_claim(:REPOSITORY_IDENTITY_MISMATCH, () -> A1H._verify_source_tree(
            normpath(joinpath(@__DIR__, "..")), wrong_source))

        bad_custody_path = joinpath(root, "invalid-custody.json")
        write(bad_custody_path, "{}")
        custody_options = Dict{String,String}(
            "--grant1-custody" => bad_custody_path,
            "--grant1-custody-sha256" => A1H._sha256_file(bad_custody_path),
            "--table-object-sha256" => sha_token('1'),
            "--table-canonical-sha256" => sha_token('2'),
            "--build-record-sha256" => sha_token('3'))
        a1_test_assert_no_claim(:INVALID_RECORD, () -> A1H._verify_grant1_custody(
            custody_options, Dict{String,Any}()))

        build_table = synthetic_a1_table()
        build_recipe = A1H._r_table_recipe()
        build_identities = Dict{String,String}(key => sha_token('a')
            for key in A1H.A1_IDENTITY_FIELDS)
        build_identities["recipe"] = bytes2hex(SHA.sha256(
            A1S3._canonical_json_bytes(build_recipe)))
        build_record = Dict{String,Any}(
            "table_canonical_sha256" => build_table.sha256,
            "identities" => build_identities, "recipe" => build_recipe,
            "node_list_content_sha256" => build_table.node_list.content_sha256,
            "node_list_compressed_sha256" => build_table.node_list.compressed_sha256,
            "node_list_canonical_sha256" => build_table.node_list.canonical_sha256)
        build_custody = Dict{String,Any}("identity_sha256s" => build_identities)
        build_options = Dict("--table-canonical-sha256" => build_table.sha256)
        changed_build = deepcopy(build_record)
        changed_build["node_list_content_sha256"] = sha_token('f')
        a1_test_assert_no_claim(:NODE_LIST_IDENTITY_MISMATCH, () -> nothing;
            prepare=verified -> A1H._verify_grant1_build_record(
                changed_build, build_custody, build_options, build_table))

        bad_zstd_path = joinpath(root, "invalid-zstd.zst")
        write(bad_zstd_path, UInt8[0x01, 0x02, 0x03])
        bad_zstd = (path=bad_zstd_path, sha256=sha_token('0'),
                    content_sha256=sha_token('1'))
        a1_test_assert_no_claim(:IDENTITY_MISMATCH, () -> nothing;
            prepare=verified -> A1H._materialize_verified_zstd(
                bad_zstd, root, "preflight/invalid.cyaxt", "synthetic zstd"))
        bad_input_context = (manifest=(files=Dict{String,Any}(
            "selection_identity_zstd" => (path=bad_zstd_path,
                sha256=sha_token('0'), relative_path="selection/identity.zst")),),
            preflight=(compressed=Dict{String,Any}(),))
        a1_test_assert_no_claim(:IDENTITY_MISMATCH, () -> nothing;
            prepare=verified -> A1H._load_runtime_inputs(
                bad_input_context, root, :grant1))

        claim_context = (; ledger_root, grant, options)
        claimed_context = A1H._claim_attempt!(claim_context, :grant1)
        @test claimed_context.attempt_claim.relative_path ==
              string("team-evidence/step3/a1/attempts/", A1H.WORK_ID,
                     "-grant-1-synthetic-grant-run.json")
        a1_test_assert_error_category(:OUTPUT_EXISTS, () ->
            A1H._claim_attempt!(claim_context, :grant1))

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
        a1_test_assert_error_category(:PLAIN_IDENTITY_MISMATCH, () ->
            A1H._verify_before_claim(
            () -> A1H._verify_geometry_asset(:wr, preentry_ledger,
                preentry_scratch, geometry_asset;
                decompress=bytes -> (bytes == geometry_archive ? geometry_plain : UInt8[])),
            verified -> (claim_calls[] += 1; A1H._claim_attempt!(preentry_context, :grant1));
            runtime_identity_check=() -> nothing))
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
        a1_test_assert_error_category(:INVALID_GRANT, () ->
            A1H._validate_grant_record(
                A1S3._canonical_json_bytes(extra_field), options, :grant1, ledger_root))
    end
end

@testset "CYAX-0252 A1 launchers prepare and claim before running" begin
    a1_test_with_persistent_tempdir(CYAX252_A1_TMPDIR) do root
        runtime_sentinel = (identity="synthetic-runtime-inputs",)
        entrypoint_file = normpath(joinpath(@__DIR__, "cyax252_a1_harness.jl"))
        for grant in (:grant1, :grant2)
            run_id = string("synthetic-main-", grant)
            ledger_root = joinpath(root, string(run_id, "-ledger"))
            scratch_root = joinpath(root, string(run_id, "-scratch"))
            output_root = joinpath(root, string(run_id, "-output"))
            mkpath(ledger_root)
            mkpath(scratch_root)
            recorder = A1H.begin_phase_log(output_root, String(grant), run_id)
            A1H.with_phase!(() -> nothing, recorder, "launcher_start")
            A1H.with_phase!(() -> nothing, recorder, "runtime_load")
            args = a1_test_main_args(grant, run_id, ledger_root, scratch_root, output_root)
            flow_events = Symbol[]
            verified_context_provider = (options, observed_grant) -> begin
                push!(flow_events, :verify)
                @test observed_grant == grant
                a1_test_main_verified_context(options, grant, ledger_root,
                    scratch_root, output_root)
            end
            provider_calls = Ref(0)
            runner_calls = Ref(0)
            runtime_input_provider = (context, scratch, observed_grant) -> begin
                push!(flow_events, :prepare)
                provider_calls[] += 1
                @test isdir(scratch)
                @test observed_grant == grant
                runtime_sentinel
            end
            post_claim_runner = (context, observed_grant) -> begin
                push!(flow_events, :post_claim)
                runner_calls[] += 1
                @test observed_grant == grant
                @test context.runtime_inputs === runtime_sentinel
                @test context.runtime_identity["schema"] ==
                      "cyax-0252-a1-runtime-identity-v1"
                @test context.attempt_claim.relative_path == string(
                    "team-evidence/step3/a1/attempts/", A1H.WORK_ID,
                    "-grant-", grant == :grant1 ? 1 : 2, "-", run_id, ".json")
                @test isfile(A1H._safe_join(ledger_root,
                    context.attempt_claim.relative_path))
                return 0
            end
            status = A1H._main(grant, args; entrypoint_file, recorder,
                runtime_identity_check=() -> nothing,
                runtime_input_provider, verified_context_provider, post_claim_runner)
            @test status == 0
            @test provider_calls[] == 1
            @test runner_calls[] == 1
            @test flow_events == [:verify, :prepare, :post_claim]
        end

        grant = :grant1
        run_id = "synthetic-main-provider-refusal"
        ledger_root = joinpath(root, "provider-refusal-ledger")
        scratch_root = joinpath(root, "provider-refusal-scratch")
        output_root = joinpath(root, "provider-refusal-output")
        mkpath(ledger_root)
        mkpath(scratch_root)
        recorder = A1H.begin_phase_log(output_root, String(grant), run_id)
        A1H.with_phase!(() -> nothing, recorder, "launcher_start")
        A1H.with_phase!(() -> nothing, recorder, "runtime_load")
        args = a1_test_main_args(grant, run_id, ledger_root, scratch_root, output_root)
        refusal_flow = Symbol[]
        verified_context_provider = (options, observed_grant) ->
            (push!(refusal_flow, :verify);
             a1_test_main_verified_context(options, grant, ledger_root,
                scratch_root, output_root))
        status = redirect_stderr(devnull) do
            A1H._main(grant, args; entrypoint_file, recorder,
                runtime_identity_check=() -> nothing,
                runtime_input_provider=(context, scratch, observed_grant) -> begin
                    push!(refusal_flow, :prepare)
                    error("synthetic runtime input provider failure")
                end,
                verified_context_provider,
                post_claim_runner=(context, observed_grant) ->
                    error("post-claim runner must not run after provider failure"))
        end
        @test status == 2
        refusal = A1S3.parse_step3_json(read(joinpath(output_root,
            "records", "pre-entry-refusal.json")))
        @test refusal["reason"] == "PRE_ENTRY_REFUSED"
        @test refusal_flow == [:verify, :prepare]
        claim_path = joinpath(ledger_root, "team-evidence", "step3", "a1",
            "attempts", string(A1H.WORK_ID, "-grant-1-", run_id, ".json"))
        @test !ispath(claim_path)
        @test !isfile(joinpath(output_root, "records", "grant1-pre-entry.json"))
    end
end

function synthetic_a1_end_to_end_inputs()
    rows = A1S3.WP.SampleRow[]
    for row_id in 1:1838
        source_id = row_id <= 1822 ? row_id : row_id - 1822
        mass = aq(10000 + source_id - 1, 10000)
        spin = aq(source_id, 2000)
        push!(rows, A1S3.WP.SampleRow(row_id, mass, spin))
    end
    mu_points = A1S3.WP.build_mu_points(rows)
    @assert length(mu_points) == 111
    mu_keys = A1S3.MuKey[A1S3.MuKey(point.mu25_ev25, point.origins, index)
        for (index, point) in enumerate(mu_points)]
    mu_key_list = A1S3.FrozenMuKeyList(mu_keys, sha_token('d'),
        "synthetic-mu-key-list")
    replay_mu = aq(27, 10^14)
    replay_key = A1S3.mu_key_for(mu_key_list, replay_mu^25)
    replay_point = only(filter(point -> point.mu_ev == replay_mu, mu_points))

    nodes = A1S3.TensorNode[A1S3.TensorNode("synthetic-e2e-node-$index", alpha, spin)
        for (index, (alpha, spin)) in enumerate(
            [(alpha, spin) for alpha in A1H.A1_NODE_ALPHAS for spin in A1H.A1_SPINS])]
    node_list = A1S3.synthetic_node_list(nodes)
    r_table_grid = A1S3.GridSpec(A1H.A1_NODE_ALPHAS, A1H.A1_SPINS,
        length(nodes), node_list.content_sha256)
    heldouts = [(id="synthetic-e2e-heldout-$index", alpha=alpha, spin=spin)
        for (index, (alpha, spin)) in enumerate(
            [(alpha, spin) for alpha in A1H.A1_HELDOUT_ALPHAS
                            for spin in A1H.A1_MIDPOINT_SPINS])]
    grid, triangulations, fits = synthetic_a1_superrad()
    empty_w_index = A1S3.FrozenWBindingIndex(
        Dict{Tuple{A1BR,Int},A1S3.WBinding}(),
        A1S3.FROZEN_W_IDENTITIES.run_record_content_sha256,
        A1S3.FROZEN_W_IDENTITIES.results_content_sha256,
        A1S3.FROZEN_W_IDENTITIES.run_record_compressed_sha256,
        A1S3.FROZEN_W_IDENTITIES.results_compressed_sha256, 0)
    return (
        rows, mu_points, mu_keys=mu_key_list, replay_mu, replay_key, replay_point,
        node_list, r_table_grid, heldouts, grid, triangulations, fits,
        superrad_source_bytes=UInt8[0x53, 0x79, 0x6e, 0x74, 0x68, 0x65, 0x74, 0x69, 0x63],
        w_index=empty_w_index,
        fit_identity=(relative_path="synthetic-fit", source_sha256=sha_token('1'),
                      coefficients_sha256=sha_token('2')),
        grid_identity=(relative_path="synthetic-grid", source_sha256=sha_token('3'),
                       ordered_data_sha256=sha_token('4')),
        geometry=Dict("wr" => Dict("relative_path" => "synthetic-wr",
                                   "compressed_sha256" => sha_token('5'),
                                   "plain_sha256" => sha_token('6')),
                      "wi" => Dict("relative_path" => "synthetic-wi",
                                   "compressed_sha256" => sha_token('7'),
                                   "plain_sha256" => sha_token('8'))),
        identity=Dict("source" => "synthetic", "content_sha256" => sha_token('9')),
        census_root_value_sentinel=A1_TEST_ROOT_VALUE_SENTINEL,
        identities=Dict("sample_sha256" => sha_token('a'),
            "sample_row_count" => 1838, "mu_key_sha256" => sha_token('b'),
            "w_run_record_content_sha256" => sha_token('c'),
            "w_results_content_sha256" => sha_token('d')))
end

function synthetic_a1_grant_source()
    file_sha256s = Dict{String,String}(path => sha_token('c')
        for path in A1H.A1_BOUND_FILES)
    source = (commit=repeat("a", 40), tree=repeat("b", 40), file_sha256s)
    return source, A1H._computed_code_identities(source)
end

function synthetic_a1_enter_run(context, grant::Symbol)
    A1H.with_phase!(() -> nothing, context.recorder, "launcher_start")
    A1H.with_phase!(() -> nothing, context.recorder, "runtime_load")
    claimed = Ref{Any}(nothing)
    A1H.with_phase!(() -> begin
        A1H.write_record!(context.output_root,
            string("records/", grant, "-pre-entry.json"),
            A1H._preentry_record(context, grant))
        claimed[] = A1H._verify_before_claim(() -> context,
            verified -> A1H._claim_attempt!(verified, grant);
            runtime_identity_check=() -> nothing)
        nothing
    end, context.recorder, "pre_entry_checks")
    return merge(context, (attempt_claim=claimed[].attempt_claim,))
end

function synthetic_a1_context(root, runtime_inputs, grant::Symbol, run_id::String)
    ledger_root = joinpath(root, string("fake-ledger-", run_id))
    scratch_root = joinpath(root, string("fake-scratch-", run_id))
    output_root = joinpath(root, string("fake-output-", run_id))
    mkpath(ledger_root)
    mkpath(scratch_root)
    clock = Ref(DateTime(2026, 12, 3, 0, 0, 0))
    now = () -> begin
        clock[] += Second(1)
        Dates.format(clock[], dateformat"yyyy-mm-ddTHH:MM:SS") * "Z"
    end
    recorder = A1H.begin_phase_log(output_root, String(grant), run_id; now)
    source, code_identity = synthetic_a1_grant_source()
    candidate_sha = sha_token('d')
    review_sha = sha_token('e')
    grant_record = Dict{String,Any}(
        "run_id" => run_id,
        "scope" => grant == :grant1 ? A1H.GRANT1_SCOPE : A1H.GRANT2_SCOPE,
        "candidate_sha256" => candidate_sha,
        "review_sha256" => review_sha)
    options = Dict{String,String}(
        "--grant-sha256" => sha_token('a'),
        "--candidate-sha256" => candidate_sha,
        "--review-sha256" => review_sha,
        "--input-manifest-sha256" => sha_token('f'))
    context = (
        recorder, output_root, ledger_root, source, code_identity,
        grant=grant_record, options,
        preflight=(run_scratch_root=scratch_root,))
    return synthetic_a1_enter_run(context, grant)
end

function synthetic_a1_grant2_context(root, runtime_inputs, grant1, run_id::String)
    context = synthetic_a1_context(root, runtime_inputs, :grant2, run_id)
    custody_path = joinpath(grant1.output_root, "records", "grant1-custody.json")
    custody_bytes = read(custody_path)
    custody = A1S3.parse_step3_json(custody_bytes)
    custody_sha = bytes2hex(SHA.sha256(custody_bytes))
    build_path = joinpath(grant1.output_root, "records", "grant1-build.json")
    build_bytes = read(build_path)
    build_record = A1S3.parse_step3_json(build_bytes)
    build_sha = bytes2hex(SHA.sha256(build_bytes))
    object_path = joinpath(grant1.output_root, "objects", "grant1-r-table.c2")
    canonical_sha = custody["table_canonical_sha256"]
    object_sha = custody["table_object_sha256"]
    table_bytes = read(object_path)
    table = A1H.load_verified_table(table_bytes, object_sha, canonical_sha)
    options = merge(context.options, Dict(
        "--grant1-custody" => custody_path,
        "--grant1-custody-sha256" => custody_sha,
        "--build-record-sha256" => build_sha,
        "--table-object" => object_path,
        "--table-object-sha256" => object_sha,
        "--table-canonical-sha256" => canonical_sha))
    grant_record = merge(context.grant, Dict{String,Any}(
        "grant1_table_canonical_sha256" => canonical_sha))
    base = merge(context, (options, grant=grant_record, custody, build_record, table))
    qualification = A1H._load_grant1_qualification(base)
    return merge(base, (grant1_qualification=qualification,))
end

function synthetic_a1_kernel_evaluator(node, job, context)
    factor = BigInt(1) + BigInt(job.depth)//BigInt(10)^9
    omega_r = context.mu_eV / 2
    growth = context.mu_eV * node.alpha^8 * node.spin / 48 * factor
    return A1S3.KernelObservation(:ROOT_QUALIFIED, omega_r, growth;
        diagnostics=(synthetic_end_to_end=true, precision=job.precision,
                     bits=job.bits, depth=job.depth))
end

function synthetic_a1_record_text(root)
    texts = String[]
    for (directory, _, files) in walkdir(root), file in files
        (endswith(file, ".json") || endswith(file, ".jsonl")) || continue
        path = joinpath(directory, file)
        text = read(path, String)
        push!(texts, text)
        @test !occursin(A1_TEST_ROOT_VALUE_SENTINEL, text)
        @test !synthetic_a1_contains_private_identity(text, A1_TEST_PRIVATE_IDENTITIES)
        for line in split(text, '\n'; keepempty=false)
            parsed = A1S3.parse_step3_json(Vector{UInt8}(codeunits(line)))
            A1H._assert_path_free(parsed)
            @test !synthetic_a1_private_identity_key(parsed)
        end
    end
    return join(texts, "\n")
end

function synthetic_a1_private_identity_key(value)
    if value isa AbstractDict
        for (key, child) in value
            lowercase(String(key)) in ("hostname", "username", "user", "host") &&
                return true
            synthetic_a1_private_identity_key(child) && return true
        end
    elseif value isa AbstractVector || value isa Tuple
        any(synthetic_a1_private_identity_key, value) && return true
    end
    return false
end

function synthetic_a1_stubs(table, runtime_inputs)
    node_rates = Dict((row.node.alpha, row.node.spin) =>
        A1H._table_low_rate(table, row.node.alpha, row.node.spin,
                            A1S3.PREREGISTERED_NODE_MASS_MSUN)
        for row in table.rows)
    one = Nemo.ArbField(402)(1)
    rate_calls = Ref(0)
    kernel_calls = Ref(0)
    nlo_calls = Ref(0)
    fit_calls = Ref(0)
    grid_reference_calls = Ref(0)
    ymap_calls = Ref(0)
    kernel_evaluator = (node, job, context) -> begin
        kernel_calls[] += 1
        synthetic_a1_kernel_evaluator(node, job, context)
    end
    nlo_evaluator = (node, mass) -> begin
        nlo_calls[] += 1
        A1H._table_low_rate(table, node.alpha, node.spin, mass)
    end
    fit_evaluator = (alpha, spin, r_g, fits) -> begin
        fit_calls[] += 1
        get(node_rates, (alpha, spin), 1.0)
    end
    rate_evaluator = (input, local_table, local_runtime, discrepancy, lookup;
                      projection_cache) -> begin
        rate_calls[] += 1
        if isempty(input.mu_origins)
            table_w = A1H._table_low_rate(local_table, input.alpha, input.spin,
                A1S3.PREREGISTERED_NODE_MASS_MSUN; projection_cache)
            factor = BigInt(1) + BigInt(A1S3.KERNEL_JOBS[4].depth)//BigInt(10)^9
            base_w = isnothing(table_w) ?
                input.mu_eV * input.alpha^8 * input.spin / 48 * factor : table_w
            w = base_w * aq(1001, 1000)
        else
            w = one
        end
        compatible = input.mu25_eV25 == runtime_inputs.replay_key.mu25_eV25 &&
                     input.row_id <= 47
        threshold = input.threshold_gamma_eV
        gamma_low = compatible ? threshold / 2 : threshold * 2
        gamma_high = compatible ? threshold / 2 : threshold * 2
        A1S3.RateResult(:finite, :superrad_grid, w,
            gamma_low, gamma_high, input.mu_eV / 2, zero(one), nothing,
            false, :synthetic_end_to_end)
    end
    grid_reference = (alpha, spin, r_g, inputs) -> begin
        grid_reference_calls[] += 1
        low = A1H._table_low_rate(table, alpha, spin,
            A1S3.PREREGISTERED_NODE_MASS_MSUN)
        (; status=:FINITE, w_eV=low * Nemo.QQ(aq(201, 200)),
           detail=:synthetic_end_to_end)
    end
    ymap_evaluator = (alpha, spin) -> begin
        ymap_calls[] += 1
        (y=0.5,)
    end
    return (; kernel_evaluator, nlo_evaluator, fit_evaluator, rate_evaluator,
            grid_reference, rate_calls, kernel_calls, nlo_calls, fit_calls,
            grid_reference_calls, ymap_evaluator, ymap_calls)
end

@testset "CYAX-0252 A1 preverified interpolation equivalence and allocation" begin
    table = synthetic_full_a1_table()
    alpha, spin = aq(3, 100), aq(4, 5)
    row_map = A1S3._node_row_map(table)
    checked_interp = A1S3.interpolate_r(table, alpha, spin)
    fast_interp = A1S3.interpolate_r_preverified(table, alpha, spin, row_map)
    interp_record(value) = A1H._json_safe((r=value.r, margin=value.margin,
                                            vertices=value.vertices))
    @test A1S3._canonical_json_bytes(interp_record(checked_interp)) ==
          A1S3._canonical_json_bytes(interp_record(fast_interp))

    cache = Dict{Tuple{Int,Int},A1S3.RTable}()
    projected = A1H._interpolation_projection(table, alpha, spin, cache)
    checked_projection = A1S3.interpolate_r(projected, alpha, spin)
    fast_projection = A1H._interpolate_r(table, alpha, spin; projection_cache=cache)
    @test A1S3._canonical_json_bytes(interp_record(checked_projection)) ==
          A1S3._canonical_json_bytes(interp_record(fast_projection))

    field = Nemo.ArbField(402)
    mu = field(Nemo.QQ(aq(1, 100)))
    input = A1S3.RateInput(alpha, spin, mu, aq(1, 100)^25, 7,
        field(Nemo.QQ(aq(1, 2))), field(Nemo.QQ(aq(1, 10000))))
    @test input.alpha25 < A1S3.GRID_SWITCH^25
    seam = field(Nemo.QQ(aq(1, 1000)))
    common = (; superrad_grid=(input -> error("unused synthetic grid branch")),
        low_real_frequency=(input -> input.mu_eV),
        w_lookup=((key, row) -> error("unused synthetic w lookup")),
        seam_discrepancy=seam)
    checked_rate = A1S3.production_rate(input, table; common...)
    fast_rate = A1S3.production_rate_preverified(input, table, row_map; common...)
    @test A1S3._canonical_json_bytes(Dict(String(name) => A1H._json_safe(
        getfield(checked_rate, name)) for name in fieldnames(typeof(checked_rate)))) ==
          A1S3._canonical_json_bytes(Dict(String(name) => A1H._json_safe(
        getfield(fast_rate, name)) for name in fieldnames(typeof(fast_rate))))

    rate_record(rate) = Dict(String(name) => A1H._json_safe(getfield(rate, name))
                             for name in fieldnames(typeof(rate)))
    check_record(rate) = A1H._check_record(A1H._check_result("A1-2", :PASS;
                                                              rate=rate_record(rate)))
    @test A1S3._canonical_json_bytes(check_record(checked_rate)) ==
          A1S3._canonical_json_bytes(check_record(fast_rate))
    row = (mass_msun=aq(1), spin, row_id=7)
    ymap = (alpha, spin) -> (y=0.5,)
    checked_evidence = A1H._rate_row_evidence(row, input, checked_rate;
                                              ymap_evaluator=ymap)
    fast_evidence = A1H._rate_row_evidence(row, input, fast_rate;
                                           ymap_evaluator=ymap)
    checked_tally = A1S3.tally_rows([checked_evidence])
    fast_tally = A1S3.tally_rows([fast_evidence])
    tally_point = (mu25_ev25=input.mu25_eV25,)
    @test A1S3._canonical_json_bytes(A1H._tally_record(checked_tally, 1, tally_point)) ==
          A1S3._canonical_json_bytes(A1H._tally_record(fast_tally, 1, tally_point))

    A1S3.interpolate_r_preverified(table, alpha, spin, row_map)
    GC.gc()
    allocation_bytes = @allocated A1S3.interpolate_r_preverified(table, alpha, spin, row_map)
    @test allocation_bytes <= 16 * 1024
    println("A-I53 interpolate_r_preverified allocation_bytes=", allocation_bytes)
end

@testset "CYAX-0252 A1 mutations fail before check records" begin
    a1_test_with_persistent_tempdir(CYAX252_A1_TMPDIR) do root
        function assert_boundary_failure(label, mutate, verify, expected)
            output_root = joinpath(root, label)
            recorder = A1H.begin_phase_log(output_root, "grant2", string("synthetic-", label))
            failure = try
                A1H._check_with_phase!(recorder, output_root, "A1-1",
                    () -> (mutate(); A1H._check_result("A1-1", :PASS));
                    before_record=verify)
                nothing
            catch err
                err
            end
            @test failure isa A1S3.Step3Error
            @test failure isa A1S3.Step3Error && failure.category == expected
            @test !isfile(joinpath(output_root, "checks", "A1-1.json"))
        end

        table = synthetic_a1_table()
        assert_boundary_failure("table-mutation",
            () -> (table.bytes[1] ⊻= 0x01), () -> A1S3.verify_table(table),
            :TABLE_CONTENT_CHANGED)

        projection_table = synthetic_a1_table()
        projection_cache = Dict{Tuple{Int,Int},A1S3.RTable}()
        A1H._interpolation_projection(projection_table, aq(3, 20), aq(11, 20),
                                      projection_cache)
        projection = only(values(projection_cache))
        assert_boundary_failure("projection-mutation",
            () -> (projection.bytes[1] ⊻= 0x01),
            () -> foreach(A1S3.verify_table, values(projection_cache)),
            :TABLE_CONTENT_CHANGED)

        grid, triangulations, _ = synthetic_a1_superrad()
        assert_boundary_failure("grid-mutation",
            () -> (grid.wr[1] += 1.0),
            () -> A1H._verify_superrad_grid_bindings(grid, triangulations),
            :SUPERRAD_DATA_MUTATED)
    end
end

@testset "CYAX-0252 A1 synthetic end-to-end grant orchestration" begin
    runtime_inputs = synthetic_a1_end_to_end_inputs()
    synthetic_build_mu25_values = Set(point.mu25_ev25 for point in runtime_inputs.mu_points)
    @test length(synthetic_build_mu25_values) == 111
    @test length(runtime_inputs.rows) == 1838
    @test runtime_inputs.grid.shape == (320, 320)
    @test length(runtime_inputs.grid.wr) == 320 * 320
    @test length(runtime_inputs.grid.wi) == 320 * 320
    @test runtime_inputs.replay_key.mu25_eV25 in synthetic_build_mu25_values
    @test runtime_inputs.census_root_value_sentinel == A1_TEST_ROOT_VALUE_SENTINEL

    synthetic_rows = runtime_inputs.rows
    unique_rows = A1H._unique_census_rows(synthetic_rows)
    @test length(unique_rows) == 1822
    @test allunique([(row.mass_msun, row.spin) for row in unique_rows])
    a1_test_assert_error_category(:CENSUS_TUPLE_COUNT_MISMATCH, () ->
        A1H._unique_census_rows(synthetic_rows[1:1821]))

    a1_test_with_persistent_tempdir(CYAX252_A1_TMPDIR) do root
        mkpath(joinpath(root, "fake-ledger-grant1"))
        grant1_context = synthetic_a1_context(root, runtime_inputs, :grant1,
                                               "synthetic-a-i23-grant1")
        calls1 = synthetic_a1_stubs(synthetic_a1_table(), runtime_inputs)
        GC.gc()
        grant1_started_ns = time_ns()
        grant1_status = A1H._run_grant1!(grant1_context;
            kernel_evaluator=calls1.kernel_evaluator,
            runtime_input_provider=(context, scratch, grant) -> runtime_inputs,
            r_table_grid=runtime_inputs.r_table_grid)
        grant1_elapsed_ns = time_ns() - grant1_started_ns
        GC.gc()
        grant1_peak_rss_bytes = Sys.maxrss()
        grant1_live_heap_bytes = Base.gc_live_bytes()
        (!A1_TEST_ENFORCE_RSS_GUARD || grant1_peak_rss_bytes <= A1_TEST_RSS_GUARD_BYTES) ||
            error("synthetic Grant 1 rehearsal tripped the 4 GB RSS guard")
        a1_test_record_metric!(Dict("stage" => "grant1_build_and_qualification",
            "wall_time_ns" => grant1_elapsed_ns,
            "peak_rss_bytes" => grant1_peak_rss_bytes,
            "post_gc_live_heap_bytes" => grant1_live_heap_bytes,
            "rss_guard_bytes" => A1_TEST_RSS_GUARD_BYTES,
            "node_count" => 77, "fixture_count" => 100))
        @test grant1_status == 0
        @test !A1_TEST_ENFORCE_RSS_GUARD ||
              grant1_peak_rss_bytes <= A1_TEST_RSS_GUARD_BYTES
        @test calls1.kernel_calls[] == 4 * (77 + 100)
        @test isfile(joinpath(grant1_context.ledger_root,
            "team-evidence", "step3", "a1", "attempts",
            string(A1H.WORK_ID, "-grant-1-synthetic-a-i23-grant1.json")))
        @test [event["phase"] for event in grant1_context.recorder.events] ==
              [phase for phase in A1H.GRANT1_PHASES for _ in 1:2]
        @test issorted([event["timestamp_utc"] for event in grant1_context.recorder.events])
        @test [event["sequence"] for event in grant1_context.recorder.events] ==
              collect(1:length(grant1_context.recorder.events))
        grant1_exit = A1S3.parse_step3_json(read(joinpath(grant1_context.output_root,
            "records", "grant1-exit.json")))
        @test grant1_exit["exit_status"] == 0
        grant1_text = synthetic_a1_record_text(grant1_context.output_root)
        @test !occursin(root, grant1_text)
        @test !occursin("census_root_value", grant1_text)
        @test !occursin(A1_TEST_ROOT_VALUE_SENTINEL, grant1_text)
        grant1_ledger_text = synthetic_a1_record_text(grant1_context.ledger_root)
        @test !occursin(root, grant1_ledger_text)

        custody_path = joinpath(grant1_context.output_root, "records", "grant1-custody.json")
        custody = A1S3.parse_step3_json(read(custody_path))
        build_path = joinpath(grant1_context.output_root, "records", "grant1-build.json")
        build_record = A1S3.parse_step3_json(read(build_path))
        grant1 = (output_root=grant1_context.output_root, custody, build_record)
        table_path = joinpath(grant1_context.output_root,
            "objects", "grant1-r-table.c2")
        table = A1H.load_verified_table(read(table_path),
            custody["table_object_sha256"], custody["table_canonical_sha256"])

        if A1_TEST_ENFORCE_RSS_GUARD
            runtime_inputs = merge(runtime_inputs,
                (w_index=synthetic_a1_w_index(runtime_inputs),))
            @test length(runtime_inputs.w_index.entries) == 57_500
        else
            @test isempty(runtime_inputs.w_index.entries)
        end
        stubs = synthetic_a1_stubs(table, runtime_inputs)
        provider = (context, scratch, grant) -> begin
            @test isdir(scratch)
            @test grant in (:grant1, :grant2)
            runtime_inputs
        end
        grid_reference_pass = stubs.grid_reference

        runtime_mismatch_observation = A1S3.KernelObservation(
            :REFERENCE_LIMITED, nothing, nothing;
            diagnostics=(kernel_status=:RUNTIME_IDENTITY_MISMATCH,
                         synthetic_runtime_mismatch=true))
        nonruntime_limited_observation = A1S3.KernelObservation(
            :REFERENCE_LIMITED, nothing, nothing;
            diagnostics=(kernel_status=:NONFINITE, synthetic_nonruntime_limit=true))
        nonruntime_limited_result = A1H._direct_kernel(first(table.node_list.nodes),
            A1S3.PREREGISTERED_NODE_MASS_MSUN;
            kernel_evaluator=(node, job, kernel_context) -> nonruntime_limited_observation)
        @test nonruntime_limited_result.status == :REFERENCE_LIMITED
        a1_test_assert_error_category(:RUNTIME_IDENTITY_MISMATCH, () ->
            A1H._direct_kernel(first(table.node_list.nodes),
                A1S3.PREREGISTERED_NODE_MASS_MSUN;
                kernel_evaluator=(node, job, kernel_context) ->
                    runtime_mismatch_observation))
        mismatch_context = synthetic_a1_context(root, runtime_inputs, :grant1,
            "synthetic-a-i27-grant1-kernel-runtime-mismatch")
        mismatch_error = try
            A1H._run_grant1!(mismatch_context;
                kernel_evaluator=(node, job, kernel_context) -> runtime_mismatch_observation,
                runtime_input_provider=provider,
                r_table_grid=runtime_inputs.r_table_grid)
            nothing
        catch err
            err
        end
        @test mismatch_error isa A1H.A1Error
        @test mismatch_error isa A1H.A1Error &&
              mismatch_error.category == :RUNTIME_IDENTITY_MISMATCH
        mismatch_exit = A1S3.parse_step3_json(read(joinpath(mismatch_context.output_root,
            "records", "grant1-exit.json")))
        @test mismatch_exit["exit_status"] == 1
        @test mismatch_exit["reason"] == "RUNTIME_IDENTITY_MISMATCH"
        @test !isfile(joinpath(mismatch_context.output_root,
            "records", "grant1-build.json"))

        technical_context = synthetic_a1_context(root, runtime_inputs, :grant1,
            "synthetic-a-i28-grant1-nonruntime-technical-exit")
        technical_failure = A1H.A1Error(:SYNTHETIC_TECHNICAL_FAILURE,
            "synthetic evaluator failure")
        observed_technical_failure = try
            A1H._run_grant1!(technical_context;
                kernel_evaluator=(node, job, kernel_context) -> throw(technical_failure),
                runtime_input_provider=provider,
                r_table_grid=runtime_inputs.r_table_grid)
            nothing
        catch err
            err
        end
        @test observed_technical_failure === technical_failure
        technical_exit = A1S3.parse_step3_json(read(joinpath(
            technical_context.output_root, "records", "grant1-exit.json")))
        @test technical_exit["exit_status"] == 1
        @test technical_exit["reason"] == "SYNTHETIC_TECHNICAL_FAILURE"
        @test !isfile(joinpath(technical_context.output_root,
            "records", "grant1-build.json"))

        # A1-3 reference-limited paths remain failures, with explicit evidence.
        first_seam = first(A1H.frozen_a1_memberships(runtime_inputs.node_list.nodes,
            runtime_inputs.heldouts;
            presence_by_coordinate=Dict((node.alpha, node.spin) => :present
                for node in runtime_inputs.node_list.nodes)).pr1_seams)
        limited_fixtures = copy(A1H._load_grant1_qualification(
            synthetic_a1_grant2_context(root, runtime_inputs, grant1,
                                        "synthetic-a-i23-a1-3-limited")).fixtures)
        original_fixture = limited_fixtures[(first_seam.alpha, first_seam.spin)]
        limited_fixtures[(first_seam.alpha, first_seam.spin)] = A1S3.NodeBuildResult(
            original_fixture.node, original_fixture.mass_msun, original_fixture.mu_eV,
            original_fixture.threshold_eV, :REFERENCE_LIMITED, original_fixture.jobs,
            original_fixture.pairs, nothing, original_fixture.margin,
            :SYNTHETIC_REFERENCE_LIMITED)
        seam_rows_limited = A1H._seam_comparisons(table, runtime_inputs,
            limited_fixtures; grid_reference=grid_reference_pass)
        seam_check_limited = A1H.a1_check_3(seam_rows_limited)
        @test seam_check_limited.status == :FAIL
        @test any(row -> row.status == :reference_limited, seam_rows_limited)

        heldout_fixtures = copy(A1H._load_grant1_qualification(
            synthetic_a1_grant2_context(root, runtime_inputs, grant1,
                                        "synthetic-a-i23-a1-8-limited")).fixtures)
        first_heldout = first(runtime_inputs.heldouts)
        original_fixture = heldout_fixtures[(first_heldout.alpha, first_heldout.spin)]
        heldout_fixtures[(first_heldout.alpha, first_heldout.spin)] = A1S3.NodeBuildResult(
            original_fixture.node, original_fixture.mass_msun, original_fixture.mu_eV,
            original_fixture.threshold_eV, :REFERENCE_LIMITED, original_fixture.jobs,
            original_fixture.pairs, nothing, original_fixture.margin,
            :SYNTHETIC_REFERENCE_LIMITED)
        heldout_rows_limited = A1H._heldout_comparisons(table, runtime_inputs,
            heldout_fixtures)
        heldout_check_limited = A1H.a1_check_8(heldout_rows_limited;
            node_coordinates=Set((node.alpha, node.spin) for node in table.node_list.nodes))
        @test heldout_check_limited.status == :FAIL
        @test heldout_check_limited.details["unavailable"] == 1
        @test count(row -> row.status == :reference_limited, heldout_rows_limited) == 1

        # Grant 2 PASS: reads exactly the Grant 1 custody artifacts back from disk.
        pass_context = synthetic_a1_grant2_context(root, runtime_inputs, grant1,
                                                    "synthetic-a-i23-grant2-pass")
        pass_stubs = synthetic_a1_stubs(pass_context.table, runtime_inputs)
        grant2_metrics = NamedTuple[]
        check_metric_hook = A1_TEST_ENFORCE_RSS_GUARD ?
          ((id, elapsed_ns, peak_rss_bytes, post_gc_heap_bytes) -> begin
            (!A1_TEST_ENFORCE_RSS_GUARD || peak_rss_bytes <= A1_TEST_RSS_GUARD_BYTES) ||
                error("synthetic Grant 2 rehearsal tripped the 4 GB RSS guard at $id")
            metric = (stage="grant2_check", check_id=String(id),
                wall_time_ns=elapsed_ns, peak_rss_bytes,
                post_gc_live_heap_bytes=post_gc_heap_bytes,
                rss_guard_bytes=A1_TEST_RSS_GUARD_BYTES)
            push!(grant2_metrics, metric)
            a1_test_record_metric!(Dict{String,Any}(String(key) => value
                for (key, value) in pairs(metric)))
            nothing
          end) : nothing
        pass_status = A1H._run_grant2!(pass_context;
            a1_test_grant2_evaluator_keywords(
                nlo_evaluator=pass_stubs.nlo_evaluator,
                fit_evaluator=pass_stubs.fit_evaluator,
                rate_evaluator=pass_stubs.rate_evaluator,
                grid_reference=pass_stubs.grid_reference,
                seam_discrepancy_evaluator=A1H._seam_discrepancy,
                ymap_evaluator=pass_stubs.ymap_evaluator)...,
            runtime_input_provider=provider,
            check_metric_hook)
        @test pass_status == 0
        if A1_TEST_ENFORCE_RSS_GUARD
            @test length(grant2_metrics) == 9
            @test Set(metric.check_id for metric in grant2_metrics) ==
                  Set(("A1-1", "A1-2", "A1-3", "A1-4", "A1-5", "A1-6",
                       "A1-7", "A1-8", "NB-4"))
        else
            @test isempty(grant2_metrics)
        end
        checks = A1S3.parse_step3_json(read(joinpath(pass_context.output_root,
            "records", "grant2-verdict.json")))["checks"]
        @test checks["A1-1"]["status"] == "PASS"
        @test checks["A1-2"]["status"] == "PASS"
        @test checks["A1-3"]["status"] == "PASS"
        @test checks["A1-4"]["status"] == "PASS"
        @test checks["A1-6"]["status"] == "PASS"
        @test checks["A1-7"]["status"] == "PASS"
        @test checks["A1-8"]["status"] == "PASS"
        @test checks["A1-5"]["status"] == "UNGATED"
        @test !iszero(A1H._parse_c2_scalar(checks["A1-3"]["details"]["D"]))
        pass_verdict = A1S3.parse_step3_json(read(joinpath(pass_context.output_root,
            "records", "grant2-verdict.json")))
        @test pass_verdict["joint"]["status"] == "PASS"
        @test isfile(joinpath(pass_context.ledger_root, "team-evidence", "step3",
            "a1", "attempts", string(A1H.WORK_ID,
                "-grant-2-synthetic-a-i23-grant2-pass.json")))
        @test [event["phase"] for event in pass_context.recorder.events] ==
              [phase for phase in A1H.GRANT2_PHASES for _ in 1:2]
        @test issorted([event["timestamp_utc"] for event in pass_context.recorder.events])
        @test [event["sequence"] for event in pass_context.recorder.events] ==
              collect(1:length(pass_context.recorder.events))
        pass_exit = A1S3.parse_step3_json(read(joinpath(pass_context.output_root,
            "records", "grant2-exit.json")))
        @test pass_exit["exit_status"] == 0
        @test pass_stubs.rate_calls[] > 200_000
        @test pass_stubs.kernel_calls[] == 0
        @test pass_stubs.nlo_calls[] == 77
        @test pass_stubs.fit_calls[] == 1899
        @test pass_stubs.grid_reference_calls[] == 39
        @test pass_stubs.ymap_calls[] ==
              length(runtime_inputs.mu_points) * length(runtime_inputs.rows)
        pass_text = synthetic_a1_record_text(pass_context.output_root)
        @test !occursin(root, pass_text)
        @test !occursin("census_root_value", pass_text)
        @test !occursin(A1_TEST_ROOT_VALUE_SENTINEL, pass_text)
        pass_ledger_text = synthetic_a1_record_text(pass_context.ledger_root)
        @test !occursin(root, pass_ledger_text)

        final_mutation_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i53-final-check-table-mutation")
        final_mutation_stubs = Dict{String,Function}(
            id => (() -> A1H._check_result(id, id == "A1-5" ? :UNGATED : :PASS))
            for id in ("A1-1", "A1-2", "A1-3", "A1-4", "A1-5", "A1-6", "A1-7", "NB-4"))
        final_mutation_stubs["A1-8"] = () -> begin
            final_mutation_context.table.bytes[1] ⊻= 0x01
            A1H._check_result("A1-8", :PASS)
        end
        final_mutation_failure = try
            A1H._run_grant2!(final_mutation_context;
                runtime_input_provider=provider,
                check_result_stubs=final_mutation_stubs)
            nothing
        catch err
            err
        end
        @test final_mutation_failure isa A1S3.Step3Error
        @test final_mutation_failure isa A1S3.Step3Error &&
              final_mutation_failure.category == :TABLE_CONTENT_CHANGED
        @test !isfile(joinpath(final_mutation_context.output_root, "checks", "A1-8.json"))
        @test !isfile(joinpath(final_mutation_context.output_root, "records", "grant2-exit.json"))

        mutation_check_ids = ("A1-1", "A1-2", "A1-3", "A1-4", "A1-5",
                              "A1-6", "A1-7", "A1-8", "NB-4")
        function mutation_check_stubs(real_checks)
            return Dict{String,Function}(id => (() -> A1H._check_result(
                id, id == "A1-5" ? :UNGATED : :PASS))
                for id in mutation_check_ids if !(id in real_checks))
        end
        function run_guarded_mutation(context, real_checks;
                                      nlo_evaluator=pass_stubs.nlo_evaluator,
                                      rate_evaluator=pass_stubs.rate_evaluator,
                                      grid_reference=pass_stubs.grid_reference,
                                      low_side_projection_cache=nothing)
            try
                A1H._run_grant2!(context;
                    nlo_evaluator,
                    fit_evaluator=pass_stubs.fit_evaluator,
                    rate_evaluator, grid_reference,
                    seam_discrepancy_evaluator=A1H._seam_discrepancy,
                    ymap_evaluator=pass_stubs.ymap_evaluator,
                    runtime_input_provider=provider,
                    check_result_stubs=mutation_check_stubs(real_checks),
                    low_side_projection_cache)
            catch err
                return err
            end
            return nothing
        end
        function assert_guarded_mutation(context, check_id, expected, failure)
            @test failure isa A1S3.Step3Error
            @test failure isa A1S3.Step3Error && failure.category == expected
            @test !isfile(joinpath(context.output_root, "checks", string(check_id, ".json")))
        end

        # The actual Grant 2 path must check mutable input bindings after A1-3.
        grid_mutation_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i58-a1-3-grid-mutation")
        original_wr = copy(runtime_inputs.grid.wr)
        grid_lookups = Ref(0)
        grid_mutating_reference = (alpha, spin, r_g, inputs) -> begin
            result = pass_stubs.grid_reference(alpha, spin, r_g, inputs)
            grid_lookups[] += 1
            grid_lookups[] == 1 && (inputs.grid.wr[1] += 1.0)
            result
        end
        grid_mutation_failure = try
            run_guarded_mutation(grid_mutation_context, ("A1-3",);
                grid_reference=grid_mutating_reference)
        finally
            runtime_inputs.grid.wr .= original_wr
        end
        @test grid_lookups[] > 1
        assert_guarded_mutation(grid_mutation_context, "A1-3",
            :SUPERRAD_DATA_MUTATED, grid_mutation_failure)

        # The same real Grant 2 boundary must detect a mutated triangulation.
        triangulation_mutation_context = synthetic_a1_grant2_context(root,
            runtime_inputs, grant1, "synthetic-a-i58-a1-3-triangulation-mutation")
        original_simplex = runtime_inputs.triangulations.wr.simplices[1, 1]
        triangulation_lookups = Ref(0)
        triangulation_mutating_reference = (alpha, spin, r_g, inputs) -> begin
            result = pass_stubs.grid_reference(alpha, spin, r_g, inputs)
            triangulation_lookups[] += 1
            if triangulation_lookups[] == 1
                inputs.triangulations.wr.simplices[1, 1] =
                    original_simplex == 0 ? UInt64(1) : UInt64(0)
            end
            result
        end
        triangulation_mutation_failure = try
            run_guarded_mutation(triangulation_mutation_context, ("A1-3",);
                grid_reference=triangulation_mutating_reference)
        finally
            runtime_inputs.triangulations.wr.simplices[1, 1] = original_simplex
        end
        @test triangulation_lookups[] > 0
        assert_guarded_mutation(triangulation_mutation_context, "A1-3",
            :SUPERRAD_DATA_MUTATED, triangulation_mutation_failure)

        # A1-3 creates low-side projections; A1-4 must reject a mutated reused row.
        function expected_a14_rate_calls(context)
            membership = A1H.frozen_a1_memberships(context.table.node_list.nodes,
                runtime_inputs.heldouts; presence_by_coordinate=Dict(
                    (node.alpha, node.spin) => :present
                    for node in context.table.node_list.nodes))
            return count(membership.a1_4_grid) do coordinate
                row = A1H._fixture_row(context.table,
                    context.grant1_qualification.fixtures, coordinate)
                row.status == :QUALIFIED
            end
        end
        function make_a14_rate_mutator(context, mutate!;
                                       reuse_seam_projection::Bool=false)
            expected = expected_a14_rate_calls(context)
            calls = Ref(0)
            reused_projection = Ref{Union{Nothing,A1S3.RTable}}(nothing)
            rate = (input, table, inputs, discrepancy, lookup; projection_cache) -> begin
                if reuse_seam_projection && isnothing(reused_projection[])
                    a13_projection_ids = Set(objectid(projection)
                        for projection in values(projection_cache))
                    for alpha in A1H.A1_SEAM_ALPHAS, spin in A1H.A1_SPINS
                        projection = A1H._interpolation_projection(table, alpha,
                            spin, projection_cache)
                        if objectid(projection) in a13_projection_ids
                            A1H._table_low_rate(table, alpha, spin,
                                A1S3.PREREGISTERED_NODE_MASS_MSUN;
                                projection_cache)
                            reused_projection[] = projection
                            break
                        end
                    end
                end
                result = pass_stubs.rate_evaluator(input, table, inputs,
                    discrepancy, lookup; projection_cache)
                calls[] += 1
                if calls[] == expected
                    mutate!(context, reused_projection[])
                end
                result
            end
            return rate, calls, expected, reused_projection
        end
        function make_a14_cache_mutator(context, mutate!)
            expected = expected_a14_rate_calls(context)
            calls = Ref(0)
            rate = (input, table, inputs, discrepancy, lookup;
                    projection_cache) -> begin
                result = pass_stubs.rate_evaluator(input, table, inputs,
                    discrepancy, lookup; projection_cache)
                calls[] += 1
                calls[] == expected && mutate!(projection_cache)
                result
            end
            return rate, calls, expected
        end

        table_row_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i58-a1-4-table-row-mutation")
        table_row_rate, table_row_calls, table_row_expected, _ =
            make_a14_rate_mutator(table_row_context,
                (context, _) -> (context.table.rows[1] = context.table.rows[2]))
        table_row_failure = run_guarded_mutation(table_row_context,
            ("A1-3", "A1-4"); rate_evaluator=table_row_rate)
        @test table_row_calls[] == table_row_expected
        assert_guarded_mutation(table_row_context, "A1-4",
            :TABLE_CONTENT_CHANGED, table_row_failure)

        projection_row_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i58-a1-4-projection-row-mutation")
        projection_row_rate, projection_row_calls, projection_row_expected,
            reused_projection = make_a14_rate_mutator(projection_row_context,
                (_, projection) -> begin
                    isnothing(projection) && error("A1-4 did not reuse an A1-3 projection")
                    projection.rows[1] = projection.rows[2]
                end; reuse_seam_projection=true)
        projection_row_failure = run_guarded_mutation(projection_row_context,
            ("A1-3", "A1-4"); rate_evaluator=projection_row_rate)
        @test projection_row_calls[] == projection_row_expected
        @test !isnothing(reused_projection[])
        assert_guarded_mutation(projection_row_context, "A1-4",
            :TABLE_CONTENT_CHANGED, projection_row_failure)

        function self_consistent_altered_r_projection(projection)
            rows = A1S3.NodeBuildResult[
                A1S3.NodeBuildResult(row.node, row.mass_msun, row.mu_eV,
                    row.threshold_eV, row.status, row.jobs, row.pairs,
                    row.r_value * 2, row.margin, row.failure)
                for row in projection.rows]
            provisional = A1S3.RTable(projection.node_list, projection.grid,
                rows, projection.builder_identity, projection.kernel_config_identity,
                UInt8[], "")
            bytes = A1S3.canonical_table_bytes(provisional)
            return A1S3.RTable(projection.node_list, projection.grid, rows,
                projection.builder_identity, projection.kernel_config_identity,
                bytes, bytes2hex(SHA.sha256(bytes)))
        end

        # A self-consistent projection with altered R must still bind to the
        # exact rows in the verified table cell named by its cache key.
        altered_projection_context = synthetic_a1_grant2_context(root,
            runtime_inputs, grant1, "synthetic-a-i59-altered-projection")
        altered_projection_ref = Ref{Union{Nothing,A1S3.RTable}}(nothing)
        altered_projection_rate, altered_projection_calls,
            altered_projection_expected = make_a14_cache_mutator(
            altered_projection_context, cache -> begin
                cache_keys = sort!(collect(keys(cache)))
                length(cache_keys) >= 2 || error("A1-4 did not populate multiple projections")
                key = first(cache_keys)
                original = cache[key]
                altered = self_consistent_altered_r_projection(original)
                A1S3.verify_table(altered)
                altered_projection_ref[] = altered
                cache[key] = altered
            end)
        altered_projection_failure = run_guarded_mutation(
            altered_projection_context, ("A1-3", "A1-4");
            rate_evaluator=altered_projection_rate)
        @test altered_projection_calls[] == altered_projection_expected
        @test !isnothing(altered_projection_ref[])
        @test A1S3.verify_table(altered_projection_ref[]) ==
              altered_projection_ref[].sha256
        assert_guarded_mutation(altered_projection_context, "A1-4",
            :TABLE_CONTENT_CHANGED, altered_projection_failure)

        # A cache key cannot be silently rebound to another valid cell's rows.
        rotated_projection_context = synthetic_a1_grant2_context(root,
            runtime_inputs, grant1, "synthetic-a-i59-rotated-projections")
        rotated_projection_count = Ref(0)
        rotated_projection_rate, rotated_projection_calls,
            rotated_projection_expected = make_a14_cache_mutator(
            rotated_projection_context, cache -> begin
                A1H._interpolation_projection(rotated_projection_context.table,
                    rotated_projection_context.table.grid.alpha_axis[1],
                    rotated_projection_context.table.grid.spin_axis[1], cache)
                A1H._interpolation_projection(rotated_projection_context.table,
                    rotated_projection_context.table.grid.alpha_axis[2],
                    rotated_projection_context.table.grid.spin_axis[1], cache)
                cache_keys = sort!(collect(keys(cache)))
                length(cache_keys) >= 2 || error("A1-4 did not populate multiple projections")
                projections = [cache[key] for key in cache_keys]
                for (index, key) in enumerate(cache_keys)
                    cache[key] = projections[mod1(index + 1, length(projections))]
                end
                rotated_projection_count[] = length(cache_keys)
            end)
        rotated_projection_failure = run_guarded_mutation(
            rotated_projection_context, ("A1-3", "A1-4");
            rate_evaluator=rotated_projection_rate)
        @test rotated_projection_calls[] == rotated_projection_expected
        @test rotated_projection_count[] >= 2
        assert_guarded_mutation(rotated_projection_context, "A1-4",
            :TABLE_CONTENT_CHANGED, rotated_projection_failure)

        # A projection's own cached row map is checked at the same boundary.
        projection_map_context = synthetic_a1_grant2_context(root,
            runtime_inputs, grant1, "synthetic-a-i59-projection-row-map")
        forged_projection_map_count = Ref(0)
        projection_map_rate, projection_map_calls, projection_map_expected =
            make_a14_cache_mutator(projection_map_context, cache -> begin
                projection = first(values(cache))
                row_map = A1S3._node_row_map(projection)
                key = first(keys(row_map))
                original = row_map[key]
                replacement = first(row for row in values(row_map)
                                    if row !== original)
                row_map[key] = replacement
                forged_projection_map_count[] = 1
            end)
        projection_map_failure = run_guarded_mutation(projection_map_context,
            ("A1-3", "A1-4"); rate_evaluator=projection_map_rate)
        @test projection_map_calls[] == projection_map_expected
        @test forged_projection_map_count[] == 1
        assert_guarded_mutation(projection_map_context, "A1-4",
            :TABLE_CONTENT_CHANGED, projection_map_failure)

        row_map_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i58-a1-4-row-map-mutation")
        row_map_rate, row_map_calls, row_map_expected, _ =
            make_a14_rate_mutator(row_map_context, (context, _) -> begin
                row_map = A1S3._node_row_map(context.table)
                key = first(keys(row_map))
                original = row_map[key]
                replacement = first(row for row in values(row_map) if row !== original)
                row_map[key] = replacement
            end)
        row_map_failure = run_guarded_mutation(row_map_context,
            ("A1-3", "A1-4"); rate_evaluator=row_map_rate)
        @test row_map_calls[] == row_map_expected
        assert_guarded_mutation(row_map_context, "A1-4",
            :TABLE_CONTENT_CHANGED, row_map_failure)

        # A1-2 checks its separate low-side cache at the real Grant 2 boundary.
        a12_projection_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i58-a1-2-projection-row-mutation")
        a12_low_side_cache = Dict{Tuple{Int,Int},A1S3.RTable}()
        a12_mutated = Ref(false)
        final_node_id = last(a12_projection_context.table.rows).node.id
        a12_nlo = (node, mass) -> begin
            if !a12_mutated[] && node.id == final_node_id
                isempty(a12_low_side_cache) &&
                    error("A1-2 did not create a low-side projection")
                projection = first(values(a12_low_side_cache))
                projection.rows[1] = projection.rows[2]
                a12_mutated[] = true
            end
            1.0
        end
        a12_projection_failure = run_guarded_mutation(a12_projection_context,
            ("A1-3", "A1-2"); nlo_evaluator=a12_nlo,
            low_side_projection_cache=a12_low_side_cache)
        @test a12_mutated[]
        assert_guarded_mutation(a12_projection_context, "A1-2",
            :TABLE_CONTENT_CHANGED, a12_projection_failure)

        closure_stubs = Dict{String,Function}(
            "A1-1" => () -> A1H._check_result("A1-1", :PASS),
            "A1-2" => () -> A1H._check_result("A1-2", :PASS),
            "A1-3" => () -> A1H._check_result("A1-3", :PASS),
            "A1-4" => () -> A1H._check_result("A1-4", :PASS),
            "A1-5" => () -> A1H._check_result("A1-5", :UNGATED),
            "A1-6" => () -> A1H._check_result("A1-6", :PASS),
            "A1-7" => () -> A1H._check_result("A1-7", :PASS),
            "A1-8" => () -> A1H._check_result("A1-8", :PASS),
            "NB-4" => () -> A1H._check_result("NB-4", :PASS))
        bad_grid = A1H.a1_check_4([A1H.A1GridComparison("synthetic-fail",
            aq(1, 10), aq(1, 2), :present, aq(2), aq(1), aq(2), aq(1))];
            expected_count=1)
        bad_node = A1H.a1_check_6([A1H.A1NodeResidual("synthetic-fail",
            aq(1, 100), aq(1, 2), :QUALIFIED, aq(2), aq(1), aq(1))];
            expected_spins=1, expected_alphas=A1BR[aq(1, 100)])
        bad_replay = A1H.a1_check_7([evidence(true), evidence(true)];
            multiplicities=[1, 1], expected_count=2, target=3)
        bad_heldout = A1H.a1_check_8([A1H.A1HeldoutComparison(
            "synthetic-fail", aq(3, 20), aq(9, 20), :present, aq(2), aq(1))];
            expected_count=1)
        @test bad_grid.status == :FAIL
        @test bad_node.status == :FAIL
        @test bad_replay.status == :FAIL
        @test bad_heldout.status == :FAIL
        for (target, target_result) in (("A1-4", bad_grid), ("A1-6", bad_node),
                                        ("A1-7", bad_replay), ("A1-8", bad_heldout))
            run_id = string("synthetic-a-i28-close-", target)
            closure_context = synthetic_a1_grant2_context(root, runtime_inputs,
                grant1, run_id)
            target_stubs = copy(closure_stubs)
            target_stubs[target] = () -> target_result
            closure_status = A1H._run_grant2!(closure_context;
                a1_test_grant2_evaluator_keywords()...,
                runtime_input_provider=provider, check_result_stubs=target_stubs)
            @test closure_status == 0
            closure_verdict = A1S3.parse_step3_json(read(joinpath(
                closure_context.output_root, "records", "grant2-verdict.json")))
            @test closure_verdict["checks"][target]["status"] == "FAIL"
            @test closure_verdict["checks"]["A1-5"]["status"] == "UNGATED"
            @test closure_verdict["joint"]["status"] == "FAIL"
            @test closure_verdict["joint"]["details"]["closing_check"] == target
        end

        missing_coverage = A1H.nb4_coverage([A1H.A1CoverageCoordinate(
            "synthetic-absent", aq(1, 10), aq(1, 2), ["node"], :absent)];
            expected_distinct=1)
        @test missing_coverage.status == :FAIL
        nb4_context = synthetic_a1_grant2_context(root, runtime_inputs, grant1,
            "synthetic-a-i28-close-nb4")
        nb4_stubs = copy(closure_stubs)
        nb4_stubs["NB-4"] = () -> missing_coverage
        nb4_status = A1H._run_grant2!(nb4_context;
            a1_test_grant2_evaluator_keywords()...,
            runtime_input_provider=provider, check_result_stubs=nb4_stubs)
        @test nb4_status == 0
        nb4_verdict = A1S3.parse_step3_json(read(joinpath(
            nb4_context.output_root, "records", "grant2-verdict.json")))
        @test nb4_verdict["coverage"]["status"] == "FAIL"
        @test nb4_verdict["joint"]["details"]["closing_check"] == "NB-4"

        band_row = A1S3.RowEvidence(true, true, true, false, true, 0.5,
            false, true, false, (true, false), false, :synthetic_band)
        over_cap_tally = A1S3.tally_rows([band_row, evidence(true)];
            multiplicities=[19, 1819])
        @test over_cap_tally.total == 1838
        @test (over_cap_tally.counts.B + over_cap_tally.counts.U) //
              over_cap_tally.total > aq(1, 100)
        tally_context = synthetic_a1_grant2_context(root, runtime_inputs, grant1,
            "synthetic-a-i28-close-tallies")
        tally_stubs = copy(closure_stubs)
        delete!(tally_stubs, "A1-3")
        delete!(tally_stubs, "A1-7")
        tally_population_provider = (inputs, table, discrepancy; kwargs...) ->
            (check=A1H.a1_check_7([evidence(true)]; multiplicities=[1],
                 expected_count=1, target=1),
             evidence_by_mu=[A1S3.RowEvidence[evidence(true)] for _ in inputs.mu_points],
             tallies=fill(over_cap_tally, length(inputs.mu_points)))
        tally_status = A1H._run_grant2!(tally_context;
            a1_test_grant2_evaluator_keywords(
                nlo_evaluator=pass_stubs.nlo_evaluator,
                fit_evaluator=pass_stubs.fit_evaluator,
                rate_evaluator=pass_stubs.rate_evaluator,
                grid_reference=pass_stubs.grid_reference,
                seam_discrepancy_evaluator=A1H._seam_discrepancy,
                ymap_evaluator=pass_stubs.ymap_evaluator)...,
            runtime_input_provider=provider,
            population_evidence_provider=tally_population_provider,
            check_result_stubs=tally_stubs)
        @test tally_status == 0
        tally_verdict = A1S3.parse_step3_json(read(joinpath(
            tally_context.output_root, "records", "grant2-verdict.json")))
        @test tally_verdict["checks"]["A1-3"]["status"] == "PASS"
        @test tally_verdict["checks"]["A1-7"]["status"] == "PASS"
        @test tally_verdict["joint"]["status"] == "FAIL"
        @test tally_verdict["joint"]["details"]["closing_check"] == "A1-TALLIES"

        valid_tally = A1S3.tally_rows([evidence(true)]; multiplicities=[1838])
        malformed_tally = (counts=(C=0, X=0, B=0, U=0), total=0,
            lower_compatible_weight=aq(0), upper_compatible_weight=aq(0),
            unresolved_weight=aq(0))
        postclosure_population = (tallies) ->
            (check=A1H.a1_check_7([evidence(true)]; multiplicities=[1],
                 expected_count=1, target=1),
             evidence_by_mu=[A1S3.RowEvidence[evidence(true)] for _ in runtime_inputs.mu_points],
             tallies)
        nb4_tally_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i29-nb4-close-invalid-tally")
        nb4_tally_stubs = copy(closure_stubs)
        nb4_tally_stubs["NB-4"] = () -> missing_coverage
        delete!(nb4_tally_stubs, "A1-3")
        delete!(nb4_tally_stubs, "A1-7")
        nb4_tally_population = (inputs, table, discrepancy; kwargs...) ->
            postclosure_population([malformed_tally; fill(valid_tally, 110)])
        nb4_tally_status = A1H._run_grant2!(nb4_tally_context;
            a1_test_grant2_evaluator_keywords(
                nlo_evaluator=pass_stubs.nlo_evaluator,
                fit_evaluator=pass_stubs.fit_evaluator,
                rate_evaluator=pass_stubs.rate_evaluator,
                grid_reference=pass_stubs.grid_reference,
                seam_discrepancy_evaluator=A1H._seam_discrepancy,
                ymap_evaluator=pass_stubs.ymap_evaluator)...,
            runtime_input_provider=provider,
            population_evidence_provider=nb4_tally_population,
            check_result_stubs=nb4_tally_stubs)
        @test nb4_tally_status == 0
        nb4_per_mu = A1S3.parse_step3_json(read(joinpath(
            nb4_tally_context.output_root, "records", "per-mu-tallies.json")))
        @test nb4_per_mu["status"] == "DIAGNOSTIC_TECHNICAL_FAILURE"
        @test nb4_per_mu["technical_failure"]["error_category"] == "INVALID_TALLY"
        @test isempty(nb4_per_mu["tallies"])
        nb4_tally_verdict = A1S3.parse_step3_json(read(joinpath(
            nb4_tally_context.output_root, "records", "grant2-verdict.json")))
        @test nb4_tally_verdict["coverage"]["status"] == "FAIL"
        @test nb4_tally_verdict["joint"]["status"] == "FAIL"
        @test nb4_tally_verdict["joint"]["details"]["closing_check"] == "NB-4"
        @test nb4_tally_verdict["joint"]["details"]["tally_diagnostic_failure"][
            "error_category"] == "INVALID_TALLY"
        nb4_tally_exit = A1S3.parse_step3_json(read(joinpath(
            nb4_tally_context.output_root, "records", "grant2-exit.json")))
        @test nb4_tally_exit["exit_status"] == 0
        @test nb4_tally_exit["reason"] == "COMPLETED_FAIL"

        for (suffix, tallies, category) in (
                ("count-mismatch", fill(valid_tally, 110), "TALLY_COUNT_MISMATCH"),
                ("invalid-tally", [malformed_tally; fill(valid_tally, 110)], "INVALID_TALLY"))
            diagnostic_context = synthetic_a1_grant2_context(root, runtime_inputs,
                grant1, string("synthetic-a-i28-post-closure-tally-", suffix))
            diagnostic_stubs = copy(closure_stubs)
            diagnostic_stubs["A1-1"] = () -> A1H._check_result("A1-1", :FAIL;
                diagnosis="synthetic first gating failure")
            delete!(diagnostic_stubs, "A1-3")
            delete!(diagnostic_stubs, "A1-7")
            provider_for_tallies = (inputs, table, discrepancy; kwargs...) ->
                postclosure_population(tallies)
            diagnostic_status = A1H._run_grant2!(diagnostic_context;
                a1_test_grant2_evaluator_keywords(
                    nlo_evaluator=pass_stubs.nlo_evaluator,
                    fit_evaluator=pass_stubs.fit_evaluator,
                    rate_evaluator=pass_stubs.rate_evaluator,
                    grid_reference=pass_stubs.grid_reference,
                    seam_discrepancy_evaluator=A1H._seam_discrepancy,
                    ymap_evaluator=pass_stubs.ymap_evaluator)...,
                runtime_input_provider=provider,
                population_evidence_provider=provider_for_tallies,
                check_result_stubs=diagnostic_stubs)
            @test diagnostic_status == 0
            per_mu = A1S3.parse_step3_json(read(joinpath(
                diagnostic_context.output_root, "records", "per-mu-tallies.json")))
            @test per_mu["status"] == "DIAGNOSTIC_TECHNICAL_FAILURE"
            @test per_mu["technical_failure"]["error_category"] == category
            @test isempty(per_mu["tallies"])
            diagnostic_verdict = A1S3.parse_step3_json(read(joinpath(
                diagnostic_context.output_root, "records", "grant2-verdict.json")))
            @test diagnostic_verdict["checks"]["A1-1"]["status"] == "FAIL"
            @test diagnostic_verdict["checks"]["A1-7"]["status"] == "DIAGNOSTIC_PASS"
            @test diagnostic_verdict["joint"]["status"] == "FAIL"
            @test diagnostic_verdict["joint"]["details"]["closing_check"] == "A1-1"
            @test diagnostic_verdict["joint"]["details"]["tally_diagnostic_failure"][
                "error_category"] == category
            exit_record = A1S3.parse_step3_json(read(joinpath(
                diagnostic_context.output_root, "records", "grant2-exit.json")))
            @test exit_record["exit_status"] == 0
            @test exit_record["reason"] == "COMPLETED_FAIL"
        end

        preclosure_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i29-preclosure-invalid-tally")
        preclosure_stubs = copy(closure_stubs)
        delete!(preclosure_stubs, "A1-3")
        delete!(preclosure_stubs, "A1-7")
        preclosure_population = (inputs, table, discrepancy; kwargs...) ->
            postclosure_population([malformed_tally; fill(valid_tally, 110)])
        preclosure_failure = a1_test_assert_error_category(:INVALID_TALLY, () ->
            A1H._run_grant2!(preclosure_context;
                a1_test_grant2_evaluator_keywords(
                    nlo_evaluator=pass_stubs.nlo_evaluator,
                    fit_evaluator=pass_stubs.fit_evaluator,
                    rate_evaluator=pass_stubs.rate_evaluator,
                    grid_reference=pass_stubs.grid_reference,
                    seam_discrepancy_evaluator=A1H._seam_discrepancy,
                    ymap_evaluator=pass_stubs.ymap_evaluator)...,
                runtime_input_provider=provider,
                population_evidence_provider=preclosure_population,
                check_result_stubs=preclosure_stubs))
        @test preclosure_failure.category == :INVALID_TALLY
        @test !isfile(joinpath(preclosure_context.output_root,
            "records", "grant2-verdict.json"))
        preclosure_exit = A1S3.parse_step3_json(read(joinpath(
            preclosure_context.output_root, "records", "grant2-exit.json")))
        @test preclosure_exit["exit_status"] == 1
        @test preclosure_exit["reason"] == "INVALID_TALLY"

        grant2_technical_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i27-grant2-technical-exit")
        grant2_technical_error = try
            A1H._run_grant2!(grant2_technical_context;
                a1_test_grant2_evaluator_keywords()...,
                runtime_input_provider=(context, scratch, grant) ->
                    error("synthetic Grant 2 pre-verdict technical failure"))
            nothing
        catch err
            err
        end
        @test grant2_technical_error isa ErrorException
        grant2_technical_exit = A1S3.parse_step3_json(read(joinpath(
            grant2_technical_context.output_root, "records", "grant2-exit.json")))
        @test grant2_technical_exit["exit_status"] == 1
        @test grant2_technical_exit["reason"] == "TECHNICAL_FAILURE"
        grant2_failed_tallies = A1S3.parse_step3_json(read(joinpath(
            grant2_technical_context.output_root, "records", "per-mu-tallies.json")))
        @test grant2_failed_tallies["status"] == "NOT_RUN"
        @test !isfile(joinpath(grant2_technical_context.output_root,
                               "records", "grant2-verdict.json"))

        # A1-3 numeric failure closes the verdict; later checks continue as diagnostics.
        failure_context = synthetic_a1_grant2_context(root, runtime_inputs, grant1,
            "synthetic-a-i23-grant2-a1-3-failure")
        failure_stubs = synthetic_a1_stubs(failure_context.table, runtime_inputs)
        bad_reference = (alpha, spin, r_g, inputs) -> begin
            low = A1H._table_low_rate(failure_context.table, alpha, spin,
                                      A1S3.PREREGISTERED_NODE_MASS_MSUN)
            (; status=:FINITE, w_eV=2 * low, detail=:synthetic_failure)
        end
        failure_status = A1H._run_grant2!(failure_context;
            a1_test_grant2_evaluator_keywords(
                nlo_evaluator=failure_stubs.nlo_evaluator,
                fit_evaluator=failure_stubs.fit_evaluator,
                rate_evaluator=failure_stubs.rate_evaluator,
                grid_reference=bad_reference,
                seam_discrepancy_evaluator=A1H._seam_discrepancy,
                ymap_evaluator=failure_stubs.ymap_evaluator)...,
            runtime_input_provider=provider)
        @test failure_status == 0
        failure_verdict = A1S3.parse_step3_json(read(joinpath(failure_context.output_root,
            "records", "grant2-verdict.json")))
        failure_checks = failure_verdict["checks"]
        @test failure_checks["A1-3"]["status"] == "FAIL"
        @test failure_checks["A1-2"]["status"] == "DIAGNOSTIC_UNAVAILABLE"
        @test failure_checks["A1-4"]["status"] == "DIAGNOSTIC_UNAVAILABLE"
        @test failure_checks["A1-5"]["status"] == "UNGATED"
        @test failure_checks["A1-6"]["status"] == "DIAGNOSTIC_UNAVAILABLE"
        @test failure_checks["A1-7"]["status"] == "DIAGNOSTIC_UNAVAILABLE"
        @test failure_checks["A1-8"]["status"] in ("DIAGNOSTIC_PASS", "DIAGNOSTIC_FAIL")
        @test failure_verdict["coverage"]["status"] == "DIAGNOSTIC_PASS"
        @test failure_verdict["coverage"]["details"]["distinct"] == 177
        @test failure_verdict["coverage"]["details"]["reference_limited"] > 0
        @test failure_verdict["coverage"]["details"]["absent"] == 0
        @test failure_stubs.rate_calls[] == 0
        @test A1S3.parse_step3_json(read(joinpath(failure_context.output_root,
            "records", "grant2-exit.json")))["exit_status"] == 0
        failure_text = synthetic_a1_record_text(failure_context.output_root)
        @test !occursin(root, failure_text)
        failure_ledger_text = synthetic_a1_record_text(failure_context.ledger_root)
        @test !occursin(root, failure_ledger_text)

        # All 39 seam comparisons pass, but a non-formable D closes the run.
        d_context = synthetic_a1_grant2_context(root, runtime_inputs, grant1,
            "synthetic-a-i23-grant2-d-not-formable")
        d_stubs = synthetic_a1_stubs(d_context.table, runtime_inputs)
        no_d = seams -> nothing
        d_status = A1H._run_grant2!(d_context;
            a1_test_grant2_evaluator_keywords(
                nlo_evaluator=d_stubs.nlo_evaluator,
                fit_evaluator=d_stubs.fit_evaluator,
                rate_evaluator=d_stubs.rate_evaluator,
                grid_reference=d_stubs.grid_reference,
                seam_discrepancy_evaluator=no_d,
                ymap_evaluator=d_stubs.ymap_evaluator)...,
            runtime_input_provider=provider)
        @test d_status == 0
        d_check = A1S3.parse_step3_json(read(joinpath(d_context.output_root,
            "checks", "A1-3.json")))
        d_details = d_check["details"]
        @test all(row["status"] == "PASS" for row in d_details["results"])
        @test isnothing(d_details["D"])
        @test d_check["status"] == "FAIL"
        d_verdict = A1S3.parse_step3_json(read(joinpath(d_context.output_root,
            "records", "grant2-verdict.json")))
        @test d_verdict["checks"]["A1-2"]["status"] == "DIAGNOSTIC_UNAVAILABLE"
        d_text = synthetic_a1_record_text(d_context.output_root)
        @test !occursin(root, d_text)
        d_ledger_text = synthetic_a1_record_text(d_context.ledger_root)
        @test !occursin(root, d_ledger_text)

        # The defensive second D read can become unavailable after A1-3 passes.
        d_unavailable_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i23-grant2-seam-d-unavailable")
        d_unavailable_stubs = synthetic_a1_stubs(d_unavailable_context.table, runtime_inputs)
        d_calls = Ref(0)
        intermittent_d = seams -> begin
            d_calls[] += 1
            d_calls[] == 1 ? A1H._seam_discrepancy(seams) : nothing
        end
        unavailable_status = A1H._run_grant2!(d_unavailable_context;
            a1_test_grant2_evaluator_keywords(
                nlo_evaluator=d_unavailable_stubs.nlo_evaluator,
                fit_evaluator=d_unavailable_stubs.fit_evaluator,
                rate_evaluator=d_unavailable_stubs.rate_evaluator,
                grid_reference=d_unavailable_stubs.grid_reference,
                seam_discrepancy_evaluator=intermittent_d,
                ymap_evaluator=d_unavailable_stubs.ymap_evaluator)...,
            runtime_input_provider=provider)
        @test unavailable_status == 0
        unavailable_check = A1S3.parse_step3_json(read(joinpath(
            d_unavailable_context.output_root, "checks", "A1-3.json")))
        @test d_calls[] == 2
        @test unavailable_check["status"] == "FAIL"
        @test unavailable_check["details"]["reason"] ==
              "D could not be represented as an exact Arb value"
        unavailable_verdict = A1S3.parse_step3_json(read(joinpath(
            d_unavailable_context.output_root, "records", "grant2-verdict.json")))
        @test unavailable_verdict["checks"]["A1-2"]["status"] == "DIAGNOSTIC_UNAVAILABLE"
        unavailable_text = synthetic_a1_record_text(d_unavailable_context.output_root)
        @test !occursin(root, unavailable_text)
        unavailable_ledger_text = synthetic_a1_record_text(d_unavailable_context.ledger_root)
        @test !occursin(root, unavailable_ledger_text)

        diagnostic_targets = ("A1-4", "A1-6", "A1-7", "A1-8")
        for target in diagnostic_targets, outcome in (:FAIL, :REFERENCE_LIMITED)
            run_id = string("synthetic-a-i27-diagnostic-", target, "-", outcome)
            diagnostic_context = synthetic_a1_grant2_context(
                root, runtime_inputs, grant1, run_id)
            check_stubs = Dict{String,Function}(
                "A1-1" => () -> A1H._check_result("A1-1", :FAIL;
                    diagnosis="synthetic first gating failure"),
                "NB-4" => () -> A1H._check_result("NB-4", :PASS))
            for id in ("A1-3", "A1-2", "A1-4", "A1-6", "A1-7", "A1-8")
                if id == target && outcome == :FAIL
                    check_stubs[id] = () -> A1H._check_result(id, :FAIL;
                        diagnosis="synthetic diagnostic failure")
                elseif id == target
                    check_stubs[id] = () -> A1H._check_result(id, :UNAVAILABLE;
                        reference_status="REFERENCE_LIMITED")
                else
                    check_stubs[id] = () -> A1H._check_result(id, :PASS)
                end
            end
            diagnostic_status = A1H._run_grant2!(diagnostic_context;
                a1_test_grant2_evaluator_keywords()...,
                runtime_input_provider=provider, check_result_stubs=check_stubs)
            @test diagnostic_status == 0
            diagnostic_verdict = A1S3.parse_step3_json(read(joinpath(
                diagnostic_context.output_root, "records", "grant2-verdict.json")))
            diagnostic_checks = diagnostic_verdict["checks"]
            expected_status = outcome == :FAIL ?
                "DIAGNOSTIC_FAIL" : "DIAGNOSTIC_REFERENCE_LIMITED"
            @test diagnostic_checks[target]["status"] == expected_status
            @test diagnostic_checks[target]["details"]["gating_status"] ==
                (outcome == :FAIL ? "FAIL" : "UNAVAILABLE")
            @test diagnostic_checks["A1-5"]["status"] == "UNGATED"
            @test diagnostic_verdict["coverage"]["status"] == "DIAGNOSTIC_PASS"
            @test diagnostic_verdict["joint"]["status"] == "FAIL"
            @test diagnostic_verdict["joint"]["details"]["closing_check"] == "A1-1"
            @test A1S3.parse_step3_json(read(joinpath(diagnostic_context.output_root,
                "records", "per-mu-tallies.json")))["status"] == "NOT_RUN"
        end

        limited_grant1_id = "synthetic-a-i27-reference-limited-node-grant1"
        limited_node_id = first(runtime_inputs.node_list.nodes).id
        limited_kernel_evaluator = (node, job, kernel_context) ->
            node.id == limited_node_id ?
                A1S3.KernelObservation(:REFERENCE_LIMITED, nothing, nothing;
                    diagnostics=(synthetic_reference_limited=true,
                        precision=job.precision, bits=job.bits, depth=job.depth)) :
                synthetic_a1_kernel_evaluator(node, job, kernel_context)
        limited_grant1_context = synthetic_a1_context(
            root, runtime_inputs, :grant1, limited_grant1_id)
        @test A1H._run_grant1!(limited_grant1_context;
            kernel_evaluator=limited_kernel_evaluator,
            runtime_input_provider=provider,
            r_table_grid=runtime_inputs.r_table_grid) == 0
        limited_grant2_context = synthetic_a1_grant2_context(root, runtime_inputs,
            limited_grant1_context, "synthetic-a-i27-nb4-reference-limited-node")
        @test count(row -> row.status == :REFERENCE_LIMITED,
                    limited_grant2_context.table.rows) == 1
        limited_coverage = synthetic_a1_coverage_from_table(
            limited_grant2_context.table, runtime_inputs)
        @test limited_coverage.check.status == :PASS
        @test limited_coverage.check.details["distinct"] == 177
        @test limited_coverage.check.details["reference_limited"] == 1
        reading_b_membership = A1H.frozen_a1_memberships(
            limited_grant2_context.table.node_list.nodes, runtime_inputs.heldouts;
            presence_by_coordinate=Dict((node.alpha, node.spin) => :present
                for node in limited_grant2_context.table.node_list.nodes))
        limited_seam = first(reading_b_membership.a1_3_seams)
        reading_b_evaluators = synthetic_a1_stubs(
            limited_grant2_context.table, runtime_inputs)
        reading_b_reference = (alpha, spin, r_g, inputs) ->
            (alpha, spin) == (limited_seam.alpha, limited_seam.spin) ? nothing :
                reading_b_evaluators.grid_reference(alpha, spin, r_g, inputs)

        reading_b_seams = A1H._seam_comparisons(limited_grant2_context.table,
            runtime_inputs, limited_grant2_context.grant1_qualification.fixtures;
            grid_reference=reading_b_reference)
        reading_b_heldouts = A1H._heldout_comparisons(
            limited_grant2_context.table, runtime_inputs,
            limited_grant2_context.grant1_qualification.fixtures)
        no_d_coverage = A1H._coverage_from_outputs(limited_grant2_context.table,
            runtime_inputs, reading_b_seams, nothing, reading_b_heldouts;
            qualification_fixtures=limited_grant2_context.grant1_qualification.fixtures)
        @test length(no_d_coverage.grid_presence) == 43
        @test all(status == :reference_limited
                  for status in values(no_d_coverage.grid_presence))
        @test no_d_coverage.check.status == :PASS
        @test no_d_coverage.check.details["distinct"] == 177
        @test no_d_coverage.check.details["absent"] == 0
        @test no_d_coverage.check.details["memberships"] == Dict(
            "node" => 77, "A1-3-seam" => 21, "PR-1-seam" => 18,
            "A1-4-grid" => 43, "A1-4-higher-alpha" => 21, "blind" => 1,
            "A1-8-heldout" => 60)

        table_coordinate_keys = Set((row.node.alpha, row.node.spin)
            for row in limited_grant2_context.table.rows)
        missing_fixture_point = first(filter(point ->
            (point.alpha, point.spin) ∉ table_coordinate_keys,
            reading_b_membership.a1_4_grid))
        missing_fixture_key = (missing_fixture_point.alpha, missing_fixture_point.spin)
        missing_fixture_set = Dict(key => fixture
            for (key, fixture) in limited_grant2_context.grant1_qualification.fixtures
            if key != missing_fixture_key)
        missing_fixture_coverage = A1H._coverage_from_outputs(
            limited_grant2_context.table, runtime_inputs, reading_b_seams, nothing,
            reading_b_heldouts; qualification_fixtures=missing_fixture_set)
        @test missing_fixture_coverage.check.status == :FAIL
        @test missing_fixture_coverage.check.details["absent"] == 1
        @test missing_fixture_coverage.grid_presence[missing_fixture_key] == :absent

        reading_b_status = A1H._run_grant2!(limited_grant2_context;
            a1_test_grant2_evaluator_keywords(
                nlo_evaluator=reading_b_evaluators.nlo_evaluator,
                fit_evaluator=reading_b_evaluators.fit_evaluator,
                rate_evaluator=reading_b_evaluators.rate_evaluator,
                grid_reference=reading_b_reference,
                seam_discrepancy_evaluator=A1H._seam_discrepancy,
                ymap_evaluator=reading_b_evaluators.ymap_evaluator)...,
            runtime_input_provider=provider)
        @test reading_b_status == 0
        reading_b_verdict = A1S3.parse_step3_json(read(joinpath(
            limited_grant2_context.output_root, "records", "grant2-verdict.json")))
        @test reading_b_verdict["checks"]["A1-3"]["status"] == "FAIL"
        @test reading_b_verdict["checks"]["A1-3"]["details"]["unavailable"] >= 1
        @test reading_b_verdict["checks"]["A1-4"]["status"] ==
              "DIAGNOSTIC_UNAVAILABLE"
        @test reading_b_verdict["coverage"]["status"] == "DIAGNOSTIC_PASS"
        @test reading_b_verdict["coverage"]["details"]["reference_limited"] > 0
        @test reading_b_verdict["coverage"]["details"]["distinct"] == 177
        @test reading_b_verdict["coverage"]["details"]["absent"] == 0
        @test reading_b_verdict["joint"]["status"] == "FAIL"
        @test reading_b_verdict["joint"]["details"]["closing_check"] == "A1-3"
        @test reading_b_evaluators.rate_calls[] == 0

        technical_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i27-post-closure-technical-failure")
        technical_stubs = Dict{String,Function}(
            "A1-1" => () -> A1H._check_result("A1-1", :FAIL;
                diagnosis="synthetic first gating failure"),
            "A1-3" => () -> A1H._check_result("A1-3", :PASS),
            "A1-2" => () -> A1H._check_result("A1-2", :PASS),
            "A1-4" => () -> error("synthetic post-closure diagnostic failure"),
            "A1-6" => () -> error("must not run after diagnostic failure"),
            "A1-7" => () -> error("must not run after diagnostic failure"),
            "A1-8" => () -> error("must not run after diagnostic failure"),
            "NB-4" => () -> error("NB-4 must not run after diagnostic failure"))
        technical_status = A1H._run_grant2!(technical_context;
            a1_test_grant2_evaluator_keywords()...,
            runtime_input_provider=provider, check_result_stubs=technical_stubs)
        @test technical_status == 0
        technical_verdict = A1S3.parse_step3_json(read(joinpath(
            technical_context.output_root, "records", "grant2-verdict.json")))
        @test technical_verdict["checks"]["A1-4"]["status"] ==
              "DIAGNOSTIC_TECHNICAL_FAILURE"
        @test all(technical_verdict["checks"][id]["status"] == "DIAGNOSTIC_NOT_RUN"
            for id in ("A1-6", "A1-7", "A1-8"))
        @test technical_verdict["checks"]["A1-5"]["status"] == "UNGATED"
        @test technical_verdict["coverage"]["status"] == "DIAGNOSTIC_NOT_RUN"
        @test technical_verdict["joint"]["status"] == "FAIL"
        @test A1S3.parse_step3_json(read(joinpath(technical_context.output_root,
            "records", "per-mu-tallies.json")))["status"] == "NOT_RUN"

        malformed_context = synthetic_a1_grant2_context(root, runtime_inputs,
            grant1, "synthetic-a-i27-malformed-post-closure-check")
        malformed_stubs = copy(technical_stubs)
        malformed_stubs["A1-4"] = () -> A1H._check_result("wrong-check-id", :PASS)
        malformed_status = A1H._run_grant2!(malformed_context;
            a1_test_grant2_evaluator_keywords()...,
            runtime_input_provider=provider, check_result_stubs=malformed_stubs)
        @test malformed_status == 0
        malformed_verdict = A1S3.parse_step3_json(read(joinpath(
            malformed_context.output_root, "records", "grant2-verdict.json")))
        @test malformed_verdict["checks"]["A1-4"]["status"] ==
              "DIAGNOSTIC_TECHNICAL_FAILURE"
        @test malformed_verdict["checks"]["A1-4"]["details"]["error_category"] ==
              "CHECK_ID_MISMATCH"
        @test all(malformed_verdict["checks"][id]["status"] == "DIAGNOSTIC_NOT_RUN"
            for id in ("A1-6", "A1-7", "A1-8"))
        @test malformed_verdict["coverage"]["status"] == "DIAGNOSTIC_NOT_RUN"
    end
end

@testset "CYAX-0252 A1 N25-2 comparison failures" begin
    runtime_inputs = synthetic_a1_end_to_end_inputs()
    table = synthetic_full_a1_table(matching_synthetic_r=true)
    seam_discrepancy = Nemo.ArbField(402)(Nemo.QQ(aq(1, 100)))
    rows = A1H._unique_census_rows(runtime_inputs.rows)
    rate_calls = Ref(0)
    good_rate = (input, local_table, local_runtime, discrepancy, lookup;
                 projection_cache) -> begin
        rate_calls[] += 1
        A1S3.RateResult(:finite, :synthetic, 1.0, 1.0, 1.0, 0.5, 0.0,
                        nothing, false, :synthetic)
    end
    good_fit = (alpha, spin, r_g, fits) -> 1.0
    good_nlo = (node, mass) -> 1.0
    base_context = (table, options=Dict{String,String}())

    fit_missing = Ref(false)
    fit_missing_evaluator = (alpha, spin, r_g, fits) -> begin
        fit_missing[] && return nothing
        fit_missing[] = true
        1.0
    end
    missing_fit_result = A1H._a1_fit_and_nodes(base_context, runtime_inputs,
        seam_discrepancy; census_rows=rows, rate_evaluator=good_rate,
        fit_evaluator=fit_missing_evaluator, nlo_evaluator=good_nlo)
    @test missing_fit_result.check.status == :FAIL
    @test any(item -> item["diagnosis"] == "FIT_REFERENCE_UNAVAILABLE",
        missing_fit_result.check.details["superrad_fit"]["results"])

    missing_nlo_result = A1H._a1_fit_and_nodes(base_context, runtime_inputs,
        seam_discrepancy; census_rows=rows, rate_evaluator=good_rate,
        fit_evaluator=good_fit, nlo_evaluator=(node, mass) -> nothing)
    @test missing_nlo_result.check.status == :FAIL
    @test any(item -> item["diagnosis"] == "NLO_REFERENCE_UNAVAILABLE",
        missing_nlo_result.check.details["nlo"]["results"])

    nonfinite_once = Ref(false)
    nonfinite_rate = (input, local_table, local_runtime, discrepancy, lookup;
                      projection_cache) -> begin
        if !nonfinite_once[]
            nonfinite_once[] = true
            return A1S3.RateResult(:finite, :synthetic, Inf, 1.0, 1.0, 0.5,
                0.0, nothing, false, :synthetic_nonfinite)
        end
        A1S3.RateResult(:finite, :synthetic, 1.0, 1.0, 1.0, 0.5, 0.0,
                        nothing, false, :synthetic)
    end
    nonfinite_result = A1H._a1_fit_and_nodes(base_context, runtime_inputs,
        seam_discrepancy; census_rows=rows, rate_evaluator=nonfinite_rate,
        fit_evaluator=good_fit, nlo_evaluator=good_nlo)
    @test nonfinite_result.check.status == :FAIL
    @test nonfinite_result.check.details["superrad_fit"]["unavailable"] >= 1
    @test rate_calls[] > 0
end

@testset "CYAX-0252 A1 harness bind flow accepts parsed unbound triangulations" begin
    grid, bound_set, _ = synthetic_a1_superrad()
    wr_unbound = A1S3.parse_superrad_triangulation(
        A1S3.encode_superrad_triangulation(:wr, bound_set.wr.points,
            bound_set.wr.simplices); expected_role=:wr)
    wi_unbound = A1S3.parse_superrad_triangulation(
        A1S3.encode_superrad_triangulation(:wi, bound_set.wi.points,
            bound_set.wi.simplices); expected_role=:wi)

    old_flow_error = try
        unbound_set = A1S3.SuperRadTriangulationSet(wr_unbound, wi_unbound;
            boundary_binding=:shared_hull)
        A1S3.bind_superrad_triangulation_set(unbound_set, grid)
        nothing
    catch err
        err
    end
    @test old_flow_error isa A1S3.Step3Error &&
          old_flow_error.category == :UNBOUND_TRIANGULATION

    wr_bound = A1S3.bind_superrad_triangulation(wr_unbound, grid)
    wi_bound = A1S3.bind_superrad_triangulation(wi_unbound, grid)
    correct_set = A1S3.SuperRadTriangulationSet(wr_bound, wi_bound;
        boundary_binding=:shared_hull)
    @test correct_set isa A1S3.SuperRadTriangulationSet
end
