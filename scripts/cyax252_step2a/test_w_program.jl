using Test
using SHA
using Nemo

include("w_program.jl")
const WP = Cyax252WProgram
const RUNTIME = WP.load_runtime()
const SYNTHETIC_SPIN = BigInt(16) // BigInt(23)
const SYNTHETIC_MASS = BigInt(123456789) // BigInt(37)
const SYNTHETIC_ALPHA = BigInt(1) // BigInt(103)

function nondecimal_denominator(value::Rational{BigInt})
    denominator_value = denominator(value)
    while denominator_value % 2 == 0
        denominator_value ÷= 2
    end
    while denominator_value % 5 == 0
        denominator_value ÷= 5
    end
    return denominator_value > 1
end

function synthetic_row(; spin=SYNTHETIC_SPIN, mass=SYNTHETIC_MASS, row_id=1)
    @assert nondecimal_denominator(spin)
    @assert nondecimal_denominator(mass)
    return WP.SampleRow(row_id, mass, spin)
end

function synthetic_pair(; alpha=SYNTHETIC_ALPHA, row=synthetic_row())
    @assert nondecimal_denominator(alpha)
    mu = alpha / (WP.c13_g_ev_inverse_per_msun() * row.mass_msun)
    point = WP.MuPoint(mu^25, mu, ["synthetic:off-grid-alpha"])
    return WP.SelectedPair(point, row)
end

arb_rational_value(value::Rational{BigInt}) = WP.arb_rational(RUNTIME.real, value)

function synthetic_rate(runtime, mu, row, argument, alpha_override)
    ratio = argument == "interior" ? BigInt(2)//BigInt(1) : BigInt(1)//BigInt(1)
    alpha = isnothing(alpha_override) ? SYNTHETIC_ALPHA : alpha_override
    return WP.arb_rational(runtime.real, ratio), WP.arb_rational(runtime.real, alpha)
end

function write_bytes(path, contents::Vector{UInt8})
    open(path, "w") do io
        write(io, contents)
    end
    return bytes2hex(SHA.sha256(contents))
end

function make_synthetic_case(root, run_id)
    output_parent = joinpath(root, "validation", "cyax252-w-run", "w-run")
    mkpath(output_parent)
    spec = joinpath(root, "synthetic-spec.md")
    erratum = joinpath(root, "synthetic-erratum.md")
    sample = joinpath(root, "synthetic-sample.dat")
    grant = joinpath(root, "synthetic-grant.json")
    review = joinpath(root, "synthetic-review.json")
    spec_sha = write_bytes(spec, Vector{UInt8}(codeunits("synthetic spec fixture\n")))
    erratum_sha = write_bytes(erratum, Vector{UInt8}(codeunits("synthetic erratum fixture\n")))
    sample_sha = write_bytes(sample, Vector{UInt8}(codeunits("# synthetic fixture only\n123456789 0.6923\n")))
    grant_sha = write_bytes(grant, Vector{UInt8}(codeunits("{\"synthetic_only\":true}\n")))
    review_sha = write_bytes(review, Vector{UInt8}(codeunits("{\"synthetic_only\":true}\n")))
    return (
        root=root,
        run_id=run_id,
        spec=spec,
        erratum=erratum,
        sample=sample,
        grant=grant,
        review=review,
        spec_sha=spec_sha,
        erratum_sha=erratum_sha,
        sample_sha=sample_sha,
        grant_sha=grant_sha,
        review_sha=review_sha,
        output_dir=joinpath(output_parent, run_id),
    )
end

function synthetic_main_args(case; alpha_low="0.020", output_dir=case.output_dir)
    return [
        "--spec-file", case.spec,
        "--erratum-file", case.erratum,
        "--sample-file", case.sample,
        "--alpha-low", alpha_low,
        "--grant-record", case.grant,
        "--grant-sha256", case.grant_sha,
        "--review-record", case.review,
        "--review-sha256", case.review_sha,
        "--run-id", case.run_id,
        "--output-dir", output_dir,
    ]
end

function synthetic_rows(_bytes)
    return [synthetic_row()]
end

function synthetic_points(rows)
    row = only(rows)
    mu = SYNTHETIC_ALPHA / (WP.c13_g_ev_inverse_per_msun() * row.mass_msun)
    return [WP.MuPoint(mu^25, mu, ["synthetic:off-grid-alpha"])]
end

function run_synthetic_main(case; args=synthetic_main_args(case), sample_rows=1,
                            sample_parser=synthetic_rows, point_builder=synthetic_points)
    return WP.main(args;
                   config=WP.ProgramConfig(case.spec_sha, case.erratum_sha,
                                           case.sample_sha, sample_rows),
                   runtime_loader=() -> RUNTIME,
                   sample_parser, point_builder)
end

function synthetic_evaluator(runtime, pair; alpha_low)
    return WP.evaluate_pair(runtime, pair; alpha_low,
                            ratio_function=synthetic_rate)
end

function find_unbound_module_globals!(value, unresolved)
    if value isa GlobalRef
        value.mod === WP && !isdefined(WP, value.name) &&
            push!(unresolved, String(value.name))
    elseif value isa Expr
        foreach(item -> find_unbound_module_globals!(item, unresolved), value.args)
    elseif value isa Core.CodeInfo
        foreach(item -> find_unbound_module_globals!(item, unresolved), value.code)
    elseif value isa QuoteNode
        find_unbound_module_globals!(value.value, unresolved)
    elseif value isa Core.SimpleVector || value isa Tuple || value isa AbstractArray
        foreach(item -> find_unbound_module_globals!(item, unresolved), value)
    end
    return unresolved
end

@testset "CYAX-0252 Julia widening candidate (synthetic only)" begin
    @testset "exact inputs and selection" begin
        rows = WP.parse_sample_bytes(Vector{UInt8}(codeunits(
            "# synthetic parser fixture\n\n 10.50 0.80 \n10.5 0.80\n")))
        @test length(rows) == 2
        @test rows[1].row_id == 1
        @test rows[2].row_id == 2
        @test rows[1].mass_msun == BigInt(21)//BigInt(2)
        @test rows[1].spin == BigInt(4)//BigInt(5)
        @test rows[1].mass_msun == rows[2].mass_msun

        @test_throws WP.Step2aError WP.parse_sample_bytes(UInt8[0x31, 0x30, 0xff, 0x0a])
        @test_throws WP.Step2aError WP.parse_sample_bytes(Vector{UInt8}(codeunits("10.5 0.8 extra\n")))
        @test_throws WP.Step2aError WP.parse_sample_bytes(Vector{UInt8}(codeunits("0 0.8\n")))
        @test_throws WP.Step2aError WP.parse_sample_bytes(Vector{UInt8}(codeunits("1 1\n")))

        expected_g = (WP.decimal_fraction("1.99841e30") /
                      WP.decimal_fraction("1.782622e-36")) /
                     (BigInt(10)^9 * WP.decimal_fraction("1.220890e19"))^2
        @test WP.c13_g_ev_inverse_per_msun() == expected_g

        sample_rows = [
            synthetic_row(row_id=1, mass=BigInt(7)//BigInt(3)),
            synthetic_row(row_id=2, mass=BigInt(11)//BigInt(7)),
            synthetic_row(row_id=3, mass=BigInt(19)//BigInt(13)),
        ]
        points = WP.build_mu_points(sample_rows)
        @test length(points) == 111
        point_by_key = Dict(point.mu25_ev25 => point for point in points)
        @test haskey(point_by_key, BigInt(1)//(BigInt(10)^350))
        @test haskey(point_by_key, BigInt(1)//(BigInt(10)^250))
        for (j, exponent) in ((0, -14), (25, -13), (50, -12),
                              (75, -11), (100, -10))
            grid_mu = WP.power_of_ten(exponent)
            @test point_by_key[grid_mu^25].mu_ev == grid_mu
            @test string("grid:j=", j) in point_by_key[grid_mu^25].origins
        end
        replay = WP.decimal_fraction("2.7e-13")^25
        @test "replay:mu=2.7e-13-eV" in point_by_key[replay].origins
        @test point_by_key[replay].mu_ev == BigInt(27)//(BigInt(10)^14)
        median_mu = (BigInt(3)//BigInt(50)) /
                    (WP.c13_g_ev_inverse_per_msun() * (BigInt(11)//BigInt(7)))
        @test "seam:s0=0.06:mass_ref=median" in point_by_key[median_mu^25].origins
        @test point_by_key[median_mu^25].mu_ev == median_mu

        even_rows = [
            synthetic_row(row_id=1, mass=BigInt(3)//BigInt(7)),
            synthetic_row(row_id=2, mass=BigInt(5)//BigInt(7)),
            synthetic_row(row_id=3, mass=BigInt(11)//BigInt(7)),
            synthetic_row(row_id=4, mass=BigInt(19)//BigInt(7)),
        ]
        even_points = WP.build_mu_points(even_rows)
        even_median_mu = (BigInt(3)//BigInt(50)) /
                         (WP.c13_g_ev_inverse_per_msun() * (BigInt(8)//BigInt(7)))
        even_median_point = only(filter(point -> point.mu25_ev25 == even_median_mu^25,
                                        even_points))
        @test "seam:s0=0.06:mass_ref=median" in even_median_point.origins
        @test even_median_point.mu_ev == even_median_mu

        duplicate_points = WP.merge_mu_points([
            (BigInt(1)//(BigInt(3)^100), nothing, "origin:b"),
            (BigInt(1)//(BigInt(3)^100), BigInt(1)//BigInt(81), "origin:a"),
        ])
        @test length(duplicate_points) == 1
        @test duplicate_points[1].origins == ["origin:a", "origin:b"]
        @test duplicate_points[1].mu_ev == BigInt(1)//BigInt(81)

        row = synthetic_row(mass=BigInt(10)//BigInt(3))
        cutoff = BigInt(1)//BigInt(50)
        boundary_mu = cutoff / row.mass_msun
        below_mu = cutoff / 2 / row.mass_msun
        boundary = WP.MuPoint(boundary_mu^25, ["synthetic:boundary"])
        below = WP.MuPoint(below_mu^25, ["synthetic:below"])
        @test isempty(WP.select_pairs([row], [boundary]; g=BigInt(1)//BigInt(1)))
        @test length(WP.select_pairs([row], [below]; g=BigInt(1)//BigInt(1))) == 1
        duplicate_rows = [row, WP.SampleRow(2, row.mass_msun, row.spin)]
        @test length(WP.select_pairs(duplicate_rows, [below]; g=BigInt(1)//BigInt(1))) == 2
        @test_throws WP.Step2aError WP.require_alpha_low(BigInt(21)//BigInt(1000))
        @test_throws WP.Step2aError WP.require_alpha_low(cutoff; token="0.02")
        @test WP.require_alpha_low(cutoff; token="0.020") === nothing
    end

    @testset "Arb/Acb runtime and certified scalar handling" begin
        @test RUNTIME.identity["julia_version"] == WP.EXPECTED_JULIA_VERSION
        @test RUNTIME.identity["provider_version"] == WP.EXPECTED_NEMO_VERSION
        @test RUNTIME.identity["precision_bits"] == 402
        @test RUNTIME.identity["project_path"] == realpath(Base.active_project())
        @test RUNTIME.identity["julia_load_path"] == get(ENV, "JULIA_LOAD_PATH", "")
        @test RUNTIME.identity["startup_file"] == "no"
        @test RUNTIME.identity["startup_file_option"] == WP.STARTUP_FILE_OFF
        @test RUNTIME.identity["compiled_modules"] == "strict"
        @test RUNTIME.identity["compiled_modules_option"] == WP.COMPILED_MODULES_STRICT
        @test RUNTIME.identity["nemo_path"] == pathof(Nemo)
        @test !haskey(WP.runtime_record(RUNTIME), "erratum_sha256")
        @test RUNTIME.identity["flint_library_sha256"] in WP.EXPECTED_FLINT_LIBRARY_SHA256S
        @test !isempty(RUNTIME.identity["loaded_package_caches"])
        @test issorted(RUNTIME.identity["loaded_package_caches"];
                       by=package -> (package["name"], package["uuid"]))
        @test all(package -> WP.is_valid_sha256(package["ji_sha256"]),
                  RUNTIME.identity["loaded_package_caches"])
        @test all(package -> isnothing(package["pkgimage_dylib_path"]) ?
                       isnothing(package["pkgimage_dylib_sha256"]) :
                       WP.is_valid_sha256(package["pkgimage_dylib_sha256"]),
                  RUNTIME.identity["loaded_package_caches"])
        @test RUNTIME.identity["loaded_package_caches_sha256"] ==
              bytes2hex(SHA.sha256(WP.canonical_json_bytes(
                  RUNTIME.identity["loaded_package_caches"])))
        complex_probe = RUNTIME.complex(RUNTIME.real(0), RUNTIME.real(1))
        @test Nemo.isfinite(complex_probe)
        @test hasmethod(Nemo.gamma, Tuple{Nemo.AcbFieldElem})
        @test hasmethod(Base.:^, Tuple{Nemo.ArbFieldElem,Nemo.ArbFieldElem})

        observed = WP.runtime_observation()
        for (field, value, category) in (
            (:julia_version, "0.0.0", "RUNTIME_VERSION_MISMATCH"),
            (:julia_binary_sha256, "0"^64, "RUNTIME_BINARY_SHA_MISMATCH"),
            (:project_toml_sha256, "0"^64, "RUNTIME_PROJECT_SHA_MISMATCH"),
            (:manifest_toml_sha256, "0"^64, "RUNTIME_MANIFEST_SHA_MISMATCH"),
            (:provider_version, "0.0.0", "RUNTIME_PROVIDER_MISMATCH"),
            (:provider_tree_sha1, "0"^40, "RUNTIME_PROVIDER_MISMATCH"),
            (:flint_jll_version, "0.0.0", "RUNTIME_FLINT_PACKAGE_MISMATCH"),
            (:flint_jll_tree_sha1, "0"^40, "RUNTIME_FLINT_PACKAGE_MISMATCH"),
            (:flint_library_sha256, "0"^64, "RUNTIME_FLINT_LIBRARY_SHA_MISMATCH"),
            (:pkg_offline, false, "RUNTIME_OFFLINE_MISMATCH"),
            (:startup_file_option, 1, "RUNTIME_STARTUP_FILE_MISMATCH"),
            (:compiled_modules_option, 1, "RUNTIME_COMPILED_MODULES_MISMATCH"),
        )
            altered = merge(observed, NamedTuple{(field,)}((value,)))
            failure = try
                WP.runtime_identity(altered)
                nothing
            catch err
                err
            end
            @test failure isa WP.Step2aError
            @test failure.category == category
        end

        rational = BigInt(17)//BigInt(43)
        enclosure = arb_rational_value(rational)
        @test Nemo.isfinite(enclosure)
        @test Nemo.contains(enclosure, Nemo.QQ(rational))
        @test WP.mu_from_mu25(RUNTIME.real, BigInt(3)^25//BigInt(5)^25) > 0
        replay_mu = BigInt(27)//(BigInt(10)^14)
        replay_enclosure = WP.mu_from_mu25(RUNTIME.real, replay_mu^25; mu_ev=replay_mu)
        qq_replay_enclosure = RUNTIME.real(Nemo.QQ(replay_mu))
        @test Nemo.contains(replay_enclosure, Nemo.QQ(replay_mu))
        @test Nemo.contains(qq_replay_enclosure, Nemo.QQ(replay_mu))
        @test Nemo.is_zero(Nemo.midpoint(replay_enclosure) -
                           Nemo.midpoint(qq_replay_enclosure))
        @test Nemo.is_zero(Nemo.radius(replay_enclosure) -
                           Nemo.radius(qq_replay_enclosure))

        captured_alpha = Ref{Any}(nothing)
        capture_rate = function (runtime, mu, row, argument, alpha_override)
            argument == "interior" && (captured_alpha[] = alpha_override)
            return synthetic_rate(runtime, mu, row, argument, alpha_override)
        end
        rational_pair = synthetic_pair(alpha=BigInt(1)//BigInt(103))
        WP.evaluate_pair(RUNTIME, rational_pair; ratio_function=capture_rate)
        expected_alpha = WP.c13_g_ev_inverse_per_msun() *
                         rational_pair.row.mass_msun * rational_pair.mu_point.mu_ev
        @test captured_alpha[] == expected_alpha

        @test WP.dyadic_binary(arb_rational_value(BigInt(3)//BigInt(2))) ==
              Dict{String,Any}("significand" => "3", "exponent2" => -1)
        @test WP.dyadic_binary(arb_rational_value(BigInt(0)//BigInt(1))) ==
              Dict{String,Any}("significand" => "0", "exponent2" => 0)
        @test WP.require_radius_bound(enclosure, "synthetic rational") === nothing
        wide = Nemo.ball(RUNTIME.real(1), arb_rational_value(BigInt(1)//(BigInt(2)^100)))
        radius_error = try
            WP.require_radius_bound(wide, "synthetic wide ball")
            nothing
        catch err
            err
        end
        @test radius_error isa WP.Step2aError
        @test radius_error.argument === nothing
        @test radius_error.radius_field == "synthetic wide ball"
        @test !haskey(radius_error.completed_fields, "radius_field")
        radius_rate = function (runtime, mu, row, argument, alpha_override)
            alpha = isnothing(alpha_override) ? SYNTHETIC_ALPHA : alpha_override
            return wide, WP.arb_rational(runtime.real, alpha)
        end
        radius_pair = synthetic_pair()
        radius_eval_error = try
            WP.evaluate_pair(RUNTIME, radius_pair; ratio_function=radius_rate)
            nothing
        catch err
            err
        end
        @test radius_eval_error isa WP.Step2aError
        @test radius_eval_error.radius_field == "ratio_at_alpha"
        @test radius_eval_error.argument === nothing
        @test !haskey(radius_eval_error.completed_fields, "radius_field")
        radius_record = WP.technical_record(radius_pair, radius_eval_error)
        @test radius_record["argument"] == "unavailable"
        @test radius_record["radius_field"] == "ratio_at_alpha"
        @test !haskey(radius_record["completed_fields"], "radius_field")
        @test_throws WP.Step2aError WP.dyadic_binary(RUNTIME.real(Inf))

        mktempdir() do temp
            alpha_ji = joinpath(temp, "SyntheticA.ji")
            alpha_dylib = joinpath(temp, "SyntheticA.dylib")
            zeta_ji = joinpath(temp, "SyntheticZ.ji")
            alpha_ji_sha = write_bytes(alpha_ji, Vector{UInt8}(codeunits("synthetic A image\n")))
            alpha_dylib_sha = write_bytes(alpha_dylib, Vector{UInt8}(codeunits("synthetic A pkgimage\n")))
            zeta_ji_sha = write_bytes(zeta_ji, Vector{UInt8}(codeunits("synthetic Z image\n")))
            origins = Dict{Any,Any}(
                (name="SyntheticZ", uuid="00000000-0000-0000-0000-000000000002") =>
                    (cachepath=zeta_ji,),
                (name="SyntheticA", uuid="00000000-0000-0000-0000-000000000001") =>
                    (cachepath=alpha_ji,),
            )
            manifest = WP.loaded_cache_manifest(origins)
            @test [entry["name"] for entry in manifest.packages] ==
                  ["SyntheticA", "SyntheticZ"]
            @test manifest.packages[1]["cachepath"] == alpha_ji
            @test manifest.packages[1]["uuid"] ==
                  "00000000-0000-0000-0000-000000000001"
            @test manifest.packages[1]["ji_sha256"] == alpha_ji_sha
            @test manifest.packages[1]["pkgimage_dylib_path"] == alpha_dylib
            @test manifest.packages[1]["pkgimage_dylib_sha256"] == alpha_dylib_sha
            @test manifest.packages[2]["ji_sha256"] == zeta_ji_sha
            @test manifest.packages[2]["pkgimage_dylib_sha256"] === nothing
            @test manifest.sha256 ==
                  bytes2hex(SHA.sha256(WP.canonical_json_bytes(manifest.packages)))

            missing = joinpath(temp, "Missing.ji")
            cache_failure = try
                WP.loaded_cache_manifest(Dict{Any,Any}(
                    (name="Missing", uuid="00000000-0000-0000-0000-000000000003") =>
                        (cachepath=missing,)))
                nothing
            catch err
                err
            end
            @test cache_failure isa WP.Step2aError
            @test cache_failure.category == "RUNTIME_CACHE_PROVENANCE_FAILED"
            @test cache_failure.stage == "preflight"
        end

        @test WP.checked_ratio(RUNTIME; w_nlo=RUNTIME.real(2), w_lo=RUNTIME.real(1),
                               argument="interior") == RUNTIME.real(2)
        @test_throws WP.Step2aError WP.checked_ratio(
            RUNTIME; w_nlo=RUNTIME.real(1), w_lo=RUNTIME.real(0), argument="interior")
        @test_throws WP.Step2aError WP.checked_ratio(
            RUNTIME; w_nlo=RUNTIME.real(-1), w_lo=RUNTIME.real(1), argument="boundary")

        gamma_failure = arg -> error("synthetic gamma failure")
        gamma_row = synthetic_row()
        gamma_mu = SYNTHETIC_ALPHA /
                   (WP.c13_g_ev_inverse_per_msun() * gamma_row.mass_msun)
        gamma_error = try
            WP.ratio_at(RUNTIME, arb_rational_value(gamma_mu), gamma_row, "synthetic-gamma";
                        gamma_function=gamma_failure)
            nothing
        catch err
            err
        end
        @test gamma_error isa WP.Step2aError
        @test gamma_error.category == "ARITHMETIC_OR_GAMMA_FAILURE"
    end

    @testset "synthetic pair and output records" begin
        pair = synthetic_pair()
        @test nondecimal_denominator(pair.row.mass_msun)
        @test nondecimal_denominator(pair.row.spin)
        @test nondecimal_denominator(pair.mu_point.mu25_ev25)
        result = WP.evaluate_pair(RUNTIME, pair;
                                  alpha_low=BigInt(1)//BigInt(50),
                                  ratio_function=synthetic_rate)
        @test result["status"] == "COMPLETE"
        @test result["alpha_low"] == WP.fraction_json(BigInt(1)//BigInt(50))
        @test result["ratio_at_alpha"] ==
              Dict{String,Any}("significand" => "1", "exponent2" => 1)
        @test result["ratio_at_alpha_low"] ==
              Dict{String,Any}("significand" => "1", "exponent2" => 0)
        @test result["w"] == Dict{String,Any}("significand" => "1", "exponent2" => 0)

        overlapping_rate = function (runtime, mu, row, argument, alpha_override)
            ratio = Nemo.ball(runtime.real(BigInt(1)//BigInt(3)),
                              WP.arb_rational(runtime.real, BigInt(1)//(BigInt(2)^300)))
            alpha = isnothing(alpha_override) ? SYNTHETIC_ALPHA : alpha_override
            return ratio, WP.arb_rational(runtime.real, alpha)
        end
        overlapping = WP.evaluate_pair(RUNTIME, pair; ratio_function=overlapping_rate)
        @test overlapping["status"] == "COMPLETE"
        @test overlapping["w"] == Dict{String,Any}("significand" => "0", "exponent2" => 0)

        @test WP.canonical_json(Dict("b" => 2, "a" => "quote: \" slash: \\")) ==
              "{\"a\":\"quote: \\\" slash: \\\\\",\"b\":2}"
        @test WP.canonical_json("é") == "\"\\u00e9\""
        @test length(WP.selection_sha256([pair])) == 64

        mktempdir() do temp
            w_run = joinpath(temp, "w-run")
            mkpath(w_run)
            output_dir = joinpath(w_run, "synthetic-execute")
            run_record = WP.execute_pairs(
                [pair], RUNTIME;
                alpha_low=BigInt(1)//BigInt(50),
                output_dir,
                run_metadata=Dict{String,Any}("run_id" => "synthetic-execute"),
                input_metadata=Dict{String,Any}(
                    "sample_sha256" => "a"^64,
                    "executable_sha256" => "b"^64,
                    "synthetic_test_only" => true,
                ),
                evaluator=synthetic_evaluator,
            )
            @test run_record["status"] == "COMPLETE"
            @test run_record["completed_count"] == 1
            @test run_record["unavailable_fields"] == String[]
            @test Set(readdir(output_dir)) == Set(("w-results.jsonl", "run-record.json"))
            prefix = read(joinpath(output_dir, "w-results.jsonl"))
            @test run_record["output_sha256"] == bytes2hex(SHA.sha256(prefix))
            @test count(==(UInt8('\n')), prefix) == 1
            @test occursin("\"synthetic_test_only\":true",
                           String(read(joinpath(output_dir, "run-record.json"))))
        end

        mktempdir() do temp
            w_run = joinpath(temp, "w-run")
            mkpath(w_run)
            output_dir = joinpath(w_run, "synthetic-failure")
            failing = (runtime, pair; alpha_low) ->
                throw(WP.Step2aError("SYNTHETIC_FAILURE", "synthetic callback failure";
                                     stage="entry", argument="boundary",
                                     completed_fields=Dict("alpha" => "synthetic")))
            record = WP.execute_pairs(
                [pair, synthetic_pair(alpha=BigInt(1)//BigInt(107))], RUNTIME;
                alpha_low=BigInt(1)//BigInt(50),
                output_dir,
                run_metadata=Dict{String,Any}("run_id" => "synthetic-failure"),
                input_metadata=Dict{String,Any}(),
                evaluator=failing,
            )
            lines = split(chomp(String(read(joinpath(output_dir, "w-results.jsonl")))), '\n')
            failure = lines[1]
            @test record["status"] == "PARTIAL"
            @test record["completed_count"] == 0
            @test length(lines) == 1
            @test occursin("\"termination_cause\":\"SYNTHETIC_FAILURE\"", failure)
            @test occursin("\"ratio_at_alpha\"", failure)
        end
    end

    @testset "default S-Z evaluator at synthetic non-decimal points" begin
        row = synthetic_row(spin=BigInt(16)//BigInt(23),
                            mass=BigInt(123456789)//BigInt(37), row_id=7)
        alpha_values = [BigInt(1)//(BigInt(3)^k) for k in 4:9]
        deviations = Nemo.ArbFieldElem[]
        gm = WP.c13_g_ev_inverse_per_msun() * row.mass_msun
        for (index, alpha) in enumerate(alpha_values)
            @test nondecimal_denominator(alpha)
            mu = alpha / gm
            @test nondecimal_denominator(mu)
            pair = WP.SelectedPair(WP.MuPoint(mu^25, mu,
                                              [string("synthetic:alpha=3^-", index + 3)]), row)
            result = WP.evaluate_pair(RUNTIME, pair)
            @test result["status"] == "COMPLETE"

            mu_ball = WP.mu_from_mu25(RUNTIME.real, pair.mu_point.mu25_ev25;
                                      mu_ev=pair.mu_point.mu_ev)
            w_nlo, alpha_ball, _omega0 = WP.nlo_imaginary_frequency(
                RUNTIME; mu=mu_ball, mass_msun=row.mass_msun, spin=row.spin,
                argument="synthetic-trend", alpha_override=alpha)
            w_lo = WP.production_carrier(RUNTIME; mu=mu_ball, alpha=alpha_ball,
                                         spin=row.spin)
            @test Nemo.is_positive(w_nlo)
            @test Nemo.is_positive(w_lo)
            @test WP.require_radius_bound(w_nlo, "synthetic W_NLO") === nothing
            @test WP.require_radius_bound(w_lo, "synthetic W_LO") === nothing
            ratio = WP.checked_ratio(RUNTIME; w_nlo, w_lo, argument="synthetic-trend")
            @test WP.require_radius_bound(ratio, "synthetic ratio") === nothing
            push!(deviations, abs(ratio - RUNTIME.real(1)))
        end
        for index in 2:length(deviations)
            @test Nemo.is_positive(deviations[index - 1] - deviations[index])
        end
        @test Nemo.is_positive(RUNTIME.real(BigInt(1)//BigInt(1000)) - last(deviations))
    end

    @testset "default S-Z evaluator on irrational-mu interior branch" begin
        row = synthetic_row(spin=BigInt(16)//BigInt(23),
                            mass=BigInt(123456789)//BigInt(37), row_id=8)
        # The denominator valuation at prime 3 is 1051, which is not divisible by 25.
        mu25 = BigInt(1)//BigInt(3)^BigInt(1051)
        pair = WP.SelectedPair(WP.MuPoint(mu25, nothing, ["synthetic:irrational-mu"]), row)
        @test pair.mu_point.mu_ev === nothing
        @test rem(BigInt(1051), BigInt(25)) != 0

        mu = WP.mu_from_mu25(RUNTIME.real, mu25; mu_ev=nothing)
        alpha = arb_rational_value(WP.c13_g_ev_inverse_per_msun() * row.mass_msun) * mu
        @test Nemo.is_positive(mu)
        @test Nemo.is_positive(alpha)
        @test Nemo.is_positive(arb_rational_value(BigInt(1)//BigInt(500)) - alpha)

        interior_saw_missing_exact_mu = Ref(false)
        real_formula = function (runtime, formula_mu, formula_row, argument, alpha_override)
            if argument == "interior"
                interior_saw_missing_exact_mu[] = isnothing(alpha_override)
            end
            return WP.ratio_at(runtime, formula_mu, formula_row, argument, alpha_override)
        end
        result = WP.evaluate_pair(RUNTIME, pair; ratio_function=real_formula)
        @test result["status"] == "COMPLETE"
        @test interior_saw_missing_exact_mu[]

        w_nlo, formula_alpha, omega0 = WP.nlo_imaginary_frequency(
            RUNTIME; mu, mass_msun=row.mass_msun, spin=row.spin,
            argument="synthetic-irrational-mu", alpha_override=nothing)
        w_lo = WP.production_carrier(RUNTIME; mu, alpha=formula_alpha, spin=row.spin)
        ratio = WP.checked_ratio(RUNTIME; w_nlo, w_lo,
                                 argument="synthetic-irrational-mu")
        alpha_low = BigInt(1)//BigInt(50)
        gm = WP.c13_g_ev_inverse_per_msun() * row.mass_msun
        mu_low = arb_rational_value(alpha_low / gm)
        ratio_interior, _ = WP.ratio_at(RUNTIME, mu, row,
                                        "synthetic-irrational-interior", nothing)
        ratio_low, alpha_boundary = WP.ratio_at(RUNTIME, mu_low, row,
                                                "synthetic-irrational-boundary", alpha_low)
        w = abs(ratio_interior - ratio_low)
        @test Nemo.is_positive(w_nlo)
        @test Nemo.is_positive(w_lo)
        for (field, value) in (("mu", mu), ("alpha", formula_alpha),
                               ("alpha_boundary", alpha_boundary), ("omega0", omega0),
                               ("W_NLO", w_nlo), ("W_LO", w_lo),
                               ("ratio", ratio), ("ratio_low", ratio_low), ("w", w))
            @test WP.require_radius_bound(value, string("synthetic irrational ", field)) === nothing
        end
    end

    @testset "interruptions and CLI pre-entry failures" begin
        pair = synthetic_pair()
        for (index, interruption, expected_exit) in
            ((1, InterruptException(), 130), (2, WP.SignalTermination(15), 143))
            mktempdir() do temp
                w_run = joinpath(temp, "w-run")
                mkpath(w_run)
                output_dir = joinpath(w_run, string("interrupted-", index))
                interrupting = (runtime, pair; alpha_low) -> throw(interruption)
                @test_throws typeof(interruption) WP.execute_pairs(
                    [pair], RUNTIME;
                    alpha_low=BigInt(1)//BigInt(50),
                    output_dir,
                    run_metadata=Dict{String,Any}("run_id" => basename(output_dir)),
                    input_metadata=Dict{String,Any}(
                        "sample_sha256" => "a"^64,
                        "executable_sha256" => "b"^64,
                    ),
                    evaluator=interrupting,
                )
                prefix = read(joinpath(output_dir, "w-results.jsonl"))
                record_text = String(read(joinpath(output_dir, "run-record.json")))
                @test occursin("\"status\":\"INTERRUPTED\"", record_text)
                @test occursin("\"prefix_sha256\":\"$(bytes2hex(SHA.sha256(prefix)))\"", record_text)
                @test occursin("\"prefix_record_count\":0", record_text)
                @test occursin("\"exit_status\":$(expected_exit)", record_text)
                @test occursin("Z", record_text)
            end
        end

        mktempdir() do temp
            w_run = joinpath(temp, "w-run")
            mkpath(w_run)
            output_dir = joinpath(w_run, "interrupted-after-prefix")
            calls = Ref(0)
            prefix_then_interrupt = function (runtime, pair; alpha_low)
                calls[] += 1
                calls[] == 1 && return synthetic_evaluator(runtime, pair; alpha_low)
                throw(WP.SignalTermination(15))
            end
            @test_throws WP.SignalTermination WP.execute_pairs(
                [pair, pair], RUNTIME;
                output_dir,
                run_metadata=Dict{String,Any}("run_id" => basename(output_dir)),
                input_metadata=Dict{String,Any}(),
                evaluator=prefix_then_interrupt,
            )
            prefix = read(joinpath(output_dir, "w-results.jsonl"))
            record_text = String(read(joinpath(output_dir, "run-record.json")))
            @test count(==(UInt8('\n')), prefix) == 1
            @test occursin("\"status\":\"INTERRUPTED\"", record_text)
            @test occursin("\"completed_count\":1", record_text)
            @test occursin("\"prefix_record_count\":1", record_text)
        end

        mktempdir() do temp
            w_run = joinpath(temp, "w-run")
            mkpath(w_run)
            output_dir = joinpath(w_run, "flagged-signal")
            signal_state = Threads.Atomic{Int}(1)
            @test_throws WP.SignalTermination WP.execute_pairs(
                [pair], RUNTIME;
                output_dir,
                run_metadata=Dict{String,Any}("run_id" => "flagged-signal"),
                input_metadata=Dict{String,Any}(),
                evaluator=synthetic_evaluator,
                signal_state,
            )
            record_text = String(read(joinpath(output_dir, "run-record.json")))
            @test occursin("\"status\":\"INTERRUPTED\"", record_text)
            @test occursin("\"termination_cause\":\"1\"", record_text)
            @test occursin("\"exit_status\":129", record_text)
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "synthetic-main")
            status = run_synthetic_main(case)
            @test status == 0
            record_text = String(read(joinpath(case.output_dir, "run-record.json")))
            @test occursin("\"status\":\"COMPLETE\"", record_text)
            @test occursin("\"completed_count\":1", record_text)
            @test occursin("\"erratum_sha256\":\"$(case.erratum_sha)\"", record_text)
            @test length(split(record_text,
                               "\"erratum_sha256\":\"$(case.erratum_sha)\"")) == 4
            @test dirname(dirname(case.output_dir)) ==
                  joinpath(case.root, "validation", "cyax252-w-run")
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "cache-preentry-failure")
            missing_cache = joinpath(temp, "Missing.ji")
            cache_failure = try
                WP.loaded_cache_manifest(Dict{Any,Any}(
                    (name="Missing", uuid="00000000-0000-0000-0000-000000000004") =>
                        (cachepath=missing_cache,)))
                nothing
            catch err
                err
            end
            status = WP.main(synthetic_main_args(case);
                             config=WP.ProgramConfig(case.spec_sha, case.erratum_sha,
                                                     case.sample_sha, 1),
                             runtime_loader=() -> throw(cache_failure),
                             sample_parser=synthetic_rows, point_builder=synthetic_points)
            record_text = String(read(joinpath(case.output_dir, "run-record.json")))
            @test status == 2
            @test occursin("\"status\":\"PREENTRY_FAILED\"", record_text)
            @test occursin("RUNTIME_CACHE_PROVENANCE_FAILED", record_text)
            @test !occursin("\"erratum_sha256\":\"", record_text)
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "bad-alpha")
            status = run_synthetic_main(case; args=synthetic_main_args(case; alpha_low="0.02"))
            record_text = String(read(joinpath(case.output_dir, "run-record.json")))
            @test status == 2
            @test occursin("\"status\":\"PREENTRY_FAILED\"", record_text)
            @test occursin("\"termination_cause\":\"ALPHA_LOW_MISMATCH\"", record_text)
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "bad-sample")
            write(case.sample, "modified synthetic sample\n")
            status = run_synthetic_main(case)
            record_text = String(read(joinpath(case.output_dir, "run-record.json")))
            @test status == 2
            @test occursin("\"termination_cause\":\"IDENTITY_MISMATCH\"", record_text)
            @test occursin("\"sample_sha256\"", record_text)
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "already-exists")
            mkpath(case.output_dir)
            sentinel = joinpath(case.output_dir, "preserve.txt")
            write(sentinel, "synthetic sentinel\n")
            status = run_synthetic_main(case)
            @test status == 2
            @test read(sentinel, String) == "synthetic sentinel\n"
            @test !isfile(joinpath(case.output_dir, "run-record.json"))
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "wrong-location")
            invalid = joinpath(case.root, "other", case.run_id)
            status = run_synthetic_main(case;
                                        args=synthetic_main_args(case; output_dir=invalid))
            @test status == 2
            @test !ispath(invalid)
        end
    end

    @testset "CLI refusals and fixed edge cases" begin
        for field in (:spec, :erratum, :grant, :review)
            mktempdir() do temp
                case = make_synthetic_case(joinpath(temp, "case"), string("bad-", field))
                args = synthetic_main_args(case)
                write_bytes(getproperty(case, field), Vector{UInt8}(codeunits("changed synthetic identity\n")))
                status = run_synthetic_main(case; args)
                record_text = String(read(joinpath(case.output_dir, "run-record.json")))
                @test status == 2
                @test occursin("\"termination_cause\":\"IDENTITY_MISMATCH\"", record_text)
                if field === :erratum
                    @test !occursin("\"erratum_sha256\":\"", record_text)
                end
            end
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "row-count-mismatch")
            status = run_synthetic_main(case; sample_rows=2)
            record_text = String(read(joinpath(case.output_dir, "run-record.json")))
            @test status == 2
            @test occursin("\"termination_cause\":\"SAMPLE_ROW_COUNT_MISMATCH\"", record_text)
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "empty-selection")
            status = run_synthetic_main(case; point_builder=rows -> WP.MuPoint[])
            record_text = String(read(joinpath(case.output_dir, "run-record.json")))
            @test status == 2
            @test occursin("\"termination_cause\":\"EMPTY_SELECTION\"", record_text)
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "invalid-run-id")
            args = synthetic_main_args(case)
            run_id_index = findfirst(==("--run-id"), args)
            args[run_id_index + 1] = "invalid/run-id"
            @test run_synthetic_main(case; args) == 2
            @test !ispath(case.output_dir)
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "basename-mismatch")
            mismatch = joinpath(dirname(case.output_dir), "different-name")
            @test run_synthetic_main(
                case; args=synthetic_main_args(case; output_dir=mismatch)) == 2
            @test !ispath(mismatch)
        end
    end

    @testset "static isolation" begin
        source = read(joinpath(@__DIR__, "w_program.jl"), String)
        @test !occursin(r"(?i)using\s+CYAxiverse", source)
        @test !occursin(r"(?im)^\s*(?:using|import)\s+(?:BHSR|SuperRad)", source)
        @test !occursin(r"\brun\s*\(", source)

        unresolved = String[]
        for name in names(WP; all=true, imported=false)
            value = getfield(WP, name)
            value isa Function || continue
            for method in methods(value)
                method.module === WP || continue
                ast = Base.uncompressed_ast(method)
                find_unbound_module_globals!(ast, unresolved)
            end
        end
        @test isempty(unique(unresolved))
    end
end
