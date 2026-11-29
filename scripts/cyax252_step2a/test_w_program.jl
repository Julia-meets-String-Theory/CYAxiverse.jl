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
    point = WP.MuPoint(mu^25, ["synthetic:off-grid-alpha"])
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
    mkpath(joinpath(root, "w-run"))
    spec = joinpath(root, "synthetic-spec.md")
    sample = joinpath(root, "synthetic-sample.dat")
    grant = joinpath(root, "synthetic-grant.json")
    review = joinpath(root, "synthetic-review.json")
    spec_sha = write_bytes(spec, Vector{UInt8}(codeunits("synthetic spec fixture\n")))
    sample_sha = write_bytes(sample, Vector{UInt8}(codeunits("# synthetic fixture only\n123456789 0.6923\n")))
    grant_sha = write_bytes(grant, Vector{UInt8}(codeunits("{\"synthetic_only\":true}\n")))
    review_sha = write_bytes(review, Vector{UInt8}(codeunits("{\"synthetic_only\":true}\n")))
    return (
        root=root,
        run_id=run_id,
        spec=spec,
        sample=sample,
        grant=grant,
        review=review,
        spec_sha=spec_sha,
        sample_sha=sample_sha,
        grant_sha=grant_sha,
        review_sha=review_sha,
        output_dir=joinpath(root, "w-run", run_id),
    )
end

function synthetic_main_args(case; alpha_low="0.020", output_dir=case.output_dir)
    return [
        "--spec-file", case.spec,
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
    return [WP.MuPoint(mu^25, ["synthetic:off-grid-alpha"])]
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
        replay = WP.decimal_fraction("2.7e-13")^25
        @test "replay:mu=2.7e-13-eV" in point_by_key[replay].origins
        median_mu = (BigInt(3)//BigInt(50)) /
                    (WP.c13_g_ev_inverse_per_msun() * (BigInt(11)//BigInt(7)))
        @test "seam:s0=0.06:mass_ref=median" in point_by_key[median_mu^25].origins

        duplicate_points = WP.merge_mu_points([
            (BigInt(1)//(BigInt(3)^100), "origin:b"),
            (BigInt(1)//(BigInt(3)^100), "origin:a"),
        ])
        @test length(duplicate_points) == 1
        @test duplicate_points[1].origins == ["origin:a", "origin:b"]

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
        @test WP.runtime_record(RUNTIME)["erratum_sha256"] == WP.ERRATUM_SHA256
        @test length(RUNTIME.identity["flint_library_sha256"]) == 64
        complex_probe = RUNTIME.complex(RUNTIME.real(0), RUNTIME.real(1))
        @test Nemo.isfinite(complex_probe)
        @test hasmethod(Nemo.gamma, Tuple{Nemo.AcbFieldElem})
        @test hasmethod(Base.:^, Tuple{Nemo.ArbFieldElem,Nemo.ArbFieldElem})

        rational = BigInt(17)//BigInt(43)
        enclosure = arb_rational_value(rational)
        @test Nemo.isfinite(enclosure)
        @test Nemo.contains(enclosure, Nemo.QQ(rational))
        @test WP.mu_from_mu25(RUNTIME.real, BigInt(3)^25//BigInt(5)^25) > 0

        @test WP.dyadic_binary(arb_rational_value(BigInt(3)//BigInt(2))) ==
              Dict{String,Any}("significand" => "3", "exponent2" => -1)
        @test WP.dyadic_binary(arb_rational_value(BigInt(0)//BigInt(1))) ==
              Dict{String,Any}("significand" => "0", "exponent2" => 0)
        @test WP.require_radius_bound(enclosure, "synthetic rational") === nothing
        wide = Nemo.ball(RUNTIME.real(1), arb_rational_value(BigInt(1)//(BigInt(2)^100)))
        @test_throws WP.Step2aError WP.require_radius_bound(wide, "synthetic wide ball")

        @test WP.checked_ratio(RUNTIME; w_nlo=RUNTIME.real(2), w_lo=RUNTIME.real(1),
                               argument="interior") == RUNTIME.real(2)
        @test_throws WP.Step2aError WP.checked_ratio(
            RUNTIME; w_nlo=RUNTIME.real(1), w_lo=RUNTIME.real(0), argument="interior")
        @test_throws WP.Step2aError WP.checked_ratio(
            RUNTIME; w_nlo=RUNTIME.real(-1), w_lo=RUNTIME.real(1), argument="boundary")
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
            row_parser = bytes -> synthetic_rows(bytes)
            point_builder = rows -> synthetic_points(rows)
            status = WP.main(
                synthetic_main_args(case);
                config=WP.ProgramConfig(case.spec_sha, case.sample_sha, 1),
                runtime_loader=() -> RUNTIME,
                sample_parser=row_parser,
                point_builder,
                evaluator=synthetic_evaluator,
            )
            @test status == 0
            record_text = String(read(joinpath(case.output_dir, "run-record.json")))
            @test occursin("\"status\":\"COMPLETE\"", record_text)
            @test occursin("\"completed_count\":1", record_text)
            @test occursin("\"erratum_sha256\":\"$(WP.ERRATUM_SHA256)\"", record_text)
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "bad-alpha")
            status = WP.main(
                synthetic_main_args(case; alpha_low="0.02");
                config=WP.ProgramConfig(case.spec_sha, case.sample_sha, 1),
                runtime_loader=() -> RUNTIME,
            )
            record_text = String(read(joinpath(case.output_dir, "run-record.json")))
            @test status == 2
            @test occursin("\"status\":\"PREENTRY_FAILED\"", record_text)
            @test occursin("\"termination_cause\":\"ALPHA_LOW_MISMATCH\"", record_text)
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "bad-sample")
            write(case.sample, "modified synthetic sample\n")
            status = WP.main(
                synthetic_main_args(case);
                config=WP.ProgramConfig(case.spec_sha, case.sample_sha, 1),
                runtime_loader=() -> RUNTIME,
            )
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
            status = WP.main(
                synthetic_main_args(case);
                config=WP.ProgramConfig(case.spec_sha, case.sample_sha, 1),
                runtime_loader=() -> RUNTIME,
            )
            @test status == 2
            @test read(sentinel, String) == "synthetic sentinel\n"
            @test !isfile(joinpath(case.output_dir, "run-record.json"))
        end

        mktempdir() do temp
            case = make_synthetic_case(joinpath(temp, "case"), "wrong-location")
            invalid = joinpath(case.root, "other", case.run_id)
            status = WP.main(
                synthetic_main_args(case; output_dir=invalid);
                config=WP.ProgramConfig(case.spec_sha, case.sample_sha, 1),
                runtime_loader=() -> RUNTIME,
            )
            @test status == 2
            @test !ispath(invalid)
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
