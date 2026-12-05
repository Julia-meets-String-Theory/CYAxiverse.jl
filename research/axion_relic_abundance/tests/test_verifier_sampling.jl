using JSON, Test

include(joinpath(@__DIR__, "..", "engine", "relic", "verifier_sampling.jl"))

@testset "bounded high-h11 verifier policy" begin
    @test h11_bin(51) == "51-100"
    @test h11_bin(100) == "51-100"
    @test h11_bin(101) == "101-150"
    @test h11_bin(451) == "451-500"
    @test h11_bin(500) == "451-500"
    @test h11_bin(501) == "501-550"

    labels, endpoints = sampling_policy([51, 100, 101, 184])
    @test labels[51] == "51-100"
    @test labels[184] == "151-200"
    @test endpoints == [184]

    labels, endpoints = sampling_policy([451, 491])
    @test labels[491] == "451-500"
    @test endpoints == [491]
end

@testset "actual extended verifier witness report" begin
    fixture = get(ENV, "CYAX_VERIFIER_HIGH_FIXTURE", "")
    if isempty(fixture)
        # The public-fixture replay is opt-in because its generated tables are
        # intentionally not part of the source tree.
        @test true
    else
        repo = normpath(joinpath(@__DIR__, ".."))
        python = get(ENV, "CYAX_VERIFIER_PYTHON", Sys.which("python3"))
        config = joinpath(fixture, "run_config.json")
        verifier = joinpath(repo, "engine", "relic", "04_verify_relic_outputs.py")
        cmd = setenv(`$python -B $verifier $fixture`, "SHOROQ_RELIC_CONFIG" => config,
                     "JULIA_ANALYSIS" => get(ENV, "JULIA_ANALYSIS", Sys.which("julia")))
        run(cmd)
        report = JSON.parsefile(joinpath(fixture, "validation", "production_verification.json"))
        @test report["all_pass"]
        for scenario in keys(report["B_geometries"])
            witnesses = report["B_geometries"][scenario]["sampled_geometry_witnesses"]
            @test any(w -> w["h11"] == 491 && w["geometry_id"] != "", witnesses)
            @test all(haskey(w, "h11") && haskey(w, "geometry_id") for w in witnesses)
        end
    end
end
