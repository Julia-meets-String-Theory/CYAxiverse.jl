# Compare the deterministic outputs of two completed examples/minimal runs.
using CSV, JSON, SHA
using Test

function verify_example(work)
    tables = joinpath(work, "relic", "tables")
    @test JSON.parsefile(joinpath(tables, "output_validation.json"))["all_pass"]
    @test JSON.parsefile(joinpath(work, "relic", "validation", "production_verification.json"))["all_pass"]
    ids = Set(["h11_009/np_0000001/cy_0000001", "h11_015/np_0000001/cy_0000001"])
    for label in ("5MeV", "1e4GeV", "1e10GeV")
        modes = CSV.File(joinpath(tables, "master_modes_$label.csv"))
        @test Set(modes.geometry_id) == ids
        @test length(modes) == 7
    end
end

function compare_minimal(left, right)
    @testset "Minimal fixture cross-version replay" begin
        verify_example(left)
        verify_example(right)
        files = [joinpath("relic", "tables", "$(table)_$(label).csv")
                 for table in ("geometry_abundance_validity", "geometry_summary", "h11_summary", "master_modes")
                 for label in ("5MeV", "1e4GeV", "1e10GeV")]
        push!(files, joinpath("final_analysis", "theta", "theta_population.csv"))
        for population in ("theta", "theta_sensitivity_partial_validity")
            push!(files, joinpath("final_analysis", population, "theta_exact_overlap_intervals.csv"))
        end
        for file in files
            @testset "$file" begin
                @test open(sha256, joinpath(left, file)) == open(sha256, joinpath(right, file))
            end
        end
    end
end

length(ARGS) == 2 || error("usage: compare_minimal_runs.jl JULIA_184_WORK JULIA_112_WORK")
compare_minimal(ARGS...)
