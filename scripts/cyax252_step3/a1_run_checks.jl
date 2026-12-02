if !isdefined(@__MODULE__, :Cyax252A1Harness)
    include(joinpath(@__DIR__, "a1_harness.jl"))
end

if abspath(PROGRAM_FILE) == @__FILE__
    status = try
        Cyax252A1Harness.grant2_main()
    catch err
        showerror(stderr, err)
        println(stderr)
        2
    end
    exit(status)
end
