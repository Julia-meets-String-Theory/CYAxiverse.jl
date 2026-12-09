"""Load A1 test helper definitions without executing the testsets."""
function load_cyax252_a1_test_helpers!()
    testfile = joinpath(@__DIR__, "cyax252_a1_harness.jl")
    expressions = Meta.parseall(read(testfile, String); filename=testfile)
    for expression in expressions.args
        expression isa LineNumberNode && continue
        if expression isa Expr && expression.head === :macrocall &&
           expression.args[1] === Symbol("@testset")
            continue
        end
        Core.eval(Main, expression)
    end
    return nothing
end
