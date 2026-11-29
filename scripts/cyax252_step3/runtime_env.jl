module Cyax252Step3Runtime

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

"""Route Julia temporary files and the first depot layer to the selected root."""
function prepare_validation_environment!(;
        tmpdir::AbstractString=get(ENV, "CYAX252_STEP3_TMPDIR",
                                   joinpath(REPOSITORY_ROOT, "validation", "tmp")))
    selected_tmpdir = abspath(normpath(String(tmpdir)))
    depot_layer = joinpath(selected_tmpdir, "depot")
    mkpath(depot_layer)
    ENV["CYAX252_STEP3_TMPDIR"] = selected_tmpdir
    ENV["TMPDIR"] = selected_tmpdir

    normalized_depot = normpath(depot_layer)
    filter!(path -> normpath(path) != normalized_depot, Base.DEPOT_PATH)
    pushfirst!(Base.DEPOT_PATH, normalized_depot)
    ENV["JULIA_DEPOT_PATH"] = join(Base.DEPOT_PATH, Sys.iswindows() ? ';' : ':')
    return (tmpdir=selected_tmpdir, depot=normalized_depot)
end

end # module Cyax252Step3Runtime
