"""Bounded h11 sampling policy for the independent relic verifier.

The production relic calculation is not in this file.  This control-plane
helper owns only the high-h11 bin labels and the observed endpoint values used
by the grandfathered Python verifier.  It accepts a comma-separated list of
distinct input h11 values and emits tab-separated records so it can run with a
plain Julia installation (no package or Python dependency).
"""

const LEGACY_H11_MAX = 50

function h11_bin(h11::Int)
    h11 > LEGACY_H11_MAX || throw(ArgumentError("h11_bin is for h11 > 50"))
    lower = LEGACY_H11_MAX + 1 + 50 * div(h11 - (LEGACY_H11_MAX + 1), 50)
    return "$(lower)-$(lower + 49)"
end

function sampling_policy(values::Vector{Int})
    h11s = sort(unique(values))
    high = filter(>(LEGACY_H11_MAX), h11s)
    labels = Dict{Int, String}(h11 => h11_bin(h11) for h11 in high)
    isempty(high) && return labels, Int[]
    endpoint_h11s = Int[maximum(high)]
    491 in high && endpoint_h11s[1] != 491 && push!(endpoint_h11s, 491)
    return labels, endpoint_h11s
end

function policy(values::Vector{Int})
    labels, endpoint_h11s = sampling_policy(values)
    for h11 in sort!(collect(keys(labels)))
        println("BIN\t", h11, '\t', labels[h11])
    end
    println("ENDPOINTS\t", join(endpoint_h11s, ','))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && throw(ArgumentError("usage: verifier_sampling.jl H11[,H11,...]"))
    values = try
        parse.(Int, filter(!isempty, split(ARGS[1], ',')))
    catch err
        throw(ArgumentError("H11 list must contain integers: $(err)"))
    end
    policy(values)
end
