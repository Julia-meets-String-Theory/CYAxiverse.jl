"""Bounded h11 sampling policy for the independent relic verifier.

The production relic calculation is not in this file. This control-plane
helper owns the high-h11 bin labels and deterministic geometry witness
selection used by the grandfathered Python verifier. It accepts geometry rows
on stdin and emits tab-separated records so it can run with a plain Julia
installation (no package or Python dependency).
"""

const LEGACY_H11_MAX = 50

struct GeometryRecord
    geometry_id::String
    h11::Int
    number_of_modes::Int
end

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

function geometry_policy(rows::Vector{GeometryRecord})
    isempty(rows) && throw(ArgumentError("geometry witness input is empty"))
    ids = getfield.(rows, :geometry_id)
    length(unique(ids)) == length(ids) || throw(ArgumentError("geometry witness input has duplicate geometry_id"))
    any(isempty, ids) && throw(ArgumentError("geometry witness input has an empty geometry_id"))
    any(r -> r.number_of_modes < 0, rows) && throw(ArgumentError("geometry witness input has a negative mode count"))
    labels, endpoint_h11s = sampling_policy(getfield.(rows, :h11))
    witnesses = Tuple{String, Int, String, Int}[]
    for h11 in endpoint_h11s
        candidates = [r for r in rows if r.h11 == h11 && r.number_of_modes > 0]
        isempty(candidates) && (candidates = [r for r in rows if r.h11 == h11])
        isempty(candidates) && throw(ArgumentError("no geometry witness for endpoint h11=$(h11)"))
        sort!(candidates, by = r -> r.geometry_id)
        r = candidates[1]
        push!(witnesses, ("endpoint", h11, r.geometry_id, r.number_of_modes))
    end
    zero_rows = [r for r in rows if r.number_of_modes == 0]
    if !isempty(zero_rows)
        sort!(zero_rows, by = r -> (-r.h11, r.geometry_id))
        r = zero_rows[1]
        push!(witnesses, ("zero", r.h11, r.geometry_id, r.number_of_modes))
    end
    return labels, endpoint_h11s, witnesses
end

function print_policy(io::IO, labels, endpoint_h11s, witnesses)
    for h11 in sort!(collect(keys(labels)))
        println(io, "BIN\t", h11, '\t', labels[h11])
    end
    println(io, "ENDPOINTS\t", join(endpoint_h11s, ','))
    for (role, h11, geometry_id, number_of_modes) in witnesses
        println(io, "WITNESS\t", role, '\t', h11, '\t', geometry_id, '\t', number_of_modes)
    end
    return nothing
end

function print_policy(labels, endpoint_h11s, witnesses)
    print_policy(stdout, labels, endpoint_h11s, witnesses)
end

function parse_geometry_rows(text::String)
    rows = GeometryRecord[]
    for (line_number, line) in enumerate(split(chomp(text), '\n'))
        isempty(line) && continue
        fields = split(line, '\t'; keepempty = true)
        length(fields) == 3 || throw(ArgumentError("geometry witness line $(line_number) must have 3 tab-separated fields"))
        push!(rows, GeometryRecord(fields[1], parse(Int, fields[2]), parse(Int, fields[3])))
    end
    return rows
end

function policy(values::Vector{Int})
    labels, endpoint_h11s = sampling_policy(values)
    print_policy(labels, endpoint_h11s, Tuple{String, Int, String, Int}[])
    return nothing
end

function geometry_policy_cli()
    labels, endpoint_h11s, witnesses = geometry_policy(parse_geometry_rows(read(stdin, String)))
    print_policy(labels, endpoint_h11s, witnesses)
    return nothing
end

function validate_response(rows::Vector{GeometryRecord}, response::String)
    labels, endpoint_h11s, witnesses = geometry_policy(rows)
    io = IOBuffer()
    print_policy(io, labels, endpoint_h11s, witnesses)
    response == String(take!(io)) || throw(ArgumentError("received policy response is not the canonical Julia response"))
    return nothing
end

function validate_response_cli()
    parts = split(read(stdin, String), "\n--RESPONSE--\n"; limit = 2)
    length(parts) == 2 || throw(ArgumentError("validation input is missing the response separator"))
    validate_response(parse_geometry_rows(String(parts[1])), String(parts[2]))
    println("VALID")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 1 && ARGS[1] == "--geometry-rows"
        geometry_policy_cli()
    elseif length(ARGS) == 1 && ARGS[1] == "--validate-response"
        validate_response_cli()
    else
        isempty(ARGS) && throw(ArgumentError("usage: verifier_sampling.jl H11[,H11,...] | --geometry-rows"))
        values = try
            parse.(Int, filter(!isempty, split(ARGS[1], ',')))
        catch err
            throw(ArgumentError("H11 list must contain integers: $(err)"))
        end
        policy(values)
    end
end
