using HDF5
using JSON
using SHA
using Printf

struct FixtureMode
    index::Int
    log10_mass_eV::Float64
    log10_f_pert_GeV::Float64
end

struct FixtureGeometry
    geometry_id::String
    h11::Int
    position::Int
    modes::Vector{FixtureMode}
end

function _geometry_id(h11, position)
    return @sprintf("h11_%03d/np_%07d/cy_0000001", h11, position)
end

function _one_mode(h11; offset = 0)
    return [FixtureMode(h11 - 1, 2.0 + 0.01 * offset, 13.0 + 0.01 * (h11 % 5))]
end

function _review_geometry_set(kind)
    historical = [4, 9, 10, 11, 20, 21, 30, 31, 40, 41, 44, 46, 48, 49, 50]
    high = [51, 100, 101, 451, 455, 459, 465, 472, 477, 481, 487]
    geometries = FixtureGeometry[]
    for h11 in historical
        push!(geometries, FixtureGeometry(_geometry_id(h11, 2), h11, 2, _one_mode(h11)))
    end
    for h11 in high
        push!(geometries, FixtureGeometry(_geometry_id(h11, 3), h11, 3, _one_mode(h11; offset = 1)))
    end
    if kind == :present
        push!(geometries, FixtureGeometry(_geometry_id(483, 4), 483, 4, FixtureMode[]))
        push!(geometries, FixtureGeometry(_geometry_id(491, 1), 491, 1, FixtureMode[]))
        push!(geometries, FixtureGeometry(_geometry_id(491, 6), 491, 6,
                                           [FixtureMode(489, -20.0, 16.0), FixtureMode(490, 2.0, 13.5)]))
    elseif kind == :absent
        push!(geometries, FixtureGeometry(_geometry_id(483, 4), 483, 4, FixtureMode[]))
    elseif kind == :zero_only
        empty!(geometries)
        push!(geometries, FixtureGeometry(_geometry_id(491, 1), 491, 1, FixtureMode[]))
    else
        throw(ArgumentError("unknown high-h11 fixture kind: $kind"))
    end
    return geometries
end

function _rewrite_spectrum!(path, geometry)
    h5open(path, "r+") do file
        physical = file["spectrum/physical"]
        modes = geometry.modes
        masses = [mode.log10_mass_eV for mode in modes]
        fpert = [mode.log10_f_pert_GeV for mode in modes]
        for name in ("m", "fpert_log10", "lambda_self_log10", "lambda_self_sign", "mode_indices")
            HDF5.delete_object(physical, name)
        end
        physical["m"] = masses
        physical["fpert_log10"] = fpert
        physical["lambda_self_log10"] = 2 .* (masses .- 9 .- fpert)
        physical["lambda_self_sign"] = ones(Int, length(modes))
        physical["mode_indices"] = [mode.index for mode in modes]
        HDF5.delete_object(physical, "metadata/h11")
        physical["metadata/h11"] = geometry.h11
        HDF5.delete_object(physical, "metadata/polytope")
        physical["metadata/polytope"] = geometry.position
        HDF5.delete_object(file, "cytools/geometric/h11")
        file["cytools/geometric/h11"] = geometry.h11
    end
end

function _synthetic_notice(parent)
    path = joinpath(parent, "SYNTHETIC_NOTICE.txt")
    write(path, "Synthetic high-h11 verifier control fixture; no physical geometry claim.\n")
    return path
end

function _spectra_entry(path, evidence, evidence_sha)
    return Dict{String,Any}(
        "path" => path,
        "vacuum_validation" => Dict{String,Any}(
            "state" => "DOCUMENTED_EXTERNAL", "method" => "bounded synthetic verifier control",
            "reference" => "tests/external_acceptance", "evidence" => [Dict("path" => evidence, "sha256" => evidence_sha)]))
end

"""
    Copy the shipped genuine spectrum and rewrite only its synthetic metadata and
    mode arrays.  The returned paths are consumed by the public stage runners.
"""
function write_high_h11_inputs(parent, kind::Symbol, repo)
    input_root = joinpath(parent, String(kind) * "_inputs")
    mkpath(input_root)
    baseline = joinpath(repo, "tests", "external_acceptance", "data", "h11_015", "np_0000001", "cy_0000001", "cyax.h5")
    evidence = _synthetic_notice(input_root)
    evidence_sha = bytes2hex(SHA.sha256(read(evidence)))
    entries = Any[]
    for geometry in _review_geometry_set(kind)
        path = joinpath(input_root, "spectra", split(geometry.geometry_id, '/')..., "cyax.h5")
        mkpath(dirname(path))
        cp(baseline, path; force = true)
        _rewrite_spectrum!(path, geometry)
        push!(entries, _spectra_entry(path, evidence, evidence_sha))
    end
    list_path = joinpath(input_root, "spectra_list.json")
    open(list_path, "w") do io
        JSON.print(io, Dict("schema" => "cyaxiverse_relic_spectra/1",
                            "vacuum_policy" => Dict("on_unusable" => "refuse"),
                            "spectra" => entries), 2)
    end
    run_path = joinpath(input_root, "run.json")
    open(run_path, "w") do io
        JSON.print(io, Dict("schema" => "cyaxiverse_relic_run/1",
                            "description" => "Synthetic high-h11 verifier control fixture",
                            "scenarios" => [Dict("label" => "5MeV", "T_reh_GeV" => 0.005),
                                             ],
                            "production_run_approved" => false), 2)
    end
    return (; list_path, run_path)
end

function _rewrite_master(transform, path)
    lines = readlines(path)
    header = split(lines[1], ',')
    rows = [split(line, ',') for line in lines[2:end] if !isempty(line)]
    transform(header, rows)
    open(path, "w") do io
        write(io, join(header, ','), '\n')
        for row in rows
            write(io, join(row, ','), '\n')
        end
    end
end

function corrupt_high_h11_identity!(relic)
    path = joinpath(relic, "tables", "master_modes_5MeV.csv")
    _rewrite_master(path) do header, rows
        h = findfirst(==("h11"), header)
        gid = findfirst(==("geometry_id"), header)
        row = findfirst(r -> r[gid] == _geometry_id(491, 6), rows)
        row === nothing && error("present fixture has no nonempty h11=491 geometry")
        rows[row][h] = "490"
    end
    return relic
end

function duplicate_high_h11_mode!(relic)
    path = joinpath(relic, "tables", "master_modes_5MeV.csv")
    _rewrite_master(path) do _, rows
        push!(rows, copy(first(rows)))
    end
    return relic
end
