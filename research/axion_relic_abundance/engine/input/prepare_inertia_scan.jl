using JSON

function prepare_scan(list, directory, output)
    spectra = JSON.parsefile(list)["spectra"]
    open(output, "w") do io
        println(io, "h11\tposition\tfrst")
        seen = Set{String}()
        for entry in spectra
            validation = get(entry, "vacuum_validation", nothing)
            validation isa AbstractDict && get(validation, "state", "") == "VERIFY" || continue
            source = abspath(dirname(list), entry["path"])
            parts = splitpath(dirname(source))
            id = get(entry, "geometry_id", nothing)
            if isnothing(id) || isempty(id)
                length(parts) >= 3 || error("cannot infer geometry_id from $source")
                id = join(parts[end-2:end], '/')
            end
            m = match(r"^h11_(\d{3})/np_(\d{7})/cy_(\d{7})$", id)
            isnothing(m) && error("invalid geometry_id $id")
            id in seen && error("duplicate geometry_id $id")
            push!(seen, id)
            link = joinpath(directory, id, "cyax.h5")
            mkpath(dirname(link))
            symlink(source, link)
            println(io, join(parse.(Int, m.captures), '\t'))
        end
        println(length(seen), " geometries to verify")
    end
end

prepare_scan(ARGS...)
