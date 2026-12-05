using JSON

function split_scan(list, directory, workers)
    header, rows... = readlines(list)
    count = parse(Int, workers)
    count > 0 || error("WORKERS must be positive")
    for worker in 1:count
        open(joinpath(directory, "chunk_$(worker - 1).tsv"), "w") do io
            println(io, header)
            foreach(row -> println(io, row), rows[worker:count:end])
        end
    end
end

function collect_scan(list, directory, workers, output, repairs)
    ids = map(readlines(list)[2:end]) do line
        fields = parse.(Int, split(line, '\t'))
        (fields[1], fields[2], get(fields, 3, 1))
    end
    records = Dict{NTuple{3,Int},String}()
    tachyons = Set{NTuple{3,Int}}()
    for worker in 1:parse(Int, workers)
        for line in eachline(joinpath(directory, "scan_$(worker - 1).jsonl"))
            row = JSON.parse(line)
            id = (row["h11"], row["position"], get(row, "frst", 1))
            haskey(row, "error") && error("inertia scan failed for $id")
            haskey(records, id) && error("duplicate inertia record for $id")
            records[id] = line
            row["inertia_below_minus_H0"] > 0 && push!(tachyons, id)
        end
    end
    length(records) == length(ids) && Set(ids) == keys(records) || error("inertia scan incomplete")
    open(output, "w") do io
        foreach(id -> println(io, records[id]), ids)
    end
    open(repairs, "w") do io
        println(io, "h11\tposition")
        for id in ids
            id in tachyons && id[3] == 1 && println(io, id[1], '\t', id[2])
        end
    end
    println(length(ids), " geometries scanned, ", length(tachyons), " with tachyonic directions")
end

function corrected_records(manifest, output, work)
    open(output, "w") do io
        println(io, "geometry_id\th11\tposition\tspectrum_source")
        for r in JSON.parsefile(manifest)["geometries"]
            r["status"] == "VACUUM_CORRECTED" || continue
            println(io, join((r["geometry_id"], r["h11"], r["position"], joinpath(work, r["spectrum_source"])), '\t'))
        end
    end
end

function verify_corrected(path)
    rows = JSON.parse.(readlines(path))
    !isempty(rows) && all(r -> r["pass"] === true, rows) || error("corrected spectrum validation failed")
    println(length(rows), " corrected spectra passed")
end

commands = Dict("split" => split_scan, "collect" => collect_scan, "corrected" => corrected_records,
                "verify" => verify_corrected)
commands[first(ARGS)](ARGS[2:end]...)
