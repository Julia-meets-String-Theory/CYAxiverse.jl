using CSV
using JSON

function write_summary(name, path, count, entries...)
    n = parse(Int, count)
    length(entries) == 2n || error("expected $n names and statuses")
    names, statuses = entries[1:n], entries[n+1:end]
    result = Dict{String,Any}(
        "test" => name,
        "checks" => [Dict("check" => label, "status" => status) for (label, status) in zip(names, statuses)],
        "n_pass" => sum(==("PASS"), statuses),
        "n_fail" => sum(==("FAIL"), statuses),
    )
    name == "regression_full" && (result["n_skipped"] = sum(==("SKIPPED"), statuses))
    ok = all(==("PASS"), statuses)
    result["verdict"] = ok ? "PASS" : "FAIL"
    open(io -> JSON.print(io, result, 1), path, "w")
    println(name, " ", result["verdict"], " -> ", path)
    return ok
end

function subset_manifest(source, output, h, n)
    data = JSON.parsefile(source)
    filter!(p -> p["h11"] == parse(Int, h) && p["unified_position"] <= parse(Int, n), data["polytopes"])
    open(io -> JSON.print(io, data), output, "w")
    return true
end

function expected_tachyons(scan, status)
    accepted = Set((r.h11, r.polytope_index) for r in CSV.File(status) if r.status == "accepted")
    n = count(eachline(scan)) do line
        r = JSON.parse(line)
        (r["h11"], r["position"]) in accepted && r["inertia_below_minus_H0"] > 0
    end
    println(n)
    return true
end

function compare_metadata(a, b)
    old, new = JSON.parsefile(a), JSON.parsefile(b)
    different = filter(k -> get(old, k, nothing) != get(new, k, nothing), union(keys(old), keys(new)))
    println("run_metadata keys differing: ", sort(collect(different)))
    label = ("kinetic_normalization" => "legacy_c_half", "kinetic_normalization_inferred" => true)      # added by CYAX-0232 (historical spectra)
    return issubset(different, ["script", "script_sha256", "config", "config_sha256", "mode_table", first.(label)...]) &&
        all(new[k] == v for (k, v) in label)
end

function compare_verification(a, b)
    old, new = JSON.parsefile(a), JSON.parsefile(b)
    return all(k -> old[k] == new[k], ["C_full", "B_sample", "B_geometries"])
end

function frozen_validity(directory)
    for label in ["5MeV", "1e4GeV", "1e10GeV"]
        classes = CSV.File(joinpath(directory, "geometry_abundance_validity_$label.csv")).abundance_validity
        length(classes) == 4491 && count(==("EVALUATED_POSITIVE"), classes) == 4162 &&
            count(==("PARTIAL_VALIDITY"), classes) == 329 || return false
    end
    return true
end

function sensitivity_summary(a, b)
    new = JSON.parsefile(b)
    return pop!(new, "population", nothing) == "SENSITIVITY_INCLUDING_PARTIAL_VALIDITY" && new == JSON.parsefile(a)
end

function sensitivity_crosscheck(a, b)
    old, new = JSON.parsefile(a), JSON.parsefile(b)
    return old["theta"] == new["theta"] && old["new6"] == new["new6"] &&
        all(r -> r["agree"] === true, values(new["census"]))
end

function primary_counts(path)
    scenarios = JSON.parsefile(path)["scenarios"]
    return all([("5MeV", 25), ("1e4GeV", 40), ("1e10GeV", 29)]) do (label, n)
        row = scenarios[label]
        row["primary"]["n_geometries"] == 4162 && row["sensitivity_partial_validity"]["n_geometries"] == 4491 &&
            row["excluded_not_evaluated"]["n_geometries"] == 0 && row["primary"]["N_tight_max"] == n
    end
end

function subset_states(path)
    row = JSON.parsefile(path)["summary"]
    return row["by_vacuum_validation"] == Dict("VERIFIED_THETA0_INERTIA" => 20, "DOCUMENTED_EXTERNAL" => 3,
        "TACHYONIC_AT_THETA0" => 1, "UNVERIFIED" => 1) && row["excluded_geometries"] == 2
end

checks = Dict("summary" => write_summary, "subset-manifest" => subset_manifest, "tachyons" => expected_tachyons,
              "metadata" => compare_metadata, "verification" => compare_verification, "validity" => frozen_validity,
              "sensitivity-summary" => sensitivity_summary, "sensitivity-crosscheck" => sensitivity_crosscheck,
              "primary-counts" => primary_counts, "subset-states" => subset_states)
exit(checks[first(ARGS)](ARGS[2:end]...) ? 0 : 1)
