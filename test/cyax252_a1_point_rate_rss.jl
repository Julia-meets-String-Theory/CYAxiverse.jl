# Synthetic point-rate input memory check. Requires CYAX252_STEP3_TMPDIR.
using Test, Nemo, SHA, Dates, InteractiveUtils
include("cyax252_a1_load_helpers.jl")
load_cyax252_a1_test_helpers!()

function a1_point_rate_batch!(inputs, factors, start_call, count)
    checksum = 0
    nrows = length(inputs.rows)
    npoints = length(inputs.mu_points)
    for call in start_call:(start_call + count - 1)
        point_index = 1 + mod(call - 1, npoints)
        row_index = 1 + mod(call - 1, nrows)
        point = inputs.mu_points[point_index]
        row = inputs.rows[row_index]
        key = A1S3.mu_key_for(inputs.mu_keys, point.mu25_ev25)
        value = A1H._point_rate_input(point.mu25_ev25, row.spin, row.mass_msun;
            mu_key=key, mu_point=point, row_id=row.row_id,
            rate_factors=factors[row_index])
        checksum += value.row_id
    end
    return checksum
end

inputs = synthetic_a1_end_to_end_inputs()
factors = [A1H._a1_point_rate_factors(row.mass_msun) for row in inputs.rows]
rateinput_bytes(value) = A1S3._canonical_json_bytes(Dict(
    String(field) => A1H._json_safe(getfield(value, field))
    for field in fieldnames(typeof(value))))
for index in (1, 17, 111, 1822)
    point = inputs.mu_points[1 + mod(index - 1, length(inputs.mu_points))]
    row = inputs.rows[index]
    key = A1S3.mu_key_for(inputs.mu_keys, point.mu25_ev25)
    checked = A1H._point_rate_input(point.mu25_ev25, row.spin, row.mass_msun;
        mu_key=key, mu_point=point, row_id=row.row_id)
    factored = A1H._point_rate_input(point.mu25_ev25, row.spin, row.mass_msun;
        mu_key=key, mu_point=point, row_id=row.row_id, rate_factors=factors[index])
    @test rateinput_bytes(checked) == rateinput_bytes(factored)
end

a1_point_rate_batch!(inputs, factors, 1, 2_000)
GC.gc(true); GC.gc(true); yield()
peak_start = Sys.maxrss()
println("factored_peak_rss_before_batches_bytes=", peak_start)
for batch in 1:10
    start_call = 2_001 + (batch - 1) * 1_000
    checksum = a1_point_rate_batch!(inputs, factors, start_call, 1_000)
    GC.gc(true); GC.gc(true); yield()
    peak = Sys.maxrss()
    println("batch=", batch, " input_calls=1000 peak_rss_bytes=", peak,
        " peak_growth_bytes=", peak - peak_start, " checksum=", checksum)
end
