# SYNTHETIC CONTROL ONLY. The A1-3 record, all check statuses, exit reason and
# verdict are synthetic and must never be cited as scientific results.
# Full-scale synthetic Grant 2 rehearsal through production evaluators.
# Requires CYAX252_STEP3_TMPDIR and CYAX252_A1_ENFORCE_RSS_GUARD=1.
using Test, Nemo, SHA, Dates, InteractiveUtils
include("cyax252_a1_load_helpers.jl")
load_cyax252_a1_test_helpers!()

const A1_PRODUCTION_REHEARSAL_RSS_LIMIT = 4 * 1024^3
get(ENV, "CYAX252_A1_ENFORCE_RSS_GUARD", "0") == "1" ||
    error("CYAX252_A1_ENFORCE_RSS_GUARD=1 is required")

function synthetic_a1_in_domain_inputs()
    rows = A1S3.WP.SampleRow[]
    for row_id in 1:1_838
        source_id = row_id <= 1_822 ? row_id : row_id - 1_822
        push!(rows, A1S3.WP.SampleRow(row_id,
            aq(10_000 + source_id - 1, 10_000),
            aq(60_000 + 19 * (source_id - 1), 100_000)))
    end
    inputs0 = synthetic_a1_end_to_end_inputs()
    mu_points = A1S3.WP.build_mu_points(rows)
    mu_keys = A1S3.FrozenMuKeyList(A1S3.MuKey[
        A1S3.MuKey(point.mu25_ev25, point.origins, index)
        for (index, point) in enumerate(mu_points)], sha_token('d'),
        "synthetic-mu-key-list")
    replay_mu = aq(27, 10^14)
    replay_key = A1S3.mu_key_for(mu_keys, replay_mu^25)
    identity = A1S3.FROZEN_W_IDENTITIES
    entries = Dict{Tuple{A1BR,Int},A1S3.WBinding}()
    g = A1S3.WP.c13_g_ev_inverse_per_msun()
    low25 = A1BR(A1S3.ALPHA_LOW)^25
    field = Nemo.ArbField(402)
    for point in mu_points, row in rows
        alpha25 = point.mu25_ev25 * (g * row.mass_msun)^25
        alpha25 < low25 || continue
        w_value = field(Nemo.QQ(aq(row.row_id, 10^7)))
        entries[(point.mu25_ev25, row.row_id)] = A1S3.WBinding(:COMPLETE,
            point.mu25_ev25, row.row_id, Tuple(point.origins), w_value, 402,
            identity.run_record_content_sha256,
            identity.run_record_compressed_sha256,
            identity.results_content_sha256,
            identity.results_compressed_sha256)
    end
    w_index = A1S3.FrozenWBindingIndex(entries,
        identity.run_record_content_sha256, identity.results_content_sha256,
        identity.run_record_compressed_sha256,
        identity.results_compressed_sha256, length(entries))
    replay_point = only(filter(point -> point.mu_ev == replay_mu, mu_points))
    return merge(inputs0, (; rows, mu_points, mu_keys, replay_mu, replay_key,
        replay_point, w_index))
end

function rehearsal_grant1(root, inputs)
    mkpath(joinpath(root, "fake-ledger-grant1"))
    context = synthetic_a1_context(root, inputs, :grant1,
        "synthetic-a-i58-grant1")
    callbacks = synthetic_a1_stubs(synthetic_a1_table(), inputs)
    status = A1H._run_grant1!(context;
        kernel_evaluator=callbacks.kernel_evaluator,
        runtime_input_provider=(context, scratch, grant) -> inputs,
        r_table_grid=inputs.r_table_grid)
    status == 0 || error("synthetic Grant 1 setup failed with status $status")
    custody = A1S3.parse_step3_json(read(joinpath(context.output_root,
        "records", "grant1-custody.json")))
    build_record = A1S3.parse_step3_json(read(joinpath(context.output_root,
        "records", "grant1-build.json")))
    return (output_root=context.output_root, custody, build_record)
end

inputs = synthetic_a1_in_domain_inputs()
length(inputs.rows) == 1_838 || error("unexpected synthetic row count")
length(inputs.mu_points) == 111 || error("unexpected synthetic mu-point count")
length(inputs.w_index.entries) == 112_508 ||
    error("unexpected synthetic W-binding count $(length(inputs.w_index.entries))")
all(row -> first(inputs.r_table_grid.spin_axis) <= row.spin <=
        last(inputs.r_table_grid.spin_axis), inputs.rows) ||
    error("synthetic population contains an out-of-domain table spin")
all(row -> minimum(inputs.grid.spin) <= Float64(row.spin) <=
    maximum(inputs.grid.spin), inputs.rows) ||
    error("synthetic population contains an out-of-domain SuperRad spin")
println("synthetic inputs rows=", length(inputs.rows),
    " mu_points=", length(inputs.mu_points),
    " w_bindings=", length(inputs.w_index.entries))
flush(stdout)

root = mktempdir(CYAX252_A1_TMPDIR; cleanup=false)
grant1 = rehearsal_grant1(root, inputs)
Sys.maxrss() <= A1_PRODUCTION_REHEARSAL_RSS_LIMIT ||
    error("Grant 1 setup exceeded the 4 GiB RSS guard")
context = synthetic_a1_grant2_context(root, inputs, grant1,
    "synthetic-a-i58-production-rehearsal")
provider = (context, scratch, grant) -> inputs
real_grid_reference_calls = Ref(0)
synthetic_seam_reference = (alpha, spin, r_g, runtime_inputs) -> begin
    real_reference = A1H._grid_reference(alpha, spin, r_g, runtime_inputs)
    (!isnothing(real_reference) && real_reference.status == :FINITE) ||
        error("real SuperRad grid reference was unavailable during synthetic seam setup")
    real_grid_reference_calls[] += 1
    low = A1H._table_low_rate(context.table, alpha, spin,
        A1S3.PREREGISTERED_NODE_MASS_MSUN)
    isnothing(low) && error("synthetic seam table reference was unavailable")
    (; status=:FINITE, w_eV=low * Nemo.QQ(aq(201, 200)),
       detail=:synthetic_seam_control)
end
calls = Ref(0)
w_hits = Ref(0)
histogram = Dict{Tuple{Symbol,Symbol,Any},Int}()
rate_evaluator = (input, table, runtime_inputs, discrepancy, w_lookup;
                  projection_cache) -> begin
    counting_lookup = (mu25, row) -> begin
        binding = w_lookup(mu25, row)
        if !isnothing(binding)
            w_hits[] += 1
        end
        binding
    end
    result = A1H._production_result(input, table, runtime_inputs,
        discrepancy, counting_lookup; projection_cache)
    calls[] += 1
    key = (result.status, result.source, result.detail)
    histogram[key] = get(histogram, key, 0) + 1
    if calls[] % 500 == 0
        peak = Sys.maxrss()
        peak <= A1_PRODUCTION_REHEARSAL_RSS_LIMIT ||
            error("production rehearsal exceeded 4 GiB peak RSS at call $(calls[])")
    end
    return result
end
metrics = NamedTuple[]
check_metric_hook = (id, elapsed_ns, peak_rss_bytes, live_bytes) -> begin
    peak_rss_bytes <= A1_PRODUCTION_REHEARSAL_RSS_LIMIT ||
        error("production rehearsal exceeded 4 GiB at check $id")
    metric = (check_id=String(id), wall_time_ns=elapsed_ns,
        peak_rss_bytes, post_gc_live_heap_bytes=live_bytes)
    push!(metrics, metric)
    println("metric check=", metric.check_id,
        " wall_s=", round(elapsed_ns / 1e9, digits=2),
        " peak_rss_MB=", round(peak_rss_bytes / 2^20, digits=1),
        " live_heap_MB=", round(live_bytes / 2^20, digits=1),
        " rate_calls=", calls[])
    flush(stdout)
    nothing
end

started = time()
status = A1H._run_grant2!(context; rate_evaluator,
    grid_reference=synthetic_seam_reference,
    runtime_input_provider=provider, check_metric_hook)
total_seconds = time() - started
status == 0 || error("synthetic Grant 2 orchestration returned status $status")
Sys.maxrss() <= A1_PRODUCTION_REHEARSAL_RSS_LIMIT ||
    error("production rehearsal exceeded 4 GiB final peak RSS")
any(key -> key[2] == :low_table, keys(histogram)) ||
    error("production rehearsal did not exercise the low-table branch")
any(key -> key[2] == :superrad_grid, keys(histogram)) ||
    error("production rehearsal did not exercise the SuperRad grid branch")
w_hits[] > 0 || error("production rehearsal did not consume a W binding")
length(metrics) == 9 || error("expected nine per-check metrics, got $(length(metrics))")
real_grid_reference_calls[] == 39 ||
    error("expected 39 real SuperRad seam lookups, got $(real_grid_reference_calls[])")
exit_record = A1S3.parse_step3_json(read(joinpath(context.output_root,
    "records", "grant2-exit.json")))
exit_reason = exit_record["reason"]
exit_reason == "COMPLETED_FAIL" ||
    error("expected synthetic exit reason COMPLETED_FAIL, got $exit_reason")
expected_check_statuses = Dict(
    "A1-1" => "PASS", "A1-3" => "PASS", "A1-2" => "FAIL",
    "A1-4" => "DIAGNOSTIC_FAIL", "A1-5" => "UNGATED",
    "A1-6" => "DIAGNOSTIC_FAIL", "A1-7" => "DIAGNOSTIC_FAIL",
    "A1-8" => "DIAGNOSTIC_PASS", "NB-4" => "DIAGNOSTIC_PASS")
check_path(id) = joinpath(context.output_root, "checks",
    id == "NB-4" ? "NB-4_distinct_coverage_count.json" : string(id, ".json"))
for id in ("A1-1", "A1-3", "A1-2", "A1-4", "A1-5", "A1-6",
           "A1-7", "A1-8", "NB-4")
    path = check_path(id)
    isfile(path) || error("missing synthetic check record $id")
    actual = A1S3.parse_step3_json(read(path))["status"]
    expected = expected_check_statuses[id]
    actual == expected ||
        error("synthetic check $id expected $expected, got $actual")
    println("synthetic check_status ", id, "=", actual)
end
verdict_record = A1S3.parse_step3_json(read(joinpath(context.output_root,
    "records", "grant2-verdict.json")))
verdict_record["harness_result"] == "FAIL" ||
    error("expected synthetic verdict FAIL")
verdict_record["owner_disposition"] == "PENDING" ||
    error("expected synthetic owner disposition PENDING")
verdict_record["joint"]["status"] == "FAIL" ||
    error("expected synthetic joint status FAIL")
verdict_record["joint"]["details"]["closing_check"] == "A1-2" ||
    error("expected synthetic verdict to close on A1-2")
println("synthetic_outcome process_status=", status,
    " exit_reason=", exit_reason, " verdict=", verdict_record["harness_result"],
    " closing_check=", verdict_record["joint"]["details"]["closing_check"])
println("process_status=", status, " elapsed_s=", round(total_seconds, digits=1),
    " peak_rss_MB=", round(Sys.maxrss() / 2^20, digits=1),
    " rate_calls=", calls[], " w_binding_hits=", w_hits[],
    " real_grid_reference_calls=", real_grid_reference_calls[])
println("branch_histogram=", histogram)
flush(stdout)
