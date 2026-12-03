module Cyax252A1LauncherBootstrap
using Dates

const HARNESS_SCHEMA = "cyax-0252-a1-harness-v1"
const WORK_ID = "CYAX-0252-GATE-A1-001"

mutable struct Bootstrap
    grant::String
    run_id::String
    output_root::String
    event_path::String
    events::Vector{Dict{String,Any}}
    sequence::Int
    runtime_started_utc::String
end

_escape(value) = replace(String(value), "\\" => "\\\\", "\"" => "\\\"",
                         "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
_json(value::AbstractString) = string("\"", _escape(value), "\"")
_json(value::Integer) = string(value)

function _append_event!(bootstrap::Bootstrap, phase::String, outcome::String;
                         started_utc=nothing, exit_status=nothing)
    bootstrap.sequence += 1
    event = Dict{String,Any}("schema" => HARNESS_SCHEMA,
        "sequence" => bootstrap.sequence, "grant" => bootstrap.grant,
        "run_id" => bootstrap.run_id, "phase" => phase, "outcome" => outcome,
        "timestamp_utc" => Dates.format(Dates.now(Dates.UTC),
            dateformat"yyyy-mm-ddTHH:MM:SS") * "Z")
    isnothing(started_utc) || (event["started_utc"] = String(started_utc))
    isnothing(exit_status) || (event["exit_status"] = Int(exit_status))
    line = "{" * join((string(_json(key), ":", _json(value))
        for (key, value) in sort!(collect(event); by=first)), ",") * "}\n"
    open(bootstrap.event_path, "a") do io
        write(io, line)
        flush(io)
        ccall(:fsync, Cint, (Base.RawFD,), Base.fd(io)) == 0 ||
            error("unable to sync launcher phase log")
    end
    push!(bootstrap.events, event)
    return event["timestamp_utc"]
end

function _has_symlink(path::String)
    current = abspath(path)
    while true
        islink(current) && return true
        parent = dirname(current)
        parent == current && return false
        current = parent
    end
end

function start(args, grant::String)
    "--help" in args && return nothing
    iseven(length(args)) || return nothing
    options = Dict{String,String}()
    for index in 1:2:length(args)
        key = String(args[index])
        haskey(options, key) && return nothing
        options[key] = String(args[index + 1])
    end
    all(key -> haskey(options, key), ("--run-id", "--output-dir", "--ledger-root")) ||
        return nothing
    run_id, output, ledger = options["--run-id"], options["--output-dir"], options["--ledger-root"]
    occursin(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", run_id) && run_id ∉ (".", "..") ||
        return nothing
    isabspath(output) && isabspath(ledger) || return nothing
    output_root, ledger_root = abspath(normpath(output)), abspath(normpath(ledger))
    isdir(ledger_root) && isdir(dirname(output_root)) || return nothing
    _has_symlink(output_root) && return nothing
    _has_symlink(ledger_root) && return nothing
    relative = relpath(output_root, ledger_root)
    (relative == "." || !(relative == ".." || startswith(relative, string("..", Base.Filesystem.path_separator)))) &&
        return nothing
    ispath(output_root) && return nothing
    mkdir(output_root)
    mkdir(joinpath(output_root, "events"))
    event_path = joinpath(output_root, "events", string(grant, ".jsonl"))
    open(event_path, "w") do io
        flush(io)
        ccall(:fsync, Cint, (Base.RawFD,), Base.fd(io)) == 0 ||
            error("unable to initialize launcher phase log")
    end
    bootstrap = Bootstrap(grant, run_id, output_root, event_path,
                          Dict{String,Any}[], 0, "")
    started = _append_event!(bootstrap, "launcher_start", "STARTED")
    _append_event!(bootstrap, "launcher_start", "COMPLETE"; started_utc=started)
    bootstrap.runtime_started_utc = _append_event!(bootstrap, "runtime_load", "STARTED")
    return bootstrap
end

function runtime_loaded!(bootstrap::Bootstrap)
    _append_event!(bootstrap, "runtime_load", "COMPLETE";
                   started_utc=bootstrap.runtime_started_utc)
    return bootstrap
end

function runtime_failed!(bootstrap::Bootstrap)
    _append_event!(bootstrap, "runtime_load", "FAILED";
                   started_utc=bootstrap.runtime_started_utc)
    started = _append_event!(bootstrap, "exit", "STARTED")
    _append_event!(bootstrap, "exit", "COMPLETE"; started_utc=started, exit_status=2)
    record = Dict{String,Any}("schema" => "cyax-0252-a1-exit-v1",
        "work_id" => WORK_ID, "grant" => 1, "run_id" => bootstrap.run_id,
        "exit_status" => 2, "reason" => "RUNTIME_LOAD_FAILED")
    line = "{" * join((string(_json(key), ":",
        value isa AbstractString ? _json(value) : _json(value))
        for (key, value) in sort!(collect(record); by=first)), ",") * "}\n"
    mkpath(joinpath(bootstrap.output_root, "records"))
    open(joinpath(bootstrap.output_root, "records", "grant1-exit.json"), "w") do io
        write(io, line); flush(io)
        ccall(:fsync, Cint, (Base.RawFD,), Base.fd(io)) == 0 ||
            error("unable to sync runtime failure exit record")
    end
    return nothing
end
end

const CYAX252_A1_BOOTSTRAP = abspath(PROGRAM_FILE) == abspath(@__FILE__) ?
    Cyax252A1LauncherBootstrap.start(ARGS, "grant1") : nothing

if !isdefined(@__MODULE__, :Cyax252A1Harness)
    try
        include(joinpath(@__DIR__, "a1_harness.jl"))
    catch err
        if !isnothing(CYAX252_A1_BOOTSTRAP)
            Cyax252A1LauncherBootstrap.runtime_failed!(CYAX252_A1_BOOTSTRAP)
            showerror(stderr, err)
            println(stderr)
            exit(2)
        end
        rethrow(err)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    bootstrap = CYAX252_A1_BOOTSTRAP
    recorder = if isnothing(bootstrap)
        nothing
    else
        Cyax252A1LauncherBootstrap.runtime_loaded!(bootstrap)
        Cyax252A1Harness.resume_phase_log(bootstrap)
    end
    status = try
        Cyax252A1Harness.grant1_main(ARGS; entrypoint_file=@__FILE__, recorder)
    catch err
        showerror(stderr, err)
        println(stderr)
        isnothing(bootstrap) ? 2 : 1
    end
    exit(status)
end
