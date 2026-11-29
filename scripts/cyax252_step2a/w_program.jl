module Cyax252WProgram

using Dates
using SHA
using TOML
using Nemo

export Step2aError, SampleRow, MuPoint, SelectedPair, Runtime,
       parse_sample_bytes, decimal_fraction, c13_g_ev_inverse_per_msun,
       build_mu_points, select_pairs, require_alpha_low, load_runtime,
       mu_from_mu25, nlo_imaginary_frequency, production_carrier,
       checked_ratio, ratio_at, evaluate_pair, execute_pairs, main

const SPEC_SHA256 = "a6a507e696ffb574b0b2cb80f0723188f3e87bb65f09b2cc9275470e3e281f9d"
const ERRATUM_SHA256 = "ea4aa65ad038230eb92affe376aab7c172bf2dc3a867892a92a83da804d2df77"
const SAMPLE_SHA256 = "d2e2f88abcdbd6a545f4c20d071df844b253fefbadcd20bd601734bacbdf1318"
const PAPER_SHA256 = "67081ffa50635449b1728eabcd22fd1de4fb179691e5ddb0c1ffbbb9ef65db83"
const SOURCE_REVISION = "f045872a46329d0536bb0a7a1df8dc1148c2e6fa"
const SOURCE_HASHES = Dict(
    "python/bhsr/bhsr.py" => "f100e35155d08f6c0c451f23e82a12775c48b787964cfe738b80187d2be1fdf5",
    "python/bhsr/kerr_bh.py" => "2d4a923c33df9ea8cd67276035968e156db3221126f49bbdea80d69443e23f0c",
    "python/bhsr/constants.py" => "d89b2dbfc60ea4131686b43fa16beb1b139404825ae8c797537dd951b2227be6",
)
const EXPECTED_JULIA_VERSION = "1.12.6"
const EXPECTED_JULIA_BINARY_SHA256 = "9ad38bea81ecace044a4bdef2a0246dee94cb8a44c9420809cc00f9872651c64"
const EXPECTED_PROJECT_SHA256 = "430d919549a4abdadd7fe1d681271c1dfdb2ee9fac69c5f44ea4f3298f35e17f"
const EXPECTED_MANIFEST_SHA256 = "80648aa2f1ff5d9d8b6296429ad8e0d53eb5deb2a0e8784668e7dab4954713a5"
const EXPECTED_NEMO_VERSION = "0.56.1"
const EXPECTED_NEMO_TREE_SHA1 = "10c4cc66207e5fe215c4fe381d25d1e89269378a"
const EXPECTED_FLINT_VERSION = "301.600.0+0"
const EXPECTED_FLINT_TREE_SHA1 = "2e37c236c0c3e714b540ecc6220e547464845349"
const EXPECTED_FLINT_LIBRARY_SHA256S = Set((
    "880a94b47107fe2c1764fe228c2765bf2bcededa0fdc0a047b16c9a344fb1a71",
    "d4000e5765dee1b6fb92168ac88a6a491c340291e0ef7e547cb99294de51076e",
))
const STARTUP_FILE_OFF = 2
const COMPILED_MODULES_STRICT = 3
const PRECISION_BITS = 402
const DATA_RELATIVE_PATH = "data/samples/M33_X-7_samples.dat"
const EXPECTED_SAMPLE_ROWS = 1838
const SELECTION_CUTOFF = BigInt(1) // BigInt(50)
const RADIUS_LIMIT = BigInt(1) // (BigInt(2)^200)
const ALPHA_LOW_LITERAL = "0.020"
const SCHEMA = "cyax-0252-step2a-w-run-v2"

struct Step2aError <: Exception
    category::String
    message::String
    stage::String
    argument::Union{Nothing,String}
    sign_category::Union{Nothing,String}
    radius_field::Union{Nothing,String}
    completed_fields::Dict{String,Any}
end

Step2aError(category::AbstractString, message::AbstractString;
            stage::AbstractString="preflight",
            argument::Union{Nothing,AbstractString}=nothing,
            sign_category::Union{Nothing,AbstractString}=nothing,
            radius_field::Union{Nothing,AbstractString}=nothing,
            completed_fields::AbstractDict=Dict{String,Any}()) =
    Step2aError(String(category), String(message), String(stage),
                isnothing(argument) ? nothing : String(argument),
                isnothing(sign_category) ? nothing : String(sign_category),
                isnothing(radius_field) ? nothing : String(radius_field),
                Dict{String,Any}(String(k) => v for (k, v) in completed_fields))

Base.showerror(io::IO, err::Step2aError) = print(io, err.message)

struct SignalTermination <: Exception
    signum::Int
end
Base.showerror(io::IO, err::SignalTermination) = print(io, "received signal ", err.signum)

const BigRational = Rational{BigInt}

struct SampleRow
    row_id::Int
    mass_msun::BigRational
    spin::BigRational
end

struct MuPoint
    mu25_ev25::BigRational
    mu_ev::Union{Nothing,BigRational}
    origins::Vector{String}
end
MuPoint(mu25_ev25::BigRational, origins::Vector{String}) =
    MuPoint(mu25_ev25, nothing, origins)

struct SelectedPair
    mu_point::MuPoint
    row::SampleRow
end

struct Runtime
    real::Nemo.ArbField
    complex::Nemo.AcbField
    identity::Dict{String,Any}
end

struct ProgramConfig
    specification_sha256::String
    erratum_sha256::String
    sample_sha256::String
    sample_rows::Int
end

const DEFAULT_CONFIG = ProgramConfig(SPEC_SHA256, ERRATUM_SHA256,
                                     SAMPLE_SHA256, EXPECTED_SAMPLE_ROWS)

function step_error(category, message; stage="entry", argument=nothing,
                    sign_category=nothing, radius_field=nothing,
                    completed_fields=Dict{String,Any}())
    Step2aError(category, message; stage, argument, sign_category, radius_field,
                completed_fields)
end

function sha256_bytes(data::AbstractVector{UInt8})
    bytes2hex(SHA.sha256(data))
end

is_valid_sha256(text::AbstractString) = occursin(r"^[0-9a-f]{64}$", text)

function sha256_file(path::AbstractString)
    try
        open(path, "r") do io
            bytes2hex(SHA.sha256(io))
        end
    catch
        throw(step_error("INPUT_UNAVAILABLE", "an identity-bound file could not be read";
                         stage="preflight"))
    end
end

function verify_file_identity(path::AbstractString, expected::AbstractString, label::AbstractString)
    if !is_valid_sha256(expected)
        throw(step_error("INVALID_IDENTITY_RECORD",
                         string(label, " expected SHA-256 must contain 64 lowercase hex digits");
                         stage="preflight"))
    end
    data = try
        read(path)
    catch
        throw(step_error("INPUT_UNAVAILABLE", string(label, " could not be read");
                         stage="preflight"))
    end
    observed = sha256_bytes(data)
    observed == expected ||
        throw(step_error("IDENTITY_MISMATCH", string(label, " SHA-256 mismatch");
                         stage="preflight"))
    return data
end

function decimal_fraction(token::AbstractString; label::AbstractString="value")
    text = String(token)
    occursin(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$", text) ||
        throw(step_error("INVALID_DECIMAL", string(label, " is not a finite decimal token");
                         stage="preflight"))
    sign = startswith(text, "-") ? -1 : 1
    unsigned = startswith(text, "-") || startswith(text, "+") ? text[2:end] : text
    parts = split(unsigned, r"[eE]"; limit=2)
    mantissa = parts[1]
    exponent = length(parts) == 2 ? tryparse(Int, parts[2]) : 0
    (exponent === nothing || abs(exponent) > 10000) &&
        throw(step_error("INVALID_DECIMAL", string(label, " has an unsupported decimal exponent");
                         stage="preflight"))
    point = findfirst(==('.'), mantissa)
    fractional_digits = isnothing(point) ? 0 : length(mantissa) - point
    digits = replace(mantissa, "." => "")
    isempty(digits) && throw(step_error("INVALID_DECIMAL", string(label, " is not a finite decimal token");
                                        stage="preflight"))
    numerator = BigInt(sign) * parse(BigInt, digits)
    scale = fractional_digits - exponent
    return scale <= 0 ? (numerator * BigInt(10)^(-scale)) // BigInt(1) :
                        numerator // (BigInt(10)^scale)
end

function parse_sample_bytes(data::AbstractVector{UInt8})
    all(byte -> byte <= 0x7f, data) ||
        throw(step_error("NON_ASCII_INPUT", "sample file is not ASCII"; stage="preflight"))
    text = String(copy(data))
    rows = SampleRow[]
    for (line_number, line) in enumerate(split(text, '\n'))
        stripped = strip(line)
        (isempty(stripped) || startswith(lstrip(line), "#")) && continue
        tokens = split(stripped)
        length(tokens) == 2 ||
            throw(step_error("INVALID_ROW", string("data line ", line_number,
                                                    " must contain exactly two tokens");
                             stage="preflight"))
        mass = decimal_fraction(tokens[1]; label=string("mass on line ", line_number))
        spin = decimal_fraction(tokens[2]; label=string("spin on line ", line_number))
        mass > 0 ||
            throw(step_error("INVALID_MASS", string("mass on line ", line_number, " must be positive");
                             stage="preflight"))
        (spin >= 0 && spin < 1) ||
            throw(step_error("INVALID_SPIN", string("spin on line ", line_number,
                                                    " must satisfy 0 <= a* < 1");
                             stage="preflight"))
        push!(rows, SampleRow(length(rows) + 1, mass, spin))
    end
    isempty(rows) &&
        throw(step_error("EMPTY_SAMPLE", "sample contains no data rows"; stage="preflight"))
    return rows
end

function c13_g_ev_inverse_per_msun()
    msol_kg = decimal_fraction("1.99841e30")
    ev_per_kg = decimal_fraction("1.782622e-36")
    planck_mass_ev = BigInt(10)^9 * decimal_fraction("1.220890e19")
    return (msol_kg / ev_per_kg) / (planck_mass_ev * planck_mass_ev)
end

power_of_ten(exponent::Integer) =
    exponent >= 0 ? (BigInt(10)^exponent) // BigInt(1) :
                    BigInt(1) // (BigInt(10)^(-exponent))

function merge_mu_points(entries)
    exact_mus = Dict{BigRational,Union{Nothing,BigRational}}()
    origins = Dict{BigRational,Set{String}}()
    for (key, mu_ev, origin) in entries
        key > 0 ||
            throw(step_error("INVALID_MU_KEY", "mu^25 keys must be positive"; stage="preflight"))
        if !isnothing(mu_ev)
            mu_ev > 0 && mu_ev^25 == key ||
                throw(step_error("INVALID_MU_KEY", "exact mu does not match its mu^25 key";
                                 stage="preflight"))
        end
        previous = get(exact_mus, key, nothing)
        if !isnothing(previous) && !isnothing(mu_ev) && previous != mu_ev
            throw(step_error("INVALID_MU_KEY", "one mu^25 key has conflicting exact mu values";
                             stage="preflight"))
        end
        if !haskey(exact_mus, key) || (isnothing(previous) && !isnothing(mu_ev))
            exact_mus[key] = mu_ev
        end
        push!(get!(origins, key, Set{String}()), origin)
    end
    return [MuPoint(key, exact_mus[key], sort!(collect(origins[key])))
            for key in sort!(collect(keys(origins)))]
end

function build_mu_points(rows::AbstractVector{SampleRow})
    isempty(rows) &&
        throw(step_error("EMPTY_SAMPLE", "cannot build mu points without sample rows";
                         stage="preflight"))
    entries = Tuple{BigRational,Union{Nothing,BigRational},String}[]
    for j in 0:100
        mu_ev = j % 25 == 0 ? power_of_ten((j - 350) ÷ 25) : nothing
        mu25_ev25 = isnothing(mu_ev) ? power_of_ten(j - 350) : mu_ev^25
        push!(entries, (mu25_ev25, mu_ev, string("grid:j=", j)))
    end
    replay_mu = decimal_fraction("2.7e-13")
    push!(entries, (replay_mu^25, replay_mu, "replay:mu=2.7e-13-eV"))

    masses = sort!([row.mass_msun for row in rows])
    middle_left = masses[(length(masses) - 1) ÷ 2 + 1]
    middle_right = masses[length(masses) ÷ 2 + 1]
    median = (middle_left + middle_right) / 2
    references = (("min", masses[1]), ("median", median), ("max", masses[end]))
    g = c13_g_ev_inverse_per_msun()
    seams = (("0.05", BigInt(1)//BigInt(20)),
             ("0.06", BigInt(3)//BigInt(50)),
             ("0.07", BigInt(7)//BigInt(100)))
    for (s0_text, s0) in seams, (reference_name, mass) in references
        mu = s0 / (g * mass)
        push!(entries, (mu^25, mu,
                        string("seam:s0=", s0_text, ":mass_ref=", reference_name)))
    end
    return merge_mu_points(entries)
end

function select_pairs(rows::AbstractVector{SampleRow}, mu_points::AbstractVector{MuPoint};
                      g::BigRational=c13_g_ev_inverse_per_msun())
    cutoff25 = SELECTION_CUTOFF^25
    row_gm25 = Dict(row.row_id => (g * row.mass_msun)^25 for row in rows)
    selected = SelectedPair[]
    for point in sort(collect(mu_points); by=x -> x.mu25_ev25)
        for row in sort(collect(rows); by=x -> x.row_id)
            row_gm25[row.row_id] * point.mu25_ev25 < cutoff25 &&
                push!(selected, SelectedPair(point, row))
        end
    end
    return selected
end

function require_alpha_low(alpha_low::BigRational; token::Union{Nothing,AbstractString}=nothing)
    (SELECTION_CUTOFF == BigInt(1)//BigInt(50) && alpha_low == SELECTION_CUTOFF) ||
        throw(step_error("ALPHA_LOW_MISMATCH",
                         "alpha_low must equal the frozen strict-selection cutoff 1/50";
                         stage="preflight"))
    isnothing(token) || String(token) == ALPHA_LOW_LITERAL ||
        throw(step_error("ALPHA_LOW_MISMATCH",
                         "alpha_low token must use the frozen literal 0.020";
                         stage="preflight"))
    return nothing
end

function manifest_entry(manifest::AbstractDict, name::AbstractString)
    deps = get(manifest, "deps", nothing)
    deps isa AbstractDict ||
        throw(step_error("RUNTIME_MANIFEST_INVALID", "the locked Manifest is invalid"; stage="preflight"))
    raw = get(deps, String(name), nothing)
    entry = raw isa AbstractVector ? (isempty(raw) ? nothing : first(raw)) : raw
    entry isa AbstractDict ||
        throw(step_error("RUNTIME_DEPENDENCY_MISSING", string(name, " is absent from the locked Manifest");
                         stage="preflight"))
    return entry
end

function expanded_depot_path(path::AbstractString)
    text = String(path)
    text == "@stdlib" && return Sys.STDLIB
    if startswith(text, "@v#.")
        return joinpath(homedir(), ".julia", "environments",
                        string("v", VERSION.major, ".", VERSION.minor))
    end
    return ispath(text) ? realpath(text) : abspath(text)
end

function platform_identity()
    return Dict{String,Any}(
        "system" => string(Sys.KERNEL),
        "machine" => string(Sys.MACHINE),
        "architecture" => string(Sys.ARCH),
        "word_size" => Sys.WORD_SIZE,
    )
end

function cache_artifact_sha256(path::AbstractString)
    try
        isfile(path) || throw(ArgumentError("cache artifact is not a file"))
        return open(path, "r") do io
            bytes2hex(SHA.sha256(io))
        end
    catch err
        (err isa InterruptException || err isa SignalTermination) && rethrow()
        throw(step_error("RUNTIME_CACHE_PROVENANCE_FAILED",
                         "a loaded Julia cache artifact could not be read or hashed";
                         stage="preflight"))
    end
end

function loaded_cache_manifest(pkgorigins::AbstractDict=Base.pkgorigins)
    packages = Dict{String,Any}[]
    try
        for (pkgid, origin) in pkgorigins
            hasproperty(origin, :cachepath) || continue
            raw_cachepath = getproperty(origin, :cachepath)
            (raw_cachepath === nothing || raw_cachepath == "") && continue
            raw_cachepath isa AbstractString ||
                throw(ArgumentError("cachepath is not a string"))
            (hasproperty(pkgid, :name) && hasproperty(pkgid, :uuid)) ||
                throw(ArgumentError("package identity is incomplete"))

            cachepath = String(raw_cachepath)
            stem, extension = splitext(cachepath)
            extension == ".ji" || throw(ArgumentError("cachepath is not a .ji file"))
            ji_sha256 = cache_artifact_sha256(cachepath)

            pkgimage_path = string(stem, ".dylib")
            pkgimage_exists = ispath(pkgimage_path)
            pkgimage_sha256 = pkgimage_exists ?
                              cache_artifact_sha256(pkgimage_path) : nothing
            push!(packages, Dict{String,Any}(
                "name" => string(getproperty(pkgid, :name)),
                "uuid" => string(getproperty(pkgid, :uuid)),
                "cachepath" => cachepath,
                "ji_sha256" => ji_sha256,
                "pkgimage_dylib_path" => pkgimage_exists ? pkgimage_path : nothing,
                "pkgimage_dylib_sha256" => pkgimage_sha256,
            ))
        end
    catch err
        if err isa Step2aError && err.category == "RUNTIME_CACHE_PROVENANCE_FAILED"
            rethrow()
        end
        (err isa InterruptException || err isa SignalTermination) && rethrow()
        throw(step_error("RUNTIME_CACHE_PROVENANCE_FAILED",
                         "loaded Julia cache provenance could not be captured";
                         stage="preflight"))
    end
    sort!(packages; by=package -> (package["name"], package["uuid"]))
    return (packages=packages,
            sha256=sha256_bytes(canonical_json_bytes(packages)))
end

function runtime_observation()
    julia_binary = try
        realpath(first(Base.julia_cmd().exec))
    catch
        throw(step_error("RUNTIME_BINARY_UNAVAILABLE", "Julia executable path is unavailable";
                         stage="preflight"))
    end
    project_path = Base.active_project()
    (project_path !== nothing && isfile(project_path)) ||
        throw(step_error("RUNTIME_PROJECT_MISSING", "active Julia Project.toml is unavailable";
                         stage="preflight"))
    project_path = realpath(project_path)
    manifest_path = joinpath(dirname(project_path), "Manifest.toml")
    isfile(manifest_path) ||
        throw(step_error("RUNTIME_MANIFEST_MISSING", "locked Manifest.toml is unavailable";
                         stage="preflight"))
    manifest = try
        TOML.parsefile(manifest_path)
    catch
        throw(step_error("RUNTIME_MANIFEST_INVALID", "locked Manifest.toml is not valid TOML";
                         stage="preflight"))
    end
    nemo_entry = manifest_entry(manifest, "Nemo")
    flint_entry = manifest_entry(manifest, "FLINT_jll")
    flint_path = try
        realpath(Nemo.libflint)
    catch
        throw(step_error("RUNTIME_FLINT_ARTIFACT_MISSING", "loaded FLINT library path is unavailable";
                         stage="preflight"))
    end
    isfile(flint_path) ||
        throw(step_error("RUNTIME_FLINT_ARTIFACT_MISSING", "loaded FLINT artifact is not a file";
                         stage="preflight"))
    cache_manifest = loaded_cache_manifest()
    options = Base.JLOptions()
    return (
        julia_version=string(VERSION),
        julia_binary_path=julia_binary,
        julia_binary_sha256=sha256_file(julia_binary),
        project_path=project_path,
        project_toml_sha256=sha256_file(project_path),
        manifest_path=manifest_path,
        manifest_toml_sha256=sha256_file(manifest_path),
        provider_version=string(Base.pkgversion(Nemo)),
        provider_tree_sha1=get(nemo_entry, "git-tree-sha1", ""),
        nemo_path=pathof(Nemo),
        flint_jll_version=string(get(flint_entry, "version", "")),
        flint_jll_tree_sha1=get(flint_entry, "git-tree-sha1", ""),
        flint_library_path=flint_path,
        flint_library_sha256=sha256_file(flint_path),
        loaded_package_caches=cache_manifest.packages,
        loaded_package_caches_sha256=cache_manifest.sha256,
        julia_load_path=get(ENV, "JULIA_LOAD_PATH", ""),
        startup_file_option=Int(options.startupfile),
        compiled_modules_option=Int(options.use_compiled_modules),
        pkg_offline=lowercase(get(ENV, "JULIA_PKG_OFFLINE", "false")) in
                    ("true", "1", "yes"),
    )
end

function runtime_identity(observed::NamedTuple=runtime_observation())
    observed.julia_version == EXPECTED_JULIA_VERSION ||
        throw(step_error("RUNTIME_VERSION_MISMATCH", "Julia version does not match the frozen runtime";
                         stage="preflight"))
    observed.julia_binary_sha256 == EXPECTED_JULIA_BINARY_SHA256 ||
        throw(step_error("RUNTIME_BINARY_SHA_MISMATCH", "Julia binary does not match the frozen runtime";
                         stage="preflight"))
    observed.project_toml_sha256 == EXPECTED_PROJECT_SHA256 ||
        throw(step_error("RUNTIME_PROJECT_SHA_MISMATCH", "Project.toml does not match the frozen runtime";
                         stage="preflight"))
    observed.manifest_toml_sha256 == EXPECTED_MANIFEST_SHA256 ||
        throw(step_error("RUNTIME_MANIFEST_SHA_MISMATCH", "Manifest.toml does not match the frozen runtime";
                         stage="preflight"))
    (observed.provider_version == EXPECTED_NEMO_VERSION &&
     observed.provider_tree_sha1 == EXPECTED_NEMO_TREE_SHA1) ||
        throw(step_error("RUNTIME_PROVIDER_MISMATCH", "Nemo does not match the frozen provider";
                         stage="preflight"))
    (observed.flint_jll_version == EXPECTED_FLINT_VERSION &&
     observed.flint_jll_tree_sha1 == EXPECTED_FLINT_TREE_SHA1) ||
        throw(step_error("RUNTIME_FLINT_PACKAGE_MISMATCH", "FLINT_jll does not match the frozen runtime";
                         stage="preflight"))
    observed.flint_library_sha256 in EXPECTED_FLINT_LIBRARY_SHA256S ||
        throw(step_error("RUNTIME_FLINT_LIBRARY_SHA_MISMATCH",
                         "loaded FLINT library does not match either bound artifact";
                         stage="preflight"))
    (issorted(observed.loaded_package_caches;
              by=package -> (package["name"], package["uuid"])) &&
     is_valid_sha256(observed.loaded_package_caches_sha256) &&
     observed.loaded_package_caches_sha256 ==
         sha256_bytes(canonical_json_bytes(observed.loaded_package_caches))) ||
        throw(step_error("RUNTIME_CACHE_MANIFEST_SHA_MISMATCH",
                         "loaded Julia cache provenance is not canonically bound";
                         stage="preflight"))
    observed.pkg_offline ||
        throw(step_error("RUNTIME_OFFLINE_MISMATCH", "JULIA_PKG_OFFLINE must be enabled";
                         stage="preflight"))
    observed.startup_file_option == STARTUP_FILE_OFF ||
        throw(step_error("RUNTIME_STARTUP_FILE_MISMATCH",
                         "Julia must run with startup files disabled"; stage="preflight"))
    observed.compiled_modules_option == COMPILED_MODULES_STRICT ||
        throw(step_error("RUNTIME_COMPILED_MODULES_MISMATCH",
                         "Julia must run with compiled modules in strict mode"; stage="preflight"))
    depots = String.(Base.DEPOT_PATH)
    return Dict{String,Any}(
        "julia_version" => observed.julia_version,
        "julia_binary_path" => observed.julia_binary_path,
        "julia_binary_sha256" => observed.julia_binary_sha256,
        "project_path" => observed.project_path,
        "project_toml_sha256" => observed.project_toml_sha256,
        "manifest_path" => observed.manifest_path,
        "manifest_toml_sha256" => observed.manifest_toml_sha256,
        "provider" => "Nemo",
        "provider_version" => observed.provider_version,
        "provider_tree_sha1" => observed.provider_tree_sha1,
        "nemo_path" => observed.nemo_path,
        "gamma_provider" => "Nemo.gamma (Acb)",
        "flint_jll_version" => observed.flint_jll_version,
        "flint_jll_tree_sha1" => observed.flint_jll_tree_sha1,
        "flint_library_path" => observed.flint_library_path,
        "flint_library_sha256" => observed.flint_library_sha256,
        "loaded_package_caches" => observed.loaded_package_caches,
        "loaded_package_caches_sha256" => observed.loaded_package_caches_sha256,
        "precision_bits" => PRECISION_BITS,
        "julia_load_path" => observed.julia_load_path,
        "startup_file" => "no",
        "startup_file_option" => observed.startup_file_option,
        "compiled_modules" => "strict",
        "compiled_modules_option" => observed.compiled_modules_option,
        "depot_path" => depots,
        "depot_path_expanded" => expanded_depot_path.(depots),
        "pkg_offline" => observed.pkg_offline,
        "platform" => platform_identity(),
    )
end

function load_runtime()
    identity = runtime_identity()
    return Runtime(Nemo.ArbField(PRECISION_BITS), Nemo.AcbField(PRECISION_BITS), identity)
end

function arb_rational(field::Nemo.ArbField, value::BigRational)
    exact = Nemo.QQ(value)
    return field(exact)
end

function acb_rational(field::Nemo.AcbField, value::BigRational)
    exact = Nemo.QQ(value)
    return field(exact)
end

function mu_from_mu25(field::Nemo.ArbField, mu25_ev25::BigRational;
                      mu_ev::Union{Nothing,BigRational}=nothing)
    mu25_ev25 > 0 ||
        throw(step_error("INVALID_MU_KEY", "mu^25 key must be positive"; stage="preflight"))
    if !isnothing(mu_ev)
        mu_ev > 0 && mu_ev^25 == mu25_ev25 ||
            throw(step_error("INVALID_MU_KEY", "exact mu does not match its mu^25 key";
                             stage="preflight"))
        return arb_rational(field, mu_ev)
    end
    key = arb_rational(field, mu25_ev25)
    mu = Nemo.root(key, 25)
    Nemo.isfinite(mu) ||
        throw(step_error("NONFINITE_VALUE", "mu root is not finite"; sign_category="NONFINITE"))
    Nemo.is_positive(mu) ||
        throw(step_error("INCONCLUSIVE_SIGN", "mu root is not certified positive";
                         sign_category="INCONCLUSIVE"))
    return mu
end

function require_finite(value, argument::AbstractString, field::AbstractString)
    Nemo.isfinite(value) ||
        throw(step_error("NONFINITE_VALUE", string(field, " is not finite");
                         argument, sign_category="NONFINITE"))
    return nothing
end

function require_nonzero(value, argument::AbstractString, field::AbstractString)
    Nemo.contains_zero(value) &&
        throw(step_error("UNDEFINED_DIVISION", string(field, " enclosure contains zero");
                         argument, sign_category="ZERO_OR_INCONCLUSIVE"))
    return nothing
end

function nlo_imaginary_frequency(runtime::Runtime;
                                 mu::Nemo.ArbFieldElem,
                                 mass_msun::BigRational,
                                 spin::BigRational,
                                 argument::AbstractString,
                                 alpha_override::Union{Nothing,BigRational}=nothing,
                                 gamma_function=gamma)
    R = runtime.real
    C = runtime.complex
    gm = c13_g_ev_inverse_per_msun() * mass_msun
    rg = arb_rational(R, gm)
    astar = arb_rational(R, spin)
    alpha = isnothing(alpha_override) ? rg * mu : arb_rational(R, alpha_override)
    alpha2 = alpha * alpha
    nbar = 2
    ell = 1
    m = 1

    binding = R(2) * alpha2 /
        (nbar^2 + R(4) * alpha2 + nbar * sqrt(R(nbar^2) + R(8) * alpha2))
    one_minus_binding = R(1) - binding
    Nemo.is_positive(one_minus_binding) ||
        throw(step_error("INCONCLUSIVE_SIGN", "1 - binding is not certified positive";
                         argument, sign_category="INCONCLUSIVE"))
    omega0 = mu * sqrt(one_minus_binding)
    omega0_2 = omega0 * omega0
    mu2 = mu * mu
    kappa2 = mu2 * binding
    omega1_denominator = R(1) +
        (R(4) * alpha2 * (R(2) * omega0_2 / mu2 - R(1)) / nbar^2)
    require_nonzero(omega1_denominator, argument, "omega1 denominator")
    omega1 = kappa2 / (nbar * omega0 * omega1_denominator)

    eps = -R(8) * alpha2 / (2 * ell + 1)
    require_nonzero(eps, argument, "epsilon")
    lprime = R(ell) + eps
    Nemo.is_nonnegative(lprime) ||
        throw(step_error("INCONCLUSIVE_SIGN", "l' is not certified nonnegative";
                         argument, sign_category="INCONCLUSIVE"))
    x_squared = BigInt(1)//BigInt(1) - spin * spin
    x_squared > 0 ||
        throw(step_error("INVALID_SPIN", "1 - a*^2 must be positive";
                         argument, sign_category="NONPOSITIVE"))
    x = sqrt(arb_rational(R, x_squared))
    r_plus = rg * (R(1) + x)
    p = -(R(1) / R(2)) * (R(m) * astar - R(2) * r_plus * omega0) / x
    q = R(4) * omega0 * p * rg - R(2) * (R(3) - x) * alpha2
    s = sqrt(C(q - p * p))

    g1 = gamma_function(C(R(2) * lprime + R(1)))
    g2 = gamma_function(C(R(2) * lprime + R(2)))
    g2n = gamma_function(C(R(2) * lprime + R(1 + nbar - ell)))
    gpmeps = gamma_function(C(R(1) + R(2) * eps)) *
             gamma_function(C(R(1) - R(2) * eps))
    ip = C(R(0), p)
    x1 = C(lprime + R(1)) + ip
    gabs = abs(gamma_function(x1 + s) * gamma_function(x1 - s))
    gmix = gamma_function(C(R(1) - ip - C(eps) + s))
    gmix = gmix * gamma_function(C(R(1) - ip - C(eps) - s))
    gmix = gmix * gamma_function(C(R(1) + ip + C(eps) + s))
    gmix = gmix * gamma_function(C(R(1) + ip + C(eps) - s))
    numerator = g2n * gpmeps * gabs * gabs * (R(2)^(R(4) * lprime + R(2)))
    denominator = factorial(nbar - ell - 1) * g1 * g1 * g2 * g2 * gmix
    require_finite(numerator, argument, "gamma numerator")
    require_finite(denominator, argument, "gamma denominator")
    require_nonzero(denominator, argument, "gamma denominator")
    gamma_terms = numerator / denominator

    kappa_b_base = rg * rg * x * x * kappa2
    Nemo.is_positive(kappa_b_base) ||
        throw(step_error("INCONCLUSIVE_SIGN", "kappa base is not certified positive";
                         argument, sign_category="INCONCLUSIVE"))
    kappa_b_term = kappa_b_base^(lprime + R(1) / R(2))
    prefactor = (R(1) / R(2)) * (q / eps - eps - C(R(0), R(2) * p))
    delta1 = prefactor * kappa_b_term * gamma_terms
    omega = C(omega0) + (C(eps) + delta1) * C(omega1)

    for (field_name, value) in (("alpha", alpha), ("omega0", omega0),
                                ("omega1", omega1), ("delta1", delta1),
                                ("omega", omega))
        require_finite(value, argument, field_name)
    end
    return imag(omega), alpha, omega0
end

function production_carrier(runtime::Runtime; mu::Nemo.ArbFieldElem,
                            alpha::Nemo.ArbFieldElem, spin::BigRational)
    astar = arb_rational(runtime.real, spin)
    return astar * mu * alpha^8 / 48
end

function positive_enclosure(value, argument::AbstractString, field::AbstractString)
    require_finite(value, argument, field)
    Nemo.is_positive(value) && return nothing
    sign = Nemo.contains_zero(value) ? "ZERO_OR_INCONCLUSIVE" :
           Nemo.is_negative(value) ? "NEGATIVE" : "INCONCLUSIVE"
    category = sign == "NEGATIVE" ? string("NONPOSITIVE_", field) :
                                    string("INCONCLUSIVE_", field, "_SIGN")
    throw(step_error(category, string(field, " is not certified positive");
                     argument, sign_category=sign))
end

function checked_ratio(runtime::Runtime;
                       w_nlo::Nemo.ArbFieldElem,
                       w_lo::Nemo.ArbFieldElem,
                       argument::AbstractString,
                       completed_fields::AbstractDict=Dict{String,Any}())
    positive_enclosure(w_lo, argument, "W_LO")
    positive_enclosure(w_nlo, argument, "W_NLO")
    ratio = w_nlo / w_lo
    require_finite(ratio, argument, "ratio")
    return ratio
end

function ratio_at(runtime::Runtime, mu::Nemo.ArbFieldElem, row::SampleRow,
                  argument::AbstractString,
                  alpha_override::Union{Nothing,BigRational}=nothing;
                  gamma_function=gamma)
    try
        w_nlo, alpha, _omega0 = nlo_imaginary_frequency(
            runtime; mu, mass_msun=row.mass_msun, spin=row.spin, argument, alpha_override,
            gamma_function)
        w_lo = production_carrier(runtime; mu, alpha, spin=row.spin)
        return checked_ratio(runtime; w_nlo, w_lo, argument), alpha
    catch err
        if err isa Step2aError
            isnothing(err.argument) &&
                throw(Step2aError(err.category, err.message; stage=err.stage,
                                  argument, sign_category=err.sign_category,
                                  radius_field=err.radius_field,
                                  completed_fields=err.completed_fields))
            rethrow()
        end
        throw(step_error("ARITHMETIC_OR_GAMMA_FAILURE", "S-Z ratio calculation failed";
                         argument, sign_category="UNAVAILABLE"))
    end
end

function fraction_json(value::BigRational)
    return Dict{String,Any}(
        "numerator" => string(numerator(value)),
        "denominator" => string(denominator(value)),
    )
end

function dyadic_binary(value::Nemo.ArbFieldElem)
    require_finite(value, "final", "midpoint")
    mid = Nemo.midpoint(value)
    Nemo.is_exact(mid) ||
        throw(step_error("MIDPOINT_NOT_EXACT", "Arb midpoint is not exact"))
    midpoint_down, midpoint_up = setprecision(BigFloat, PRECISION_BITS) do
        (BigFloat(mid, RoundDown), BigFloat(mid, RoundUp))
    end
    midpoint_down == midpoint_up ||
        throw(step_error("MIDPOINT_CONVERSION_INEXACT",
                         "402-bit BigFloat conversion changed the exact Arb midpoint"))
    q = Rational{BigInt}(midpoint_down)
    n = numerator(q)
    d = denominator(q)
    exponent2 = 0
    if n == 0
        return Dict{String,Any}("significand" => "0", "exponent2" => 0)
    end
    while d > 1 && iseven(d)
        d ÷= 2
        exponent2 -= 1
    end
    d == 1 ||
        throw(step_error("MIDPOINT_NOT_DYADIC", "accepted midpoint is not dyadic"))
    while iseven(n)
        n ÷= 2
        exponent2 += 1
    end
    return Dict{String,Any}("significand" => string(n), "exponent2" => exponent2)
end

function require_radius_bound(value::Nemo.ArbFieldElem, field_name::AbstractString)
    require_finite(value, "final", field_name)
    mid = Nemo.midpoint(value)
    rad = Nemo.radius(value)
    scale = abs(mid)
    scale < 1 && (scale = parent(value)(1))
    bound = scale * arb_rational(parent(value), RADIUS_LIMIT)
    Nemo.is_nonnegative(bound - rad) ||
        throw(step_error("EXCESSIVE_RADIUS", string(field_name, " radius exceeds the frozen bound");
                         stage="entry", radius_field=field_name,
                         sign_category="RADIUS_TOO_LARGE"))
    return nothing
end

function pair_identity(pair::SelectedPair)
    return Dict{String,Any}(
        "mu_id" => Dict{String,Any}(
            "mu25_eV25" => fraction_json(pair.mu_point.mu25_ev25),
            "origins" => pair.mu_point.origins,
        ),
        "row_id" => pair.row.row_id,
        "a_star" => fraction_json(pair.row.spin),
    )
end

function evaluate_pair(runtime::Runtime, pair::SelectedPair;
                       alpha_low::BigRational=SELECTION_CUTOFF,
                       ratio_function=ratio_at)
    identity = pair_identity(pair)
    require_alpha_low(alpha_low)
    completed = Dict{String,Any}()
    try
        gm = c13_g_ev_inverse_per_msun() * pair.row.mass_msun
        mu = mu_from_mu25(runtime.real, pair.mu_point.mu25_ev25;
                          mu_ev=pair.mu_point.mu_ev)
        a_star = arb_rational(runtime.real, pair.row.spin)
        require_radius_bound(a_star, "a_star")
        alpha_interior_exact = isnothing(pair.mu_point.mu_ev) ? nothing :
                               gm * pair.mu_point.mu_ev
        ratio_interior, alpha_interior =
            ratio_function(runtime, mu, pair.row, "interior", alpha_interior_exact)
        require_radius_bound(alpha_interior, "alpha")
        require_radius_bound(ratio_interior, "ratio_at_alpha")
        completed["alpha"] = dyadic_binary(alpha_interior)
        completed["ratio_at_alpha"] = dyadic_binary(ratio_interior)

        mu_low_exact = alpha_low / gm
        mu_low = arb_rational(runtime.real, mu_low_exact)
        ratio_low, alpha_boundary =
            ratio_function(runtime, mu_low, pair.row, "boundary", alpha_low)
        require_radius_bound(alpha_boundary, "alpha_boundary_used")
        require_radius_bound(ratio_low, "ratio_at_alpha_low")
        w = abs(ratio_interior - ratio_low)
        require_radius_bound(w, "w")
        Nemo.is_nonnegative(Nemo.midpoint(w)) ||
            throw(step_error("INCONCLUSIVE_SIGN", "w is not certified nonnegative";
                             argument="boundary", sign_category="INCONCLUSIVE"))
        return merge(identity, Dict{String,Any}(
            "alpha" => dyadic_binary(alpha_interior),
            "alpha_low" => fraction_json(alpha_low),
            "alpha_boundary_used" => dyadic_binary(alpha_boundary),
            "ratio_at_alpha" => dyadic_binary(ratio_interior),
            "ratio_at_alpha_low" => dyadic_binary(ratio_low),
            "w" => dyadic_binary(w),
            "status" => "COMPLETE",
        ))
    catch err
        if err isa Step2aError
            fields = merge(copy(err.completed_fields), completed)
            throw(Step2aError(err.category, err.message; stage=err.stage,
                              argument=err.argument, sign_category=err.sign_category,
                              radius_field=err.radius_field,
                              completed_fields=fields))
        end
        throw(step_error("ARITHMETIC_OR_GAMMA_FAILURE", "pair calculation failed";
                         stage="entry", sign_category="UNAVAILABLE",
                         completed_fields=completed))
    end
end

function json_escape(value::AbstractString)
    io = IOBuffer()
    write(io, '"')
    for char in value
        code = Int(char)
        if char == '"'
            write(io, "\\\"")
        elseif char == '\\'
            write(io, "\\\\")
        elseif char == '\b'
            write(io, "\\b")
        elseif char == '\f'
            write(io, "\\f")
        elseif char == '\n'
            write(io, "\\n")
        elseif char == '\r'
            write(io, "\\r")
        elseif char == '\t'
            write(io, "\\t")
        elseif code < 0x20 || code > 0x7e
            if code <= 0xffff
                write(io, "\\u", lowercase(string(code; base=16, pad=4)))
            else
                adjusted = code - 0x10000
                high = 0xd800 + (adjusted >> 10)
                low = 0xdc00 + (adjusted & 0x3ff)
                write(io, "\\u", lowercase(string(high; base=16, pad=4)))
                write(io, "\\u", lowercase(string(low; base=16, pad=4)))
            end
        else
            write(io, char)
        end
    end
    write(io, '"')
    return String(take!(io))
end

function json_write(io::IO, value)
    if value === nothing
        write(io, "null")
    elseif value isa Bool
        write(io, value ? "true" : "false")
    elseif value isa AbstractString
        write(io, json_escape(value))
    elseif value isa Integer
        write(io, string(value))
    elseif value isa AbstractVector || value isa Tuple
        write(io, '[')
        for (index, item) in enumerate(value)
            index > 1 && write(io, ',')
            json_write(io, item)
        end
        write(io, ']')
    elseif value isa AbstractDict
        keys_sorted = sort!(collect(keys(value)); by=string)
        write(io, '{')
        for (index, key) in enumerate(keys_sorted)
            index > 1 && write(io, ',')
            json_write(io, string(key))
            write(io, ':')
            json_write(io, value[key])
        end
        write(io, '}')
    else
        throw(ArgumentError("unsupported JSON value type"))
    end
    return nothing
end

function canonical_json_bytes(value)
    io = IOBuffer()
    json_write(io, value)
    return take!(io)
end

function canonical_json(value)
    return String(canonical_json_bytes(value))
end

function selection_sha256(pairs::AbstractVector{SelectedPair})
    entries = [Dict{String,Any}(
        "mu25_eV25" => fraction_json(pair.mu_point.mu25_ev25),
        "origins" => pair.mu_point.origins,
        "row_id" => pair.row.row_id,
    ) for pair in pairs]
    return sha256_bytes(canonical_json_bytes(entries))
end

function source_record()
    return Dict{String,Any}(
        "paper_sha256" => PAPER_SHA256,
        "source_revision" => SOURCE_REVISION,
        "source_sha256" => SOURCE_HASHES,
        "C13_G_eV_inverse_per_Msun" => fraction_json(c13_g_ev_inverse_per_msun()),
    )
end

function runtime_record(runtime::Runtime; erratum_sha256=nothing)
    record = merge(copy(runtime.identity), Dict{String,Any}(
        "precision_bits" => PRECISION_BITS,
        "synthetic_test_runtime_override" => false,
    ))
    isnothing(erratum_sha256) || (record["erratum_sha256"] = String(erratum_sha256))
    return record
end

function technical_record(pair::SelectedPair, err::Step2aError)
    completed = copy(err.completed_fields)
    result_fields = Set(("alpha", "alpha_boundary_used", "ratio_at_alpha",
                         "ratio_at_alpha_low", "w"))
    unavailable = sort!(collect(setdiff(result_fields, Set(keys(completed)))))
    return merge(pair_identity(pair), Dict{String,Any}(
        "argument" => something(err.argument, "unavailable"),
        "radius_field" => something(err.radius_field, "unavailable"),
        "sign_category" => something(err.sign_category, "UNAVAILABLE"),
        "termination_cause" => err.category,
        "completed_fields" => completed,
        "unavailable_fields" => unavailable,
        "status" => "FAILED",
    ))
end

function validate_output_location(output_dir::AbstractString, run_id::AbstractString)
    id = String(run_id)
    safe_id = occursin(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", id) && id != "." && id != ".."
    (safe_id && basename(output_dir) == id && basename(dirname(output_dir)) == "w-run") ||
        throw(step_error("OUTPUT_PATH_MISMATCH", "output_dir must be w-run/<run_id>";
                         stage="preflight"))
    islink(dirname(output_dir)) &&
        throw(step_error("OUTPUT_PATH_MISMATCH", "w-run parent must not be a symlink";
                         stage="preflight"))
    ispath(output_dir) &&
        throw(step_error("OUTPUT_DIR_EXISTS", "the run output directory already exists";
                         stage="preflight"))
    return nothing
end

function ensure_output_parent(output_dir::AbstractString)
    parent = dirname(output_dir)
    if !isdir(parent)
        try
            mkpath(parent)
        catch
            throw(step_error("OUTPUT_PARENT_UNAVAILABLE", "w-run parent could not be created";
                             stage="preflight"))
        end
    end
    isdir(parent) ||
        throw(step_error("OUTPUT_PARENT_UNAVAILABLE", "w-run parent is not a directory";
                         stage="preflight"))
    return nothing
end

function open_exclusive(path::AbstractString)
    flags = Base.JL_O_WRONLY | Base.JL_O_CREAT | Base.JL_O_EXCL
    fd = ccall(:open, Cint, (Cstring, Cint, Cuint),
               String(path), Cint(flags), Cuint(0o644))
    fd >= 0 ||
        throw(step_error("OUTPUT_CREATE_FAILED", "output file could not be created exclusively";
                         stage="entry"))
    io = Base.fdio(String(path), fd, true)
    try
        chmod(path, 0o600)
    catch
        close(io)
        rethrow()
    end
    return io
end

function sync_file(io::IO)
    flush(io)
    status = ccall(:fsync, Cint, (Base.RawFD,), Base.fd(io))
    status == 0 ||
        throw(step_error("OUTPUT_SYNC_FAILED", "output file could not be synchronized";
                         stage="entry"))
    return nothing
end

function write_json_exclusive(path::AbstractString, value)
    io = open_exclusive(path)
    try
        write(io, canonical_json(value), '\n')
        sync_file(io)
    finally
        close(io)
    end
    return nothing
end

function utc_now()
    return Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")
end

function interruption_exit_status(err)
    err isa SignalTermination && return 128 + err.signum
    err isa InterruptException && return 130
    return 2
end

function write_interrupted_run_record(output_dir, run_metadata, input_metadata,
                                      pairs, completed_count, started_utc, err, runtime)
    manifest_path = joinpath(output_dir, "run-record.json")
    ispath(manifest_path) && return nothing
    results_path = joinpath(output_dir, "w-results.jsonl")
    prefix = isfile(results_path) ? read(results_path) : UInt8[]
    unavailable = String[]
    runtime === nothing && append!(unavailable, ("runtime", "precision_bits",
                                                 "loaded_package_caches",
                                                 "loaded_package_caches_sha256"))
    for field in ("sample_sha256", "executable_sha256", "erratum_sha256")
        haskey(input_metadata, field) || push!(unavailable, field)
    end
    interruption_cause = err isa SignalTermination ? string(err.signum) : "UNAVAILABLE"
    record = Dict{String,Any}(
        "schema" => SCHEMA,
        "run_id" => get(run_metadata, "run_id", nothing),
        "grant_sha256" => get(run_metadata, "grant_sha256", nothing),
        "review_sha256" => get(run_metadata, "review_sha256", nothing),
        "status" => "INTERRUPTED",
        "started_utc" => started_utc,
        "finished_utc" => utc_now(),
        "exit_status" => interruption_exit_status(err),
        "interruption" => Dict{String,Any}(
            "type" => string(nameof(typeof(err))),
            "termination_cause" => interruption_cause,
        ),
        "runtime" => runtime === nothing ? nothing : runtime_record(
            runtime; erratum_sha256=get(input_metadata, "erratum_sha256", nothing)),
        "sources" => source_record(),
        "precision_bits" => runtime === nothing ? nothing : PRECISION_BITS,
        "specification_sha256" => get(input_metadata, "specification_sha256", SPEC_SHA256),
        "sample_sha256" => get(input_metadata, "sample_sha256", nothing),
        "executable_sha256" => get(input_metadata, "executable_sha256", nothing),
        "selected_count" => length(pairs),
        "completed_count" => completed_count,
        "prefix_record_count" => count(==(UInt8('\n')), prefix),
        "selection_sha256" => isempty(pairs) ? nothing : selection_sha256(pairs),
        "output_file" => "w-results.jsonl",
        "prefix_sha256" => sha256_bytes(prefix),
        "input_metadata" => input_metadata,
        "unavailable_fields" => sort!(unique(unavailable)),
    )
    haskey(input_metadata, "erratum_sha256") &&
        (record["erratum_sha256"] = input_metadata["erratum_sha256"])
    write_json_exclusive(manifest_path, record)
    return nothing
end

function execute_pairs(pairs::AbstractVector{SelectedPair}, runtime::Runtime;
                       alpha_low::BigRational=SELECTION_CUTOFF,
                       output_dir::AbstractString,
                       run_metadata::AbstractDict=Dict{String,Any}(),
                       input_metadata::AbstractDict=Dict{String,Any}(),
                       evaluator=evaluate_pair,
                       signal_state::Threads.Atomic{Int}=_SIGNAL_STATE)
    run_id = get(run_metadata, "run_id", nothing)
    run_id isa AbstractString ||
        throw(step_error("INVALID_RUN_ID", "run_id must be a string"; stage="preflight"))
    require_alpha_low(alpha_low)
    validate_output_location(output_dir, run_id)
    ensure_output_parent(output_dir)
    isempty(pairs) &&
        throw(step_error("EMPTY_SELECTION", "the fixed pair list is empty"; stage="preflight"))

    started_utc = utc_now()
    try
        mkdir(output_dir)
    catch
        throw(step_error("OUTPUT_DIR_EXISTS", "the run output directory could not be created exclusively";
                         stage="preflight"))
    end
    results_path = joinpath(output_dir, "w-results.jsonl")
    manifest_path = joinpath(output_dir, "run-record.json")
    completed_count = 0
    failed = false
    try
        io = open_exclusive(results_path)
        try
            for pair in pairs
                poll_signal!(signal_state)
                result = try
                    evaluator(runtime, pair; alpha_low)
                catch err
                    if err isa Step2aError
                        failed = true
                        technical_record(pair, err)
                    else
                        rethrow()
                    end
                end
                poll_signal!(signal_state)
                write(io, canonical_json(result), '\n')
                sync_file(io)
                failed && break
                completed_count += 1
            end
        finally
            close(io)
        end
        output_sha = sha256_file(results_path)
        record = Dict{String,Any}(
            "schema" => SCHEMA,
            "run_id" => run_id,
            "grant_sha256" => get(run_metadata, "grant_sha256", nothing),
            "review_sha256" => get(run_metadata, "review_sha256", nothing),
            "status" => failed ? "PARTIAL" : "COMPLETE",
            "started_utc" => started_utc,
            "finished_utc" => utc_now(),
            "exit_status" => failed ? 2 : 0,
            "precision_bits" => PRECISION_BITS,
            "runtime" => runtime_record(
                runtime; erratum_sha256=get(input_metadata, "erratum_sha256", nothing)),
            "sources" => source_record(),
            "specification_sha256" => get(input_metadata, "specification_sha256", SPEC_SHA256),
            "sample_sha256" => get(input_metadata, "sample_sha256", nothing),
            "executable_sha256" => get(input_metadata, "executable_sha256", nothing),
            "selected_count" => length(pairs),
            "completed_count" => completed_count,
            "selection_sha256" => selection_sha256(pairs),
            "output_file" => "w-results.jsonl",
            "output_sha256" => output_sha,
            "input_metadata" => Dict{String,Any}(string(k) => v for (k, v) in input_metadata),
            "unavailable_fields" => String[],
        )
        haskey(input_metadata, "erratum_sha256") &&
            (record["erratum_sha256"] = input_metadata["erratum_sha256"])
        write_json_exclusive(manifest_path, record)
        return record
    catch err
        try
            write_interrupted_run_record(output_dir, run_metadata, input_metadata,
                                         pairs, completed_count, started_utc, err, runtime)
        catch
            # Preserve the original interruption or output error.
        end
        rethrow()
    end
end

function preentry_record(output_dir, err::Step2aError, metadata, started_utc, runtime)
    mkdir(output_dir)
    unavailable = String["selected_count", "completed_count", "selection_sha256", "output_sha256"]
    for field in ("sample_sha256", "executable_sha256", "erratum_sha256")
        haskey(metadata, field) || push!(unavailable, field)
    end
    runtime === nothing && append!(unavailable, ("runtime", "precision_bits",
                                                 "loaded_package_caches",
                                                 "loaded_package_caches_sha256"))
    record = Dict{String,Any}(
        "schema" => SCHEMA,
        "status" => "PREENTRY_FAILED",
        "started_utc" => started_utc,
        "finished_utc" => utc_now(),
        "exit_status" => 2,
        "failure" => Dict{String,Any}(
            "stage" => err.stage,
            "termination_cause" => err.category,
            "message" => err.message,
        ),
        "input_metadata" => metadata,
        "runtime" => runtime === nothing ? nothing : runtime_record(
            runtime; erratum_sha256=get(metadata, "erratum_sha256", nothing)),
        "sources" => source_record(),
        "specification_sha256" => get(metadata, "specification_sha256", nothing),
        "precision_bits" => runtime === nothing ? nothing : PRECISION_BITS,
        "unavailable_fields" => sort!(unique(unavailable)),
    )
    haskey(metadata, "erratum_sha256") &&
        (record["erratum_sha256"] = metadata["erratum_sha256"])
    write_json_exclusive(joinpath(output_dir, "run-record.json"), record)
    return nothing
end

function valid_run_id(text::AbstractString)
    return occursin(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", text) && text != "." && text != ".."
end

function parse_cli(args::AbstractVector{<:AbstractString})
    allowed = Set(("--spec-file", "--erratum-file", "--sample-file", "--alpha-low", "--grant-record",
                   "--grant-sha256", "--review-record", "--review-sha256",
                   "--run-id", "--output-dir"))
    options = Dict{String,String}()
    index = 1
    while index <= length(args)
        key = String(args[index])
        key == "--help" && return nothing
        (key in allowed && index < length(args)) ||
            throw(step_error("INVALID_ARGUMENTS", "invalid command-line arguments"; stage="preflight"))
        haskey(options, key) &&
            throw(step_error("INVALID_ARGUMENTS", "duplicate command-line option"; stage="preflight"))
        options[key] = String(args[index + 1])
        index += 2
    end
    all(key -> haskey(options, key), allowed) ||
        throw(step_error("INVALID_ARGUMENTS", "required command-line option is missing"; stage="preflight"))
    valid_run_id(options["--run-id"]) ||
        throw(step_error("INVALID_RUN_ID", "run_id is invalid"; stage="preflight"))
    return options
end

function install_signal_handlers()
    Threads.atomic_xchg!(_SIGNAL_STATE, 0)
    previous = Dict{Int,Ptr{Cvoid}}()
    for signal_number in (Base.SIGHUP, Base.SIGINT, Base.SIGQUIT, Base.SIGTERM)
        previous[Int(signal_number)] =
            ccall(:signal, Ptr{Cvoid}, (Cint, Ptr{Cvoid}),
                  Cint(signal_number), _SIGNAL_HANDLER)
    end
    return previous
end

function restore_signal_handlers(previous::AbstractDict{Int,Ptr{Cvoid}})
    for (signal_number, handler) in previous
        ccall(:signal, Ptr{Cvoid}, (Cint, Ptr{Cvoid}), Cint(signal_number), handler)
    end
    return nothing
end

function poll_signal!(signal_state::Threads.Atomic{Int}=_SIGNAL_STATE)
    signum = Threads.atomic_xchg!(signal_state, 0)
    signum != 0 && throw(SignalTermination(signum))
    return nothing
end

const _SIGNAL_STATE = Threads.Atomic{Int}(0)
function signal_flag_handler(signum::Cint)::Cvoid
    Threads.atomic_xchg!(_SIGNAL_STATE, Int(signum))
    return
end
const _SIGNAL_HANDLER = @cfunction(signal_flag_handler, Cvoid, (Cint,))

function main(args::AbstractVector{<:AbstractString}=ARGS;
              config::ProgramConfig=DEFAULT_CONFIG,
              runtime_loader=load_runtime,
              sample_parser=parse_sample_bytes,
              point_builder=build_mu_points,
              evaluator=evaluate_pair)
    options = try
        parse_cli(args)
    catch
        return 2
    end
    options === nothing && return 0
    output_dir = abspath(options["--output-dir"])
    run_id = options["--run-id"]
    started_utc = utc_now()
    metadata = Dict{String,Any}(
        "run_id" => run_id,
        "grant_sha256" => options["--grant-sha256"],
        "review_sha256" => options["--review-sha256"],
        "data_source_relative_path" => DATA_RELATIVE_PATH,
    )
    output_location_valid = false
    runtime = nothing
    pairs = SelectedPair[]
    previous_handlers = Dict{Int,Ptr{Cvoid}}()
    handlers_installed = false
    try
        validate_output_location(output_dir, run_id)
        ensure_output_parent(output_dir)
        output_location_valid = true
        metadata["executable_sha256"] = sha256_file(@__FILE__)
        alpha_low = decimal_fraction(options["--alpha-low"]; label="alpha_low")
        metadata["alpha_low"] = fraction_json(alpha_low)
        require_alpha_low(alpha_low; token=options["--alpha-low"])
        previous_handlers = install_signal_handlers()
        handlers_installed = true
        runtime = runtime_loader()
        poll_signal!()

        verify_file_identity(options["--spec-file"], config.specification_sha256,
                             "frozen step2a specification")
        metadata["specification_sha256"] = config.specification_sha256
        poll_signal!()
        verify_file_identity(options["--erratum-file"], config.erratum_sha256,
                             "frozen step2a erratum")
        metadata["erratum_sha256"] = config.erratum_sha256
        poll_signal!()
        verify_file_identity(options["--grant-record"], options["--grant-sha256"],
                             "Owner w grant record")
        poll_signal!()
        verify_file_identity(options["--review-record"], options["--review-sha256"],
                             "independent code review")
        poll_signal!()
        sample_bytes = verify_file_identity(options["--sample-file"], config.sample_sha256,
                                            "public M33 sample")
        poll_signal!()
        metadata["sample_sha256"] = config.sample_sha256
        rows = sample_parser(sample_bytes)
        length(rows) == config.sample_rows ||
            throw(step_error("SAMPLE_ROW_COUNT_MISMATCH",
                             "the hash-bound public sample row count does not match";
                             stage="preflight"))
        poll_signal!()
        mu_points = point_builder(rows)
        poll_signal!()
        pairs = select_pairs(rows, mu_points)
        poll_signal!()
        metadata["input_row_count"] = length(rows)
        record = execute_pairs(pairs, runtime; alpha_low,
                               output_dir,
                               run_metadata=Dict{String,Any}(
                                   "run_id" => run_id,
                                   "grant_sha256" => options["--grant-sha256"],
                                   "review_sha256" => options["--review-sha256"],
                               ),
                               input_metadata=metadata,
                               evaluator,
                               signal_state=_SIGNAL_STATE)
        return record["exit_status"]
    catch err
        if err isa Step2aError
            if output_location_valid && !ispath(output_dir)
                try
                    preentry_record(output_dir, err, metadata, started_utc, runtime)
                catch
                    # Preserve the original pre-entry cause and never replace an existing run record.
                end
            end
            return 2
        end
        if output_location_valid && !ispath(joinpath(output_dir, "run-record.json"))
            try
                isdir(output_dir) || mkdir(output_dir)
                write_interrupted_run_record(
                    output_dir,
                    Dict{String,Any}(
                        "run_id" => run_id,
                        "grant_sha256" => options["--grant-sha256"],
                        "review_sha256" => options["--review-sha256"],
                    ),
                    metadata, pairs, 0, started_utc, err, runtime)
            catch
                # Preserve the original interruption.
            end
        end
        return interruption_exit_status(err)
    finally
        handlers_installed && restore_signal_handlers(previous_handlers)
    end
end

end # module Cyax252WProgram

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    exit(Cyax252WProgram.main())
end
