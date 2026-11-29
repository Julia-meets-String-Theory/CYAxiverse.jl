"""A fail-closed error carrying a machine-readable implementation category."""
struct Step3Error <: Exception
    category::Symbol
    message::String
end

Base.showerror(io::IO, err::Step3Error) = print(io, err.category, ": ", err.message)

const BigRational = Rational{BigInt}
const FROZEN_ALPHA_AXIS = BigRational[BigInt(n)//BigInt(1000) for n in
    (20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70)]
const FROZEN_SPIN_AXIS = BigRational[BigInt(n)//BigInt(100) for n in
    (60, 66, 72, 78, 84, 90, 96)]
const FROZEN_IDENTITY_SHA256 = "9b5804fecbfc90a48c77a4a98eaea5c1634173fd8477f4dc70ab636be4a8c1ac"
const FROZEN_NODE_COUNT = length(FROZEN_ALPHA_AXIS) * length(FROZEN_SPIN_AXIS)
const PAIR_THRESHOLD_ERRATUM_SHA256 = "ad38a2166031906d6060cc70d53e3cae4bc07838d5e5c91175e7541b0d849e82"
const PREREGISTERED_NODE_MASS_MSUN = BigInt(1095393879)//BigInt(100000000)
const PAIR_THRESHOLD_DA = BigInt(1)//BigInt(10)
const PAIR_THRESHOLD_MODE_COUNT = BigInt(1)
const PAIR_THRESHOLD_N_SCALE = BigInt(10)^76
const PAIR_THRESHOLD_HBAR_EV_SECONDS = BigInt(6582119)//BigInt(10)^22
const PAIR_THRESHOLD_TAU_BH_SECONDS = BigInt(94672800000000)
const FROZEN_W_IDENTITIES = (
    run_record_content_sha256="d8cf23dc9402ddf20453c806ea0e98843ab54ba8de5fe327b66935807f978056",
    run_record_compressed_sha256="4bdb2c01a7e0a6ad8be6a47e6a8bfb5817db88ec7711849006e29e68086ba1cc",
    results_content_sha256="472eefceb49caaf11feedd5a8cb3c2da1d6a255125abb7d7728664d622358c77",
    results_compressed_sha256="38590bfbc797bfafba797a32191abb5190dbea4be3be8281c7005f27f33aabe3",
)
const FROZEN_W_SELECTED_COUNT = 57519
const ALPHA_LOW = BigInt(1)//BigInt(50)
const GRID_SWITCH = BigInt(1)//BigInt(20)
const B_INT = BigInt(1)//BigInt(1000)
const GRID_HALF_WIDTH = BigInt(1)//BigInt(100)
const LOW_FLOOR = BigInt(1)//BigInt(20)
const SUPERRADIANT_SPIN_MIN = BigInt(3)//BigInt(5)
const SUPERRADIANT_SPIN_MAX = BigInt(199)//BigInt(200)

struct TensorNode
    id::String
    alpha::BigRational
    spin::BigRational
    function TensorNode(id::AbstractString, alpha::Rational, spin::Rational)
        isempty(id) && throw(ArgumentError("node identity must not be empty"))
        a = BigRational(BigInt(numerator(alpha)), BigInt(denominator(alpha)))
        s = BigRational(BigInt(numerator(spin)), BigInt(denominator(spin)))
        a > 0 || throw(ArgumentError("alpha must be positive"))
        0 < s < 1 || throw(ArgumentError("spin must lie strictly between zero and one"))
        new(String(id), a, s)
    end
end

struct GridSpec
    alpha_axis::Vector{BigRational}
    spin_axis::Vector{BigRational}
    expected_node_count::Int
    identity_sha256::String
    function GridSpec(alpha_axis, spin_axis, expected_node_count::Integer,
                     identity_sha256::AbstractString)
        aa = BigRational[BigRational(BigInt(numerator(x)), BigInt(denominator(x)))
                         for x in alpha_axis]
        ss = BigRational[BigRational(BigInt(numerator(x)), BigInt(denominator(x)))
                         for x in spin_axis]
        length(aa) >= 2 || throw(ArgumentError("alpha axis needs at least two values"))
        length(ss) >= 2 || throw(ArgumentError("spin axis needs at least two values"))
        issorted(aa) && allunique(aa) || throw(ArgumentError("alpha axis must be strictly ordered"))
        issorted(ss) && allunique(ss) || throw(ArgumentError("spin axis must be strictly ordered"))
        expected_node_count == length(aa) * length(ss) ||
            throw(ArgumentError("node count must match the Cartesian grid"))
        occursin(r"^[0-9a-f]{64}$", identity_sha256) ||
            throw(ArgumentError("grid identity must be a lowercase SHA-256"))
        new(aa, ss, Int(expected_node_count), String(identity_sha256))
    end
end

const FROZEN_GRID = GridSpec(FROZEN_ALPHA_AXIS, FROZEN_SPIN_AXIS,
                             FROZEN_NODE_COUNT, FROZEN_IDENTITY_SHA256)

struct FrozenNodeList
    nodes::Vector{TensorNode}
    content_sha256::String
    compressed_sha256::Union{Nothing,String}
    canonical_sha256::String
    source_path::String
end

function synthetic_node_list(nodes::Vector{TensorNode}; source_path="synthetic://node-list")
    bytes = Vector{UInt8}(codeunits(canonical_node_bytes(nodes)))
    digest = bytes2hex(SHA.sha256(bytes))
    return FrozenNodeList(copy(nodes), digest, nothing, digest, String(source_path))
end

function canonical_node_bytes(nodes::AbstractVector{TensorNode})
    lines = String["cyax252-node-list-v1"]
    for node in nodes
        push!(lines, join((escape_field(node.id), rational_text(node.alpha),
                           rational_text(node.spin)), '\t'))
    end
    return join(lines, "\n") * "\n"
end

"""Load and verify the frozen identity payload through explicit Julia callbacks.

The repository has no bound JSON or Zstandard dependency. Callers must provide
Julia decoder/parser callbacks; this keeps the package dependency set unchanged
and makes the missing reader boundary visible instead of guessing a format.
"""
function load_frozen_nodes(path::AbstractString;
                           expected_compressed_sha256::AbstractString,
                           expected_content_sha256::AbstractString,
                           decode::Function, parse_nodes::Function)
    occursin(r"^[0-9a-f]{64}$", expected_compressed_sha256) ||
        throw(Step3Error(:INVALID_IDENTITY, "compressed identity is not SHA-256"))
    occursin(r"^[0-9a-f]{64}$", expected_content_sha256) ||
        throw(Step3Error(:INVALID_IDENTITY, "content identity is not SHA-256"))
    isfile(path) || throw(Step3Error(:INPUT_UNAVAILABLE, "node-list file is unavailable"))
    compressed = read(path)
    compressed_sha = bytes2hex(SHA.sha256(compressed))
    compressed_sha == expected_compressed_sha256 ||
        throw(Step3Error(:IDENTITY_MISMATCH, "compressed node-list digest differs"))
    raw = decode(compressed)
    raw isa AbstractVector{UInt8} ||
        throw(Step3Error(:INVALID_DECODER_RESULT, "node-list decoder must return bytes"))
    content_sha = bytes2hex(SHA.sha256(raw))
    content_sha == expected_content_sha256 ||
        throw(Step3Error(:IDENTITY_MISMATCH, "uncompressed node-list digest differs"))
    nodes = parse_nodes(raw)
    nodes isa AbstractVector{TensorNode} ||
        throw(Step3Error(:INVALID_NODE_LIST, "node-list parser must return TensorNode values"))
    canonical_sha = bytes2hex(SHA.sha256(codeunits(canonical_node_bytes(nodes))))
    return FrozenNodeList(collect(nodes), content_sha, compressed_sha, canonical_sha,
                          String(path))
end

function validate_node_list(node_list::FrozenNodeList, grid::GridSpec;
                            expected_identity_sha256::AbstractString=grid.identity_sha256)
    node_list.content_sha256 == expected_identity_sha256 ||
        throw(Step3Error(:IDENTITY_MISMATCH, "node-list content digest is not the frozen identity"))
    canonical_sha = bytes2hex(SHA.sha256(codeunits(canonical_node_bytes(node_list.nodes))))
    canonical_sha == node_list.canonical_sha256 ||
        throw(Step3Error(:NODE_LIST_MUTATED, "node values differ from their parsed canonical identity"))
    length(node_list.nodes) == grid.expected_node_count ||
        throw(Step3Error(:NODE_COUNT_MISMATCH, "node count does not match the frozen grid"))
    ids = getfield.(node_list.nodes, :id)
    allunique(ids) || throw(Step3Error(:DUPLICATE_NODE_ID, "node identities are not unique"))
    coordinates = [(node.alpha, node.spin) for node in node_list.nodes]
    allunique(coordinates) || throw(Step3Error(:DUPLICATE_NODE, "node coordinates are not unique"))
    expected = Set((alpha, spin) for alpha in grid.alpha_axis for spin in grid.spin_axis)
    Set(coordinates) == expected ||
        throw(Step3Error(:GRID_MISMATCH, "node coordinates do not equal the frozen Cartesian grid"))
    ordered_expected = [(alpha, spin) for alpha in grid.alpha_axis for spin in grid.spin_axis]
    coordinates == ordered_expected ||
        throw(Step3Error(:NODE_ORDER_MISMATCH, "node order differs from alpha-major, spin-minor grid order"))
    return nothing
end

"""Return positive-weight vertices in the unique closed-grid bilinear cell."""
function bilinear_weights(grid::GridSpec, alpha::Rational, spin::Rational)
    a = BigRational(BigInt(numerator(alpha)), BigInt(denominator(alpha)))
    s = BigRational(BigInt(numerator(spin)), BigInt(denominator(spin)))
    (first(grid.alpha_axis) <= a <= last(grid.alpha_axis)) ||
        throw(Step3Error(:OUTSIDE_GRID, "alpha lies outside the closed interpolation grid"))
    (first(grid.spin_axis) <= s <= last(grid.spin_axis)) ||
        throw(Step3Error(:OUTSIDE_GRID, "spin lies outside the closed interpolation grid"))
    ia = searchsortedlast(grid.alpha_axis, a)
    is = searchsortedlast(grid.spin_axis, s)
    ia == length(grid.alpha_axis) && (ia -= 1)
    is == length(grid.spin_axis) && (is -= 1)
    ta = (a - grid.alpha_axis[ia]) / (grid.alpha_axis[ia + 1] - grid.alpha_axis[ia])
    ts = (s - grid.spin_axis[is]) / (grid.spin_axis[is + 1] - grid.spin_axis[is])
    candidates = ((ia, is, (1 - ta) * (1 - ts)),
                  (ia + 1, is, ta * (1 - ts)),
                  (ia, is + 1, (1 - ta) * ts),
                  (ia + 1, is + 1, ta * ts))
    return [(grid.alpha_axis[i], grid.spin_axis[j], weight)
            for (i, j, weight) in candidates if weight > 0]
end

struct KernelJob
    precision::Int
    bits::Int
    depth::Int
end

const KERNEL_JOBS = (KernelJob(80, 269, 8000), KernelJob(80, 269, 16000),
                     KernelJob(120, 402, 8000), KernelJob(120, 402, 16000))

struct KernelObservation{R,D}
    status::Symbol
    omega_r_eV::R
    w_eV::R
    diagnostics::D
end

KernelObservation(status::Symbol, omega_r_eV, w_eV; diagnostics=NamedTuple()) =
    KernelObservation(status, omega_r_eV, w_eV, diagnostics)

struct PairCheck
    left_job::Int
    right_job::Int
    kind::Symbol
    status::Symbol
    left_omega_r_eV::Any
    right_omega_r_eV::Any
    left_w_eV::Any
    right_w_eV::Any
    real_numerator_eV::Any
    real_denominator_eV::Any
    relative_real::Any
    w_numerator_eV::Any
    w_denominator_eV::Any
    relative_w::Any
    scaled_numerator_eV::Any
    scaled_denominator_eV::Any
    threshold_scaled::Any
    real_limit::Any
    w_relative_limit::Any
    threshold_scaled_limit::Any
    accepted_clause::Union{Nothing,Symbol}
    detail::Symbol
end

function PairCheck(left_job::Integer, right_job::Integer, kind::Symbol, status::Symbol;
                   left_omega_r_eV=nothing, right_omega_r_eV=nothing,
                   left_w_eV=nothing, right_w_eV=nothing,
                   real_numerator_eV=nothing, real_denominator_eV=nothing,
                   relative_real=nothing, w_numerator_eV=nothing,
                   w_denominator_eV=nothing, relative_w=nothing,
                   scaled_numerator_eV=nothing, scaled_denominator_eV=nothing,
                   threshold_scaled=nothing, real_limit=nothing,
                   w_relative_limit=nothing, threshold_scaled_limit=nothing,
                   accepted_clause=nothing, detail::Symbol)
    return PairCheck(Int(left_job), Int(right_job), kind, status,
                     left_omega_r_eV, right_omega_r_eV, left_w_eV, right_w_eV,
                     real_numerator_eV, real_denominator_eV, relative_real,
                     w_numerator_eV, w_denominator_eV, relative_w,
                     scaled_numerator_eV, scaled_denominator_eV, threshold_scaled,
                     real_limit, w_relative_limit, threshold_scaled_limit,
                     accepted_clause, detail)
end

struct NodeBuildResult
    node::TensorNode
    mass_msun::Any
    mu_eV::Any
    threshold_eV::Any
    status::Symbol
    jobs::Vector{Any}
    pairs::Vector{Any}
    r_value::Any
    margin::Any
    failure::Union{Nothing,Symbol}
end

struct RTable
    node_list::FrozenNodeList
    grid::GridSpec
    rows::Vector{NodeBuildResult}
    builder_identity::String
    kernel_config_identity::String
    bytes::Vector{UInt8}
    sha256::String
end

_arb(field::Nemo.ArbField, x::Nemo.ArbFieldElem) = field(x)
_arb(field::Nemo.ArbField, x::Rational) = field(Nemo.QQ(x))
_arb(field::Nemo.ArbField, x::Integer) = field(x)
_arb(field::Nemo.ArbField, x::AbstractFloat) = field(x)

function _exact_mass_ratio(mass_msun::Rational)
    return BigRational(BigInt(numerator(mass_msun)), BigInt(denominator(mass_msun)))
end
_exact_mass_ratio(mass_msun::Integer) = BigInt(mass_msun)//BigInt(1)

"""Return the exact r3 erratum-1 `N_Delta` for a positive solar mass.

The frozen source identity is `PAIR_THRESHOLD_ERRATUM_SHA256`.
"""
function pair_threshold_n_delta(
        mass_msun::Union{Rational,Integer}=PREREGISTERED_NODE_MASS_MSUN)
    mass = _exact_mass_ratio(mass_msun)
    mass > 0 || throw(ArgumentError("node mass must be positive"))
    da = PAIR_THRESHOLD_DA
    mode_count = PAIR_THRESHOLD_MODE_COUNT
    return PAIR_THRESHOLD_N_SCALE * (da / (BigInt(1)//BigInt(10))) *
           (mass / BigInt(10))^2 / mode_count
end

"""Compute the frozen erratum-1 pair screen in an Arb field."""
function pair_threshold_eV(field::Nemo.ArbField;
                           mass_msun::Union{Rational,Integer}=PREREGISTERED_NODE_MASS_MSUN)
    n_delta = pair_threshold_n_delta(mass_msun)
    n_delta > 1 || throw(ArgumentError("N_Delta must exceed one for a positive threshold"))
    return log(_arb(field, n_delta)) * _arb(field, PAIR_THRESHOLD_HBAR_EV_SECONDS) /
           _arb(field, PAIR_THRESHOLD_TAU_BH_SECONDS)
end

function _finite_positive(x)
    Nemo.isfinite(x) && Nemo.is_positive(x)
end

function _relative_difference(left, right)
    denominator = max(abs(left), abs(right))
    _finite_positive(denominator) || return nothing
    return abs(left - right) / denominator
end

function _job_pairs()
    return ((1, 3, :precision), (2, 4, :precision),
            (1, 2, :depth), (3, 4, :depth))
end

function _pair_check(left_index::Int, right_index::Int, kind::Symbol,
                     left::KernelObservation, right::KernelObservation,
                     field::Nemo.ArbField, threshold_eV)
    kind in (:precision, :depth) || throw(ArgumentError("unknown kernel pair kind"))
    real_limit = _arb(field, BigInt(1)//BigInt(10)^8)
    w_limit = _arb(field, kind == :precision ? BigInt(1)//BigInt(10)^8 :
                                                    BigInt(1)//BigInt(10)^4)
    scaled_limit = _arb(field, BigInt(1)//BigInt(10)^6)
    threshold = try
        _arb(field, threshold_eV)
    catch
        nothing
    end
    base = (; real_limit, w_relative_limit=w_limit,
            threshold_scaled_limit=scaled_limit,
            scaled_denominator_eV=threshold)
    (left.status == :ROOT_QUALIFIED && right.status == :ROOT_QUALIFIED) ||
        return PairCheck(left_index, right_index, kind, :unavailable;
                         base..., detail=:job_unqualified)
    lr = _arb(field, left.omega_r_eV)
    rr = _arb(field, right.omega_r_eV)
    lw = _arb(field, left.w_eV)
    rw = _arb(field, right.w_eV)
    raw = (; left_omega_r_eV=lr, right_omega_r_eV=rr,
           left_w_eV=lw, right_w_eV=rw, base...)
    all(Nemo.isfinite, (lr, rr, lw, rw)) ||
        return PairCheck(left_index, right_index, kind, :failed;
                         raw..., detail=:nonfinite_component)
    (Nemo.contains_zero(lw) || Nemo.contains_zero(rw)) &&
        return PairCheck(left_index, right_index, kind, :failed;
                         raw..., detail=:zero_growth)
    left_sign = Nemo.is_positive(lw) ? 1 : Nemo.is_negative(lw) ? -1 : 0
    right_sign = Nemo.is_positive(rw) ? 1 : Nemo.is_negative(rw) ? -1 : 0
    (left_sign == 0 || right_sign == 0) &&
        return PairCheck(left_index, right_index, kind, :failed;
                         raw..., detail=:uncertain_growth_sign)
    left_sign != right_sign &&
        return PairCheck(left_index, right_index, kind, :failed;
                         raw..., detail=:opposite_growth_sign)
    real_numerator = abs(lr - rr)
    real_denominator = max(abs(lr), abs(rr))
    w_numerator = abs(lw - rw)
    w_denominator = max(abs(lw), abs(rw))
    dr = _finite_positive(real_denominator) ? real_numerator / real_denominator : nothing
    dw = _finite_positive(w_denominator) ? w_numerator / w_denominator : nothing
    scaled_numerator = field(2) * w_numerator
    pair_values = (; raw..., real_numerator_eV=real_numerator,
                   real_denominator_eV=real_denominator, relative_real=dr,
                   w_numerator_eV=w_numerator, w_denominator_eV=w_denominator,
                   relative_w=dw, scaled_numerator_eV=scaled_numerator)
    (isnothing(dr) || isnothing(dw)) &&
        return PairCheck(left_index, right_index, kind, :unavailable;
                         pair_values..., detail=:undefined_relative_difference)
    _finite_positive(threshold) ||
        return PairCheck(left_index, right_index, kind, :unavailable;
                         pair_values..., detail=:invalid_threshold)
    scaled = scaled_numerator / threshold
    real_ok = Nemo.is_nonnegative(real_limit - dr)
    w_ok = Nemo.is_nonnegative(w_limit - dw)
    scaled_ok = Nemo.is_nonnegative(scaled_limit - scaled)
    clause = w_ok ? :relative : scaled_ok ? :threshold_scaled : nothing
    accepted = real_ok && !isnothing(clause)
    return PairCheck(left_index, right_index, kind,
                     accepted ? :passed : :failed;
                     pair_values..., threshold_scaled=scaled,
                     accepted_clause=accepted ? clause : nothing,
                     detail=accepted ? :within_rule :
                           (!real_ok ? :real_tolerance : :growth_tolerance))
end

function _node_result(node::TensorNode, mass_msun, mu_eV, threshold_eV,
                      observations::Vector{Any}, field::Nemo.ArbField)
    length(observations) == length(KERNEL_JOBS) ||
        throw(Step3Error(:KERNEL_JOB_COUNT, "each node needs exactly four independent jobs"))
    pairs = Any[_pair_check(i, j, kind, observations[i], observations[j],
                            field, threshold_eV) for (i, j, kind) in _job_pairs()]
    margin_values = [pair.relative_w for pair in pairs if !isnothing(pair.relative_w)]
    margin = isempty(margin_values) ? nothing : maximum(margin_values)
    all_qualified = all(pair.status == :passed for pair in pairs)
    reference = observations[4]
    if all_qualified && reference.status == :ROOT_QUALIFIED
        alpha = _arb(field, node.alpha)
        spin = _arb(field, node.spin)
        mu = _arb(field, mu_eV)
        carrier = spin * mu * alpha^8 / field(48)
        _finite_positive(carrier) ||
            return NodeBuildResult(node, mass_msun, mu_eV, threshold_eV,
                                   :REFERENCE_LIMITED, observations, pairs,
                                   nothing, margin, :invalid_carrier)
        w = _arb(field, reference.w_eV)
        Nemo.isfinite(w) ||
            return NodeBuildResult(node, mass_msun, mu_eV, threshold_eV,
                                   :REFERENCE_LIMITED, observations, pairs,
                                   nothing, margin, :nonfinite_reference_growth)
        ratio = w / carrier
        Nemo.isfinite(ratio) ||
            return NodeBuildResult(node, mass_msun, mu_eV, threshold_eV,
                                   :REFERENCE_LIMITED, observations, pairs,
                                   nothing, margin, :nonfinite_table_ratio)
        return NodeBuildResult(node, mass_msun, mu_eV, threshold_eV, :QUALIFIED,
                               observations, pairs, ratio, margin, nothing)
    end
    failures = [pair.detail for pair in pairs if pair.status != :passed]
    failure = isempty(failures) ? :none : first(failures)
    return NodeBuildResult(node, mass_msun, mu_eV, threshold_eV, :REFERENCE_LIMITED,
                           observations, pairs, nothing, margin, failure)
end

function build_r_table(node_list::FrozenNodeList, grid::GridSpec;
                       expected_identity_sha256::AbstractString=grid.identity_sha256,
                       mass_for_node::Function=node -> PREREGISTERED_NODE_MASS_MSUN,
                       mu_for_node::Function,
                       threshold_for_node::Union{Nothing,Function}=nothing,
                       kernel_job::Function,
                       builder_identity::AbstractString,
                       kernel_config_identity::AbstractString,
                       comparison_bits::Integer=402)
    validate_node_list(node_list, grid; expected_identity_sha256)
    occursin(r"^[0-9a-f]{64}$", builder_identity) ||
        throw(Step3Error(:INVALID_IDENTITY, "builder identity must be a lowercase SHA-256"))
    occursin(r"^[0-9a-f]{64}$", kernel_config_identity) ||
        throw(Step3Error(:INVALID_IDENTITY, "kernel configuration identity must be SHA-256"))
    field = Nemo.ArbField(Int(comparison_bits))
    rows = NodeBuildResult[]
    for node in node_list.nodes
        mass = mass_for_node(node)
        mu = mu_for_node(node)
        threshold = isnothing(threshold_for_node) ?
                    pair_threshold_eV(field; mass_msun=mass) :
                    threshold_for_node(node)
        _finite_positive(_arb(field, mass)) ||
            throw(Step3Error(:INVALID_NODE_INPUT, "kernel mass must be finite and positive"))
        _finite_positive(_arb(field, mu)) ||
            throw(Step3Error(:INVALID_NODE_INPUT, "kernel mu must be finite and positive"))
        observations = Any[]
        context = (mass_msun=mass, mu_eV=mu, threshold_eV=threshold)
        for job in KERNEL_JOBS
            result = kernel_job(node, job, context)
            result isa KernelObservation ||
                throw(Step3Error(:INVALID_KERNEL_CALLBACK, "kernel callback must return KernelObservation"))
            push!(observations, result)
        end
        push!(rows, _node_result(node, mass, mu, threshold, observations, field))
    end
    provisional = RTable(node_list, grid, rows, String(builder_identity),
                         String(kernel_config_identity), UInt8[], "")
    bytes = canonical_table_bytes(provisional)
    digest = bytes2hex(SHA.sha256(bytes))
    return RTable(node_list, grid, rows, String(builder_identity),
                  String(kernel_config_identity), bytes, digest)
end

function rational_text(x::Rational)
    return string(numerator(x), "/", denominator(x))
end

function _exact_bigfloat(x, bits::Integer)
    down, up = setprecision(BigFloat, Int(bits)) do
        (BigFloat(x, RoundDown), BigFloat(x, RoundUp))
    end
    down == up || throw(Step3Error(:INEXACT_SERIALIZATION,
                                   "Arb midpoint or radius did not convert exactly"))
    return Rational{BigInt}(down)
end

function _dyadic_text(q::Rational)
    n = BigInt(numerator(q))
    d = BigInt(denominator(q))
    q == 0 && return "0p0"
    exponent = 0
    while d > 1 && iseven(d)
        d ÷= 2
        exponent -= 1
    end
    d == 1 || throw(Step3Error(:NON_DYADIC_SERIALIZATION,
                               "Arb endpoint is not an exact dyadic"))
    while iseven(n)
        n ÷= 2
        exponent += 1
    end
    return string(n, "p", exponent)
end

function canonical_scalar(x::Nemo.ArbFieldElem)
    bits = Nemo.precision(parent(x))
    midpoint = Nemo.midpoint(x)
    radius = Nemo.radius(x)
    return string(_dyadic_text(_exact_bigfloat(midpoint, bits)), "+/-",
                  _dyadic_text(_exact_bigfloat(radius, bits)))
end
canonical_scalar(x::Rational) = rational_text(x)
canonical_scalar(x::Integer) = string(x)
canonical_scalar(x::AbstractFloat) = string("f64:", bitstring(Float64(x)))
canonical_scalar(x::Bool) = x ? "true" : "false"
canonical_scalar(x::Symbol) = String(x)
canonical_scalar(::Nothing) = "null"
canonical_scalar(x::AbstractString) = escape_field(x)
canonical_scalar(x) = escape_field(string(x))

function escape_field(x::AbstractString)
    return replace(String(x), "%" => "%25", "\t" => "%09",
                   "\n" => "%0A", "\r" => "%0D")
end

function _canonical_diagnostics(value)
    encoded = Pair{String,String}[]
    if value isa NamedTuple
        append!(encoded, (String(k) => canonical_scalar(v) for (k, v) in Base.pairs(value)))
    elseif value isa AbstractDict
        append!(encoded, (String(k) => canonical_scalar(v) for (k, v) in value))
    end
    sort!(encoded; by=first)
    return join((string(k, "=", v) for (k, v) in encoded), ";")
end

function canonical_table_bytes(table::RTable)
    lines = String[
        "cyax252-r-table-v1",
        string("builder\t", table.builder_identity),
        string("kernel-config\t", table.kernel_config_identity),
        string("node-list-content-sha256\t", table.node_list.content_sha256),
        string("node-list-compressed-sha256\t",
               something(table.node_list.compressed_sha256, "synthetic")),
        string("node-list-canonical-sha256\t", table.node_list.canonical_sha256),
        string("grid-sha256\t", table.grid.identity_sha256),
    ]
    for (row_index, row) in enumerate(table.rows)
        push!(lines, join(("node", string(row_index), escape_field(row.node.id),
                           rational_text(row.node.alpha), rational_text(row.node.spin),
                           canonical_scalar(row.mass_msun), canonical_scalar(row.mu_eV),
                           canonical_scalar(row.threshold_eV), String(row.status),
                           canonical_scalar(row.r_value),
                           canonical_scalar(row.margin), canonical_scalar(row.failure)), '\t'))
        for (job_index, observation) in enumerate(row.jobs)
            push!(lines, join(("job", string(row_index), string(job_index),
                               String(observation.status),
                               canonical_scalar(observation.omega_r_eV),
                               canonical_scalar(observation.w_eV),
                               _canonical_diagnostics(observation.diagnostics)), '\t'))
        end
        for (pair_index, pair) in enumerate(row.pairs)
            push!(lines, join(("pair", string(row_index), string(pair_index),
                               string(pair.left_job), string(pair.right_job),
                               String(pair.kind), String(pair.status),
                               canonical_scalar(pair.left_omega_r_eV),
                               canonical_scalar(pair.right_omega_r_eV),
                               canonical_scalar(pair.left_w_eV),
                               canonical_scalar(pair.right_w_eV),
                               canonical_scalar(pair.real_numerator_eV),
                               canonical_scalar(pair.real_denominator_eV),
                               canonical_scalar(pair.relative_real),
                               canonical_scalar(pair.w_numerator_eV),
                               canonical_scalar(pair.w_denominator_eV),
                               canonical_scalar(pair.relative_w),
                               canonical_scalar(pair.scaled_numerator_eV),
                               canonical_scalar(pair.scaled_denominator_eV),
                               canonical_scalar(pair.threshold_scaled),
                               canonical_scalar(pair.real_limit),
                               canonical_scalar(pair.w_relative_limit),
                               canonical_scalar(pair.threshold_scaled_limit),
                               canonical_scalar(pair.accepted_clause), String(pair.detail)), '\t'))
        end
    end
    return Vector{UInt8}(codeunits(join(lines, "\n") * "\n"))
end

function verify_table(table::RTable)
    current = canonical_table_bytes(table)
    current == table.bytes ||
        throw(Step3Error(:TABLE_CONTENT_CHANGED, "in-memory table differs from its hashed serialization"))
    bytes2hex(SHA.sha256(current)) == table.sha256 ||
        throw(Step3Error(:TABLE_HASH_MISMATCH, "table digest does not match its serialization"))
    return table.sha256
end

function _node_row_map(table::RTable)
    return Dict((row.node.alpha, row.node.spin) => row for row in table.rows)
end

function interpolate_r(table::RTable, alpha::Rational, spin::Rational)
    verify_table(table)
    weights = bilinear_weights(table.grid, alpha, spin)
    rows = _node_row_map(table)
    field = nothing
    terms = Any[]
    margin_values = Any[]
    for (a, s, weight) in weights
        row = get(rows, (a, s), nothing)
        isnothing(row) && throw(Step3Error(:MISSING_NODE, "positive-weight grid vertex is missing"))
        row.status == :QUALIFIED ||
            throw(Step3Error(:REFERENCE_LIMITED, "positive-weight grid vertex is not qualified"))
        push!(terms, (row.r_value, weight))
        isnothing(row.margin) &&
            throw(Step3Error(:MARGIN_UNAVAILABLE, "positive-weight grid vertex has no pair margin"))
        push!(margin_values, row.margin)
    end
    first_value = first(terms)[1]
    total = zero(first_value)
    for (value, weight) in terms
        total += value * weight
    end
    return (r=total, margin=maximum(margin_values), vertices=weights)
end

struct RateInput{T}
    alpha::BigRational
    spin::BigRational
    mu_eV::T
    mu25_eV25::BigRational
    row_id::Int
    omega_h_eV::T
    threshold_gamma_eV::T
    function RateInput(alpha::Rational, spin::Rational, mu_eV::T,
                       mu25_eV25::Rational, row_id::Integer,
                       omega_h_eV::T, threshold_gamma_eV::T) where {T}
        a = BigRational(BigInt(numerator(alpha)), BigInt(denominator(alpha)))
        s = BigRational(BigInt(numerator(spin)), BigInt(denominator(spin)))
        key = BigRational(BigInt(numerator(mu25_eV25)), BigInt(denominator(mu25_eV25)))
        a > 0 || throw(ArgumentError("alpha must be positive"))
        0 < s < 1 || throw(ArgumentError("spin must lie strictly between zero and one"))
        key > 0 || throw(ArgumentError("mu^25 identity must be positive"))
        row_id > 0 || throw(ArgumentError("row_id must be a positive original row index"))
        new{T}(a, s, mu_eV, key, Int(row_id), omega_h_eV, threshold_gamma_eV)
    end
end

"""Identity-checked view of one released, dimensionless w result row.

The Julia decoder that constructs this value must verify the content and
compressed digests of both bound source files before it returns any row.
"""
struct WBinding
    status::Symbol
    mu25_eV25::BigRational
    row_id::Int
    w_dimensionless::Any
    precision_bits::Int
    run_record_content_sha256::String
    run_record_compressed_sha256::String
    results_content_sha256::String
    results_compressed_sha256::String
end

function WBinding(status::Symbol, mu25_eV25::Rational, row_id::Integer,
                  w_dimensionless, precision_bits::Integer,
                  run_record_content_sha256::AbstractString,
                  run_record_compressed_sha256::AbstractString,
                  results_content_sha256::AbstractString,
                  results_compressed_sha256::AbstractString)
    key = BigRational(BigInt(numerator(mu25_eV25)), BigInt(denominator(mu25_eV25)))
    return WBinding(status, key, Int(row_id), w_dimensionless, Int(precision_bits),
                    String(run_record_content_sha256),
                    String(run_record_compressed_sha256),
                    String(results_content_sha256), String(results_compressed_sha256))
end

"""Load one released `w` row after checking both frozen artifacts.

The byte decoder and JSON parsers are Julia callbacks because this project does
not bind Zstandard or JSON packages. `parse_run_record` returns a NamedTuple
with `status`, `precision_bits`, and `completed_count`. `parse_results` returns
NamedTuples with `status`, `mu25_eV25`, `row_id`, `w_significand`, and
`w_exponent2`. The returned `WBinding` retains both compressed and content
identities for later endpoint provenance.
"""
function load_w_binding(run_record_path::AbstractString, results_path::AbstractString,
                        mu25_eV25::Rational, row_id::Integer;
                        decode_zstd::Function, parse_run_record::Function,
                        parse_results::Function,
                        expected_identity::NamedTuple=FROZEN_W_IDENTITIES,
                        expected_count::Integer=FROZEN_W_SELECTED_COUNT,
                        field::Nemo.ArbField=Nemo.ArbField(402))
    field_bits = Nemo.precision(field)
    field_bits == 402 ||
        throw(Step3Error(:W_PRECISION_MISMATCH, "released w data must be decoded at 402 bits"))
    run_compressed = read(run_record_path)
    results_compressed = read(results_path)
    run_compressed_sha = bytes2hex(SHA.sha256(run_compressed))
    results_compressed_sha = bytes2hex(SHA.sha256(results_compressed))
    run_compressed_sha == expected_identity.run_record_compressed_sha256 ||
        throw(Step3Error(:W_IDENTITY_MISMATCH, "compressed run-record digest differs"))
    results_compressed_sha == expected_identity.results_compressed_sha256 ||
        throw(Step3Error(:W_IDENTITY_MISMATCH, "compressed results digest differs"))
    run_raw = decode_zstd(run_compressed)
    results_raw = decode_zstd(results_compressed)
    (run_raw isa AbstractVector{UInt8} && results_raw isa AbstractVector{UInt8}) ||
        throw(Step3Error(:INVALID_DECODER_RESULT, "w decoder must return byte vectors"))
    run_content_sha = bytes2hex(SHA.sha256(run_raw))
    results_content_sha = bytes2hex(SHA.sha256(results_raw))
    run_content_sha == expected_identity.run_record_content_sha256 ||
        throw(Step3Error(:W_IDENTITY_MISMATCH, "run-record content digest differs"))
    results_content_sha == expected_identity.results_content_sha256 ||
        throw(Step3Error(:W_IDENTITY_MISMATCH, "results content digest differs"))
    run_record = parse_run_record(run_raw)
    (run_record isa NamedTuple && haskey(run_record, :status) &&
     haskey(run_record, :precision_bits) && haskey(run_record, :selected_count) &&
     haskey(run_record, :completed_count)) ||
        throw(Step3Error(:INVALID_W_RUN_RECORD, "run-record parser returned an incomplete value"))
    run_record.status == :COMPLETE && run_record.precision_bits == field_bits &&
        run_record.selected_count == expected_count &&
        run_record.completed_count == run_record.selected_count ||
        throw(Step3Error(:INVALID_W_RUN_RECORD, "w run is not complete at the frozen precision"))
    records = parse_results(results_raw)
    records isa AbstractVector ||
        throw(Step3Error(:INVALID_W_RESULTS, "results parser must return a vector"))
    length(records) == run_record.selected_count ||
        throw(Step3Error(:W_BINDING_INTEGRITY_FAILURE,
                         "released results count differs from the complete run record"))
    key = BigRational(BigInt(numerator(mu25_eV25)), BigInt(denominator(mu25_eV25)))
    matches = [record for record in records if record isa NamedTuple &&
               haskey(record, :mu25_eV25) && haskey(record, :row_id) &&
               record.mu25_eV25 == key && record.row_id == row_id]
    length(matches) == 1 ||
        throw(Step3Error(:W_BINDING_INTEGRITY_FAILURE,
                         "released results do not contain exactly one matching key and row"))
    record = only(matches)
    (haskey(record, :status) && haskey(record, :w_significand) &&
     haskey(record, :w_exponent2) && record.status == :COMPLETE) ||
        throw(Step3Error(:W_BINDING_INTEGRITY_FAILURE,
                         "matching released row is not a complete w record"))
    significand = tryparse(BigInt, String(record.w_significand))
    isnothing(significand) &&
        throw(Step3Error(:INVALID_W_VALUE, "w significand is not an integer"))
    exponent2 = Int(record.w_exponent2)
    abs(exponent2) <= 1_000_000 ||
        throw(Step3Error(:INVALID_W_VALUE, "w exponent is outside the bounded dyadic range"))
    w_exact = exponent2 >= 0 ? (significand * (BigInt(2)^exponent2)) // BigInt(1) :
                                significand // (BigInt(2)^(-exponent2))
    w_value = field(Nemo.QQ(w_exact))
    return WBinding(:COMPLETE, key, Int(row_id), w_value, field_bits,
                    run_content_sha, run_compressed_sha,
                    results_content_sha, results_compressed_sha)
end

struct SuperRadPoint
    status::Symbol
    omega_r_eV::Any
    w_eV::Any
    y::Float64
    y_map_intact::Bool
    grid_domain::Bool
    expected_beyond_grid_nan::Bool
    detail::Symbol
end

struct RateResult
    status::Symbol
    source::Symbol
    w_eV::Any
    gamma_low_eV::Any
    gamma_high_eV::Any
    omega_r_eV::Any
    half_width::Any
    w_widening::Any
    saturation_strip::Union{Nothing,Bool}
    w_run_record_content_sha256::Union{Nothing,String}
    w_run_record_compressed_sha256::Union{Nothing,String}
    w_results_content_sha256::Union{Nothing,String}
    w_results_compressed_sha256::Union{Nothing,String}
    detail::Symbol
end

function RateResult(status::Symbol, source::Symbol, w_eV, gamma_low_eV,
                    gamma_high_eV, omega_r_eV, half_width, w_widening,
                    saturation_strip::Union{Nothing,Bool}, detail::Symbol;
                    w_run_record_content_sha256=nothing,
                    w_run_record_compressed_sha256=nothing,
                    w_results_content_sha256=nothing,
                    w_results_compressed_sha256=nothing)
    return RateResult(status, source, w_eV, gamma_low_eV, gamma_high_eV,
                      omega_r_eV, half_width, w_widening, saturation_strip,
                      w_run_record_content_sha256, w_run_record_compressed_sha256,
                      w_results_content_sha256, w_results_compressed_sha256, detail)
end

function _max_enclosed(values...)
    isempty(values) && throw(ArgumentError("max requires values"))
    return foldl(max, values)
end

function _finite_real_positive(x)
    isfinite(x) && x > 0
end

function _widened_gamma(w, delta)
    (isfinite(w) && isfinite(delta) && delta >= 0) ||
        throw(Step3Error(:INVALID_BAND, "rate or relative half-width is nonfinite or invalid"))
    left = 2 * w * (1 - delta)
    right = 2 * w * (1 + delta)
    return min(left, right), max(left, right)
end

function _saturation_strip(omega_h, omega_r)
    _finite_real_positive(omega_h) && isfinite(omega_r) || return nothing
    return abs(omega_h - omega_r) < (BigInt(1)//BigInt(100000)) * omega_h
end

function _valid_w_binding(entry, input::RateInput)
    entry isa WBinding || return false
    entry.status == :COMPLETE || return false
    entry.mu25_eV25 == input.mu25_eV25 || return false
    entry.row_id == input.row_id || return false
    entry.precision_bits == 402 || return false
    entry.run_record_content_sha256 == FROZEN_W_IDENTITIES.run_record_content_sha256 || return false
    entry.run_record_compressed_sha256 == FROZEN_W_IDENTITIES.run_record_compressed_sha256 || return false
    entry.results_content_sha256 == FROZEN_W_IDENTITIES.results_content_sha256 || return false
    entry.results_compressed_sha256 == FROZEN_W_IDENTITIES.results_compressed_sha256 || return false
    entry.w_dimensionless isa Nemo.ArbFieldElem || return false
    Nemo.precision(parent(entry.w_dimensionless)) == entry.precision_bits || return false
    return Nemo.isfinite(entry.w_dimensionless) && Nemo.is_nonnegative(entry.w_dimensionless)
end

"""Evaluate the frozen low/grid dispatch without deciding a population verdict.

Callbacks are explicit so tests can use synthetic data. The grid callback must
return a `SuperRadPoint`; the low-real callback returns a Float64/Arb value in
eV. A missing seam bound or failed table dependency returns unresolved.
"""
function production_rate(input::RateInput, table::RTable;
                         superrad_grid::Function,
                         low_real_frequency::Function,
                         w_lookup::Function,
                         seam_discrepancy,
                         alpha_low::Rational=ALPHA_LOW)
    alpha_low == ALPHA_LOW ||
        throw(Step3Error(:ALPHA_LOW_MISMATCH, "production dispatch requires frozen alpha_low=1/50"))
    if input.alpha < GRID_SWITCH
        isnothing(seam_discrepancy) &&
            return RateResult(:unresolved, :low_table, nothing, nothing, nothing,
                              nothing, nothing, nothing, nothing, :seam_bound_unavailable)
        projected_alpha = max(input.alpha, alpha_low)
        interp = try
            interpolate_r(table, projected_alpha, input.spin)
        catch err
            err isa Step3Error || rethrow()
            return RateResult(:unresolved, :low_table, nothing, nothing, nothing,
                              nothing, nothing, nothing, nothing, err.category)
        end
        alpha = _arb(parent(input.mu_eV), input.alpha)
        spin = _arb(parent(input.mu_eV), input.spin)
        carrier = spin * input.mu_eV * alpha^8 / 48
        w_production = carrier * interp.r
        h = interp.margin
        base_delta = _max_enclosed(h + _arb(parent(h), B_INT),
                                   _arb(parent(h), LOW_FLOOR),
                                   _arb(parent(h), seam_discrepancy))
        w_width = nothing
        delta = base_delta
        if input.alpha < alpha_low
            entry = w_lookup(input.mu25_eV25, input.row_id)
            if !_valid_w_binding(entry, input)
                return RateResult(:unresolved, :low_table, nothing, nothing, nothing,
                                  nothing, nothing, nothing, nothing,
                                  :w_binding_integrity_failure)
            end
            w_width = entry.w_dimensionless
            delta += w_width
        end
        omega_r = low_real_frequency(input)
        if !isfinite(w_production) || !isfinite(omega_r) ||
           !_finite_real_positive(input.threshold_gamma_eV)
            return RateResult(:unresolved, :low_table, nothing, nothing, nothing,
                              nothing, nothing, w_width, nothing, :nonfinite_rate_component)
        end
        gamma_low, gamma_high = _widened_gamma(w_production, delta)
        saturation = _saturation_strip(input.omega_h_eV, omega_r)
        isnothing(saturation) &&
            return RateResult(:unresolved, :low_table, nothing, nothing, nothing,
                              nothing, nothing, w_width, nothing, :invalid_horizon_frequency)
        return RateResult(:finite, :low_table, w_production, gamma_low, gamma_high,
                          omega_r, delta, w_width, saturation, :ok;
                          w_run_record_content_sha256=input.alpha < alpha_low ?
                              FROZEN_W_IDENTITIES.run_record_content_sha256 : nothing,
                          w_run_record_compressed_sha256=input.alpha < alpha_low ?
                              FROZEN_W_IDENTITIES.run_record_compressed_sha256 : nothing,
                          w_results_content_sha256=input.alpha < alpha_low ?
                              FROZEN_W_IDENTITIES.results_content_sha256 : nothing,
                          w_results_compressed_sha256=input.alpha < alpha_low ?
                              FROZEN_W_IDENTITIES.results_compressed_sha256 : nothing)
    end

    point = superrad_grid(input)
    point isa SuperRadPoint ||
        throw(Step3Error(:INVALID_SUPERRAD_CALLBACK, "grid callback must return SuperRadPoint"))
    if point.status == :NON_SUPERRADIANT && point.grid_domain && point.y_map_intact &&
       point.y > 1 && point.expected_beyond_grid_nan
        return RateResult(:NON_SUPERRADIANT, :superrad_grid, nothing, nothing,
                          nothing, nothing, nothing, nothing, false,
                          :expected_y_gt_one_nan)
    end
    if point.status != :FINITE || !point.grid_domain || !point.y_map_intact ||
       isnothing(point.omega_r_eV) || isnothing(point.w_eV)
        return RateResult(:unresolved, :superrad_grid, nothing, nothing, nothing,
                          nothing, nothing, nothing, nothing, point.detail)
    end
    omega_r = point.omega_r_eV
    w_production = point.w_eV
    if !isfinite(omega_r) || !isfinite(w_production) ||
       !_finite_real_positive(input.threshold_gamma_eV)
        return RateResult(:unresolved, :superrad_grid, nothing, nothing, nothing,
                          nothing, nothing, nothing, nothing, :nonfinite_rate_component)
    end
    gamma_low, gamma_high = _widened_gamma(w_production, GRID_HALF_WIDTH)
    saturation = _saturation_strip(input.omega_h_eV, omega_r)
    isnothing(saturation) &&
        return RateResult(:unresolved, :superrad_grid, nothing, nothing, nothing,
                          nothing, nothing, nothing, nothing, :invalid_horizon_frequency)
    return RateResult(:finite, :superrad_grid, w_production, gamma_low, gamma_high,
                      omega_r, GRID_HALF_WIDTH, nothing, saturation, :ok)
end

struct RowEvidence
    identity_ok::Bool
    coordinates_ok::Bool
    input_domain_ok::Bool
    map_intact::Bool
    grid_domain::Bool
    y::Float64
    expected_beyond_grid_nan::Bool
    calculation_ok::Bool
    saturation_strip::Bool
    endpoint_compatibility::NTuple{2,Union{Nothing,Bool}}
    special_non_superradiant::Bool
    detail::Symbol
end

struct Tally
    counts::NamedTuple{(:C, :X, :B, :U),NTuple{4,Int}}
    total::Int
    raw_endpoint_compatible::NTuple{2,Int}
    raw_endpoint_incompatible::NTuple{2,Int}
    lower_compatible_weight::Rational{Int}
    upper_compatible_weight::Rational{Int}
    unresolved_weight::Rational{Int}
end

function classify_row(evidence::RowEvidence)
    (evidence.identity_ok && evidence.coordinates_ok && evidence.input_domain_ok) || return :U
    if evidence.special_non_superradiant && evidence.map_intact && evidence.grid_domain &&
       evidence.y > 1 && evidence.expected_beyond_grid_nan
        return :C
    end
    (evidence.map_intact && evidence.calculation_ok) || return :U
    all(x -> !isnothing(x), evidence.endpoint_compatibility) || return :U
    evidence.saturation_strip && return :B
    evidence.endpoint_compatibility[1] != evidence.endpoint_compatibility[2] && return :B
    return evidence.endpoint_compatibility[1] ? :C : :X
end

"""Tally original rows once each, including explicit duplicate multiplicity."""
function tally_rows(evidence_rows::AbstractVector{<:RowEvidence};
                    multiplicities::AbstractVector{<:Integer}=ones(Int, length(evidence_rows)))
    length(multiplicities) == length(evidence_rows) ||
        throw(DimensionMismatch("one multiplicity is required per original row"))
    counts = Dict(:C => 0, :X => 0, :B => 0, :U => 0)
    endpoint_c = [0, 0]
    endpoint_x = [0, 0]
    for (evidence, multiplicity) in zip(evidence_rows, multiplicities)
        multiplicity > 0 || throw(ArgumentError("row multiplicity must be positive"))
        category = classify_row(evidence)
        counts[category] += Int(multiplicity)
        for endpoint in 1:2
            decision = evidence.endpoint_compatibility[endpoint]
            isnothing(decision) && continue
            if decision
                endpoint_c[endpoint] += Int(multiplicity)
            else
                endpoint_x[endpoint] += Int(multiplicity)
            end
        end
    end
    total = sum(values(counts))
    total > 0 || throw(ArgumentError("cannot tally an empty population"))
    lower = counts[:C] // total
    upper = (counts[:C] + counts[:B] + counts[:U]) // total
    unresolved = counts[:U] // total
    named = (C=counts[:C], X=counts[:X], B=counts[:B], U=counts[:U])
    return Tally(named, total, Tuple(endpoint_c), Tuple(endpoint_x),
                 lower, upper, unresolved)
end
