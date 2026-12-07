struct KernelFailure <: Exception
    category::Symbol
    operation::Symbol
    detail::String
end

Base.showerror(io::IO, err::KernelFailure) =
    print(io, err.category, " during ", err.operation, ": ", err.detail)

struct KernelInput
    mass_msun::BigRational
    alpha::BigRational
    spin::BigRational
    function KernelInput(mass_msun::Rational, alpha::Rational, spin::Rational)
        mass = BigRational(BigInt(numerator(mass_msun)), BigInt(denominator(mass_msun)))
        a = BigRational(BigInt(numerator(alpha)), BigInt(denominator(alpha)))
        s = BigRational(BigInt(numerator(spin)), BigInt(denominator(spin)))
        mass > 0 || throw(ArgumentError("mass must be positive"))
        0 < a < BigInt(1)//BigInt(5) || throw(ArgumentError("alpha must lie in (0, 0.2)"))
        0 <= s < 1 || throw(ArgumentError("spin must lie in [0, 1)"))
        new(mass, a, s)
    end
end

struct KernelJobResult
    status::Symbol
    omega_eV::Any
    omega_r_eV::Any
    w_eV::Any
    diagnostics::NamedTuple
    failure::Union{Nothing,Symbol}
end

struct FractionEvaluation
    q::Any
    f::Any
    tail::Any
    coefficients::Any
end

function _kernel_fail(category::Symbol, operation::Symbol, detail::AbstractString)
    throw(KernelFailure(category, operation, String(detail)))
end

function _require_kernel_finite(value, operation::Symbol, label::AbstractString)
    Nemo.isfinite(value) || _kernel_fail(:NONFINITE, operation, string(label, " is nonfinite"))
    return nothing
end

function _require_kernel_nonzero(value, operation::Symbol, label::AbstractString)
    Nemo.contains_zero(value) &&
        _kernel_fail(:UNDEFINED_DIVISION, operation, string(label, " contains zero"))
    return nothing
end

_recurrence_contains_zero(value::Nemo.AcbFieldElem) = Nemo.contains_zero(value)
_recurrence_contains_zero(value::Nemo.ArbFieldElem) = Nemo.contains_zero(value)
_recurrence_contains_zero(value) = iszero(value)

"""Truncate an exact rational to `bits` significant binary digits toward zero."""
function _truncate_binary_rational(value::Rational, bits::Integer)
    bits > 0 || throw(ArgumentError("rounding precision must be positive"))
    numerator_value = BigInt(numerator(value))
    denominator_value = BigInt(denominator(value))
    iszero(numerator_value) && return BigInt(0)//BigInt(1)
    negative = numerator_value < 0
    magnitude = abs(numerator_value)
    exponent = ndigits(magnitude, base=2) - ndigits(denominator_value, base=2)
    if exponent >= 0
        magnitude < (denominator_value << exponent) && (exponent -= 1)
    else
        (magnitude << (-exponent)) < denominator_value && (exponent -= 1)
    end
    quantum_exponent = exponent - Int(bits) + 1
    if quantum_exponent >= 0
        scaled_numerator = magnitude
        scaled_denominator = denominator_value << quantum_exponent
    else
        scaled_numerator = magnitude << (-quantum_exponent)
        scaled_denominator = denominator_value
    end
    significand = div(scaled_numerator, scaled_denominator)
    negative && (significand = -significand)
    return quantum_exponent >= 0 ?
        (significand << quantum_exponent)//BigInt(1) :
        significand//(BigInt(1) << (-quantum_exponent))
end

function _midpoint_rational(value::Nemo.ArbFieldElem)
    try
        return _arb_midpoint_rational(value)
    catch err
        err isa Step3Error || rethrow()
        _kernel_fail(:ROUNDING_FAILURE, :midpoint,
                     string("cannot extract exact Arb midpoint: ", err.category))
    end
end

"""Round an owned Arb temporary in place to its midpoint, toward zero."""
function _point_round_owned!(value::Nemo.ArbFieldElem)
    Nemo.isfinite(value) ||
        _kernel_fail(:ROUNDING_FAILURE, :midpoint,
                     "cannot extract exact Arb midpoint: NONFINITE_SERIALIZATION")
    bits = Nemo.precision(parent(value))
    GC.@preserve value begin
        @ccall Nemo.libflint.arf_set_round(
            Nemo._mid_ptr(value)::Ptr{Nemo.arf_struct},
            Nemo._mid_ptr(value)::Ptr{Nemo.arf_struct}, bits::Int,
            Nemo.ARB_RND_DOWN::Cint)::Nothing
        @ccall Nemo.libflint.mag_zero(
            Nemo._rad_ptr(value)::Ptr{Nemo.mag_struct})::Nothing
    end
    return value
end

"""Round both components of an owned Acb temporary in place."""
function _point_round_owned!(value::Nemo.AcbFieldElem)
    Nemo.isfinite(real(value)) ||
        _kernel_fail(:ROUNDING_FAILURE, :midpoint,
                     "cannot extract exact Arb midpoint: NONFINITE_SERIALIZATION")
    Nemo.isfinite(imag(value)) ||
        _kernel_fail(:ROUNDING_FAILURE, :midpoint,
                     "cannot extract exact Arb midpoint: NONFINITE_SERIALIZATION")
    bits = Nemo.precision(parent(value))
    GC.@preserve value begin
        for component in (Nemo._real_ptr(value), Nemo._imag_ptr(value))
            @ccall Nemo.libflint.arf_set_round(
                Nemo._mid_ptr(component)::Ptr{Nemo.arf_struct},
                Nemo._mid_ptr(component)::Ptr{Nemo.arf_struct}, bits::Int,
                Nemo.ARB_RND_DOWN::Cint)::Nothing
            @ccall Nemo.libflint.mag_zero(
                Nemo._rad_ptr(component)::Ptr{Nemo.mag_struct})::Nothing
        end
    end
    return value
end

_point_round_owned!(value) = value

function _point_round(value::Nemo.ArbFieldElem)
    return _point_round_owned!(parent(value)(value))
end

function _point_round(value::Nemo.AcbFieldElem)
    return _point_round_owned!(parent(value)(value))
end

_point_round(value) = value

const KERNEL_ROUNDING_CONTRACT =
    "Arb ball arithmetic; midpoint after each operation; ARB_RND=ARF_RND_DOWN"
const KERNEL_OPERATION_ORDER =
    "cyax252-kernel-arithmetic-v2; coefficient sums left-to-right; integer powers are single Arb operations"

_kadd(left, right) = _point_round_owned!(left + right)
_ksub(left, right) = _point_round_owned!(left - right)
_kmul(left, right) = _point_round_owned!(left * right)
_kdiv(left, right) = _point_round_owned!(left / right)
_kpow(value, exponent) = _point_round_owned!(value^exponent)
_ksqrt(function_, value) = _point_round(function_(value))
function _klog(function_, value, operation::Symbol=:log_branch)
    observed = function_(value)
    Nemo.isfinite(observed) ||
        _kernel_fail(:NONFINITE, operation,
                     "logarithm callback returned a nonfinite value")
    return _point_round(observed)
end
_kabs(value) = _point_round_owned!(abs(value))
_katan(value) = _point_round_owned!(atan(value))

function _kernel_runtime_identity()
    identity = try
        WP.runtime_identity()
    catch err
        if err isa WP.Step2aError
            _kernel_fail(:RUNTIME_IDENTITY_MISMATCH, :runtime_guard,
                         string(err.category, ": ", err.message))
        end
        rethrow()
    end
    return (julia_version=identity["julia_version"],
            provider_version=identity["provider_version"],
            provider_tree_sha1=identity["provider_tree_sha1"],
            flint_jll_version=identity["flint_jll_version"],
            flint_jll_tree_sha1=identity["flint_jll_tree_sha1"],
            flint_library_sha256=identity["flint_library_sha256"])
end

function _kernel_arb(field::Nemo.ArbField, value::Rational)
    bits = Nemo.precision(field)
    rational = BigRational(BigInt(numerator(value)), BigInt(denominator(value)))
    return field(Nemo.QQ(_truncate_binary_rational(rational, bits)))
end

function _kernel_arb(field::Nemo.ArbField, value::Integer)
    return _kernel_arb(field, BigInt(value)//BigInt(1))
end

function _kernel_arb(field::Nemo.ArbField, value::Nemo.ArbFieldElem)
    return _point_round_owned!(field(value))
end

function _continued_fraction_coefficients(alpha, spin, rg, omega;
                                          sqrt_fn=sqrt)
    C = parent(omega)
    R = parent(real(omega))
    U = _point_round_owned!(C(alpha))
    Omega = _kmul(rg, omega)
    q0_squared = _ksub(_kpow(U, 2), _kpow(Omega, 2))
    q0 = _ksqrt(sqrt_fn, q0_squared)
    _require_kernel_finite(q0, :coefficient_domain, "q0")
    Nemo.is_positive(real(q0)) ||
        _kernel_fail(:DOMAIN_REJECTED, :coefficient_domain,
                     "principal q0 must have certified positive real part")
    q = _point_round_owned!(-q0)
    _require_kernel_nonzero(q, :coefficient_domain, "q")

    a = _point_round_owned!(_kernel_arb(R, spin))
    b_squared = _ksub(R(1), _kpow(a, 2))
    Nemo.is_positive(b_squared) ||
        _kernel_fail(:DOMAIN_REJECTED, :coefficient_domain,
                     "1-a^2 must be certified positive")
    b = _ksqrt(sqrt_fn, C(b_squared))
    _require_kernel_finite(b, :coefficient_domain, "b")
    Nemo.is_positive(real(b)) ||
        _kernel_fail(:DOMAIN_REJECTED, :coefficient_domain,
                     "principal b must have positive real part")

    s = _kmul(_kpow(a, 2), _ksub(_kpow(Omega, 2), _kpow(U, 2)))
    _require_kernel_finite(s, :coefficient_domain, "s")
    Nemo.is_nonnegative(_ksub(R(9), _kabs(s))) ||
        _kernel_fail(:DOMAIN_REJECTED, :coefficient_domain, "|s| exceeds the retained screen")
    # Dolan et al., Eq. 46 gives the small-s series used by the reference
    # implementation; these coefficients are transcribed from its
    # `reference.py`. The independent perturbed-coefficient check is recorded
    # separately in the preregistration verification, not in this formula.
    lambda = _ksub(_ksub(C(2), _kdiv(s, 5)), _kdiv(_kmul(4, _kpow(s, 2)), 875))
    X = _kdiv(_ksub(Omega, _kdiv(a, 2)), b)
    imaginary = C(R(0), R(1))
    Y = _kmul(_kmul(2, imaginary), _kadd(Omega, X))
    Z = _ksub(Omega, _kmul(imaginary, q))
    V = _kdiv(_kpow(Z, 2), q)

    c0 = _ksub(1, Y)
    _require_kernel_nonzero(c0, :coefficient_domain, "c0")
    c1 = _kadd(-4, _kmul(2, Y))
    c1 = _kadd(c1, _kmul(_kmul(4, _kadd(b, 1)), q))
    c1 = _ksub(c1, _kdiv(_kmul(2, _kadd(_kpow(q, 2), _kpow(Omega, 2))), q))
    c2 = _ksub(_ksub(3, Y),
               _kdiv(_kmul(2, _ksub(_kpow(q, 2), _kpow(Omega, 2))), q))
    c3 = _kmul(_kmul(_kmul(2, imaginary), Z), V)
    c3 = _kadd(c3, _kmul(_kpow(a, 2), _kpow(q, 2)))
    c3 = _kadd(c3, _kmul(_kmul(_kmul(2, imaginary), a), q))
    c3_inner = _ksub(_kadd(_kmul(_kmul(2, imaginary), X),
                            _kmul(_kmul(2, b), q)), 1)
    c3 = _kadd(c3, _kmul(_kadd(V, 1), c3_inner))
    c3 = _ksub(c3, lambda)
    c4 = _kadd(_kpow(V, 2),
               _kmul(_kmul(_kmul(2, imaginary), V), _ksub(Omega, X)))
    for (name, value) in (("c0", c0), ("c1", c1), ("c2", c2),
                          ("c3", c3), ("c4", c4), ("Omega", Omega))
        _require_kernel_finite(value, :coefficient_domain, name)
    end
    b0 = _kdiv(c3, c0)
    _require_kernel_finite(b0, :coefficient_domain, "b0")
    A = n -> _kadd(_kadd(_kpow(n, 2), _kmul(_kadd(c0, 1), n)), c0)
    B = n -> _kadd(_kadd(_kmul(-2, _kpow(n, 2)),
                         _kmul(_kadd(c1, 2), n)), c3)
    Cn = n -> _kadd(_kadd(_kpow(n, 2), _kmul(_ksub(c2, 3), n)), c4)
    return (A=A, B=B, C=Cn, b0=b0, q=q, b=b, U=U, Omega=Omega,
            c0=c0, c1=c1, c2=c2, c3=c3, c4=c4, lambda=lambda)
end

function _tail_term(alpha, spin, rg, omega, depth::Integer, coeffs)
    depth > 0 || throw(ArgumentError("continued-fraction depth must be positive"))
    C = parent(omega)
    R = parent(real(omega))
    a = _kernel_arb(R, spin)
    U = coeffs.U
    Omega = coeffs.Omega
    q = coeffs.q
    b = coeffs.b
    term_one = _kdiv(_kmul(_kmul(4, b), q), _ksqrt(sqrt, R(depth)))
    numerator = _ksub(_kmul(_kmul(2, _kadd(b, 1)), _kpow(Omega, 2)),
                      _kmul(_kadd(_kmul(2, b), 1), _kpow(U, 2)))
    term_two_inner = _kadd(_kdiv(R(3), 4), _kdiv(numerator, q))
    term_two = _kdiv(term_two_inner, depth)
    tail = _kadd(_kadd(-1, term_one), term_two)
    _require_kernel_finite(tail, :tail, "T_N")
    return tail
end

"""Backward recurrence for exact algebra tests and the production kernel."""
function _backward_fraction(A::Function, B::Function, C::Function, tail,
                            depth::Integer, b0, round_coefficient::F) where {F}
    depth > 0 || throw(ArgumentError("continued-fraction depth must be positive"))
    f = tail
    for n in depth:-1:1
        an = round_coefficient(A(n))
        bn = round_coefficient(B(n))
        cn = round_coefficient(C(n))
        denominator = _ksub(bn, _kmul(an, f))
        _recurrence_contains_zero(denominator) &&
            _kernel_fail(:UNDEFINED_DIVISION, :backward_fraction,
                         "backward denominator is zero or uncertain")
        f = _kdiv(cn, denominator)
    end
    _recurrence_contains_zero(f) &&
        _kernel_fail(:UNDEFINED_DIVISION, :backward_fraction,
                     "final backward fraction is zero or uncertain")
    return _kdiv(b0, f)
end

function backward_fraction(A::Function, B::Function, C::Function, tail,
                           depth::Integer; b0)
    return _backward_fraction(A, B, C, tail, depth, b0, _point_round)
end

"""Independent forward matrix recurrence for exact algebra tests and QA."""
function forward_fraction(A::Function, B::Function, C::Function, tail,
                          depth::Integer; b0)
    depth > 0 || throw(ArgumentError("continued-fraction depth must be positive"))
    one_value = one(tail)
    zero_value = zero(tail)
    p11, p12, p21, p22 = one_value, zero_value, zero_value, one_value
    for n in 1:depth
        an, bn, cn = A(n), B(n), C(n)
        n11 = _point_round_owned!(-_kmul(p12, an))
        n12 = _kadd(_kmul(p11, cn), _kmul(p12, bn))
        n21 = _point_round_owned!(-_kmul(p22, an))
        n22 = _kadd(_kmul(p21, cn), _kmul(p22, bn))
        scale = max(_kabs(n11), _kabs(n12), _kabs(n21), _kabs(n22))
        (isfinite(scale) && scale > 0) ||
            _kernel_fail(:UNDEFINED_DIVISION, :forward_fraction,
                         "forward matrix scale is zero or nonfinite")
        p11, p12, p21, p22 = _kdiv(n11, scale), _kdiv(n12, scale),
                               _kdiv(n21, scale), _kdiv(n22, scale)
    end
    denominator = _kadd(_kmul(p11, tail), p12)
    _recurrence_contains_zero(denominator) &&
        _kernel_fail(:UNDEFINED_DIVISION, :forward_fraction,
                     "forward denominator is zero or uncertain")
    numerator = _kmul(b0, _kadd(_kmul(p21, tail), p22))
    return _kdiv(numerator, denominator)
end

function evaluate_fraction(alpha, spin, rg, omega, depth::Integer;
                           sqrt_fn=sqrt, log_fn=log)
    coeffs = _continued_fraction_coefficients(alpha, spin, rg, omega; sqrt_fn)
    tail = _tail_term(alpha, spin, rg, omega, depth, coeffs)
    q = _point_round_owned!(_backward_fraction(
        coeffs.A, coeffs.B, coeffs.C, tail, depth, coeffs.b0,
        _point_round_owned!))
    _require_kernel_finite(q, :backward_fraction, "Q")
    Nemo.is_positive(real(q)) ||
        _kernel_fail(:DOMAIN_REJECTED, :log_branch,
                     "Q must have a certified positive real part for the principal log")
    f = _klog(log_fn, q)
    _require_kernel_finite(f, :log_branch, "F")
    pi_half = _kmul(2, _katan(parent(real(q))(1)))
    Nemo.is_positive(_ksub(pi_half, _kabs(imag(f)))) ||
        _kernel_fail(:DOMAIN_REJECTED, :log_branch,
                     "F does not use the principal logarithm branch")
    return FractionEvaluation(q, f, tail, coeffs)
end

function _evaluate_forward(evaluation::FractionEvaluation, depth::Integer;
                           log_fn=log)
    coeffs = evaluation.coefficients
    qf = forward_fraction(coeffs.A, coeffs.B, coeffs.C, evaluation.tail,
                          depth; b0=coeffs.b0)
    _require_kernel_finite(qf, :forward_fraction, "Q_f")
    Nemo.is_positive(real(qf)) ||
        _kernel_fail(:DOMAIN_REJECTED, :forward_log_branch,
                     "Q_f must have a certified positive real part")
    ff = _klog(log_fn, qf, :forward_log_branch)
    _require_kernel_finite(ff, :forward_log_branch, "F_f")
    pi_half = _kmul(2, _katan(parent(real(qf))(1)))
    Nemo.is_positive(_ksub(pi_half, _kabs(imag(ff)))) ||
        _kernel_fail(:DOMAIN_REJECTED, :forward_log_branch,
                     "F_f does not use the principal logarithm branch")
    return qf, ff
end

function _frequency_in_bounds(omega, mu, alpha, seed_u, seed_v)
    R = parent(real(omega))
    a = _kernel_arb(R, alpha)
    lower_factor = _ksub(1, _kdiv(_kmul(5, _kpow(a, 2)), 16))
    upper_factor = _ksub(1, _kdiv(_kpow(a, 2), 8))
    lower = _kmul(mu, lower_factor)
    upper = _kmul(mu, upper_factor)
    re = real(omega)
    imw = imag(omega)
    Nemo.is_positive(_ksub(re, lower)) && Nemo.is_positive(_ksub(upper, re)) &&
        Nemo.is_positive(imw) && Nemo.is_positive(_ksub(_kmul(10, seed_v), imw)) &&
        Nemo.is_positive(_ksub(_kdiv(seed_u, 10), imw))
end

function _residual_at(alpha, spin, rg, mu, seed_u, seed_v, omega, depth;
                      sqrt_fn=sqrt, log_fn=log)
    _frequency_in_bounds(omega, mu, alpha, seed_u, seed_v) ||
        _kernel_fail(:DOMAIN_REJECTED, :frequency_bounds,
                     "frequency or stencil is outside the strict search bounds")
    return evaluate_fraction(alpha, spin, rg, omega, depth; sqrt_fn, log_fn)
end

function _finite_difference(alpha, spin, rg, mu, seed_u, seed_v, omega, depth, d;
                            sqrt_fn=sqrt, log_fn=log)
    plus = _residual_at(alpha, spin, rg, mu, seed_u, seed_v, _kadd(omega, d), depth;
                        sqrt_fn, log_fn)
    minus = _residual_at(alpha, spin, rg, mu, seed_u, seed_v, _ksub(omega, d), depth;
                         sqrt_fn, log_fn)
    derivative = _kdiv(_ksub(plus.f, minus.f), _kmul(2, d))
    _require_kernel_finite(derivative, :finite_difference, "g_d")
    _require_kernel_nonzero(derivative, :finite_difference, "g_d")
    return derivative
end

function _correction(F, derivative)
    delta = _point_round_owned!(-_kdiv(F, derivative))
    _require_kernel_finite(delta, :newton_correction, "delta")
    return delta
end

function _component_screens(delta, omega, mu)
    R = parent(real(omega))
    relative_real = _kdiv(_kabs(real(delta)), mu)
    relative_imag = _kdiv(_kabs(imag(delta)), imag(omega))
    real_limit = _kdiv(R(1), R(BigInt(10)^8))
    imag_limit = _kdiv(R(1), R(BigInt(10)^6))
    return (passed=Nemo.is_nonnegative(_ksub(real_limit, relative_real)) &&
                    Nemo.is_nonnegative(_ksub(imag_limit, relative_imag)),
            relative_real=relative_real, relative_imag=relative_imag)
end

function _residual_passes(F, precision::Integer)
    R = parent(real(F))
    limit = _kernel_arb(R, BigInt(1)//BigInt(10)^(precision - 20))
    return Nemo.is_nonnegative(_ksub(limit, _kabs(real(F)))) &&
           Nemo.is_nonnegative(_ksub(limit, _kabs(imag(F))))
end

function _residual_norm(F)
    return max(_kabs(real(F)), _kabs(imag(F)))
end

function _fraction_in_field(z::Nemo.AcbFieldElem, value::Rational)
    R = parent(real(z))
    return _point_round_owned!(_kernel_arb(R, value))
end

function _finite_difference_residual(residual_at::Function, omega, d)
    plus = residual_at(_kadd(omega, d))
    minus = residual_at(_ksub(omega, d))
    derivative = _kdiv(_ksub(plus.f, minus.f), _kmul(2, d))
    _require_kernel_finite(derivative, :finite_difference, "g_d")
    _require_kernel_nonzero(derivative, :finite_difference, "g_d")
    return derivative
end

const _KERNEL_TRIAL_DOMAIN_FAILURES =
    (:DOMAIN_REJECTED, :UNDEFINED_DIVISION, :NONFINITE)

function _local_limited(err, operation::Symbol)
    if err isa KernelFailure && err.category in _KERNEL_TRIAL_DOMAIN_FAILURES
        _kernel_fail(:LOCAL_REFERENCE_LIMITED, operation,
                     string(err.category, ": ", err.detail))
    end
    rethrow(err)
end

"""Safeguarded Newton search shared by the production kernel and synthetic tests."""
function safeguarded_newton(residual_at::Function, omega_start, h, mu, precision::Integer;
                            residual_passes::Function,
                            correction_passes::Function,
                            max_updates::Integer=50,
                            max_trials::Integer=13)
    max_updates >= 0 || throw(ArgumentError("max_updates must be nonnegative"))
    max_trials > 0 || throw(ArgumentError("max_trials must be positive"))
    omega = omega_start
    accepted_lambdas = BigRational[]
    trial_history = Tuple{BigRational,Symbol}[]
    trial_failures = Tuple{BigRational,Symbol}[]
    for j in 0:max_updates
        center = try
            residual_at(omega)
        catch err
            _local_limited(err, :center_residual)
        end
        derivative = try
            _finite_difference_residual(residual_at, omega, parent(omega)(h))
        catch err
            _local_limited(err, :center_stencil)
        end
        delta = _correction(center.f, derivative)
        if residual_passes(center.f) && correction_passes(delta, omega)
            return (omega=omega, center=center, derivative_h=derivative,
                    delta_h=delta, iterations=j,
                    accepted_lambdas=copy(accepted_lambdas),
                    trial_history=copy(trial_history),
                    trial_failures=copy(trial_failures))
        end
        j == max_updates &&
            _kernel_fail(:MAX_UPDATES_NOT_CONVERGED, :newton,
                         "accepted-update limit was reached before the frozen stop")
        current_norm = _residual_norm(center.f)
        accepted = false
        for k in 0:(max_trials - 1)
            lambda = BigInt(1)//BigInt(2)^k
            lambda_value = _fraction_in_field(omega, lambda)
            trial_omega = _kadd(omega, _kmul(delta, lambda_value))
            trial = try
                residual_at(trial_omega)
            catch err
                if err isa KernelFailure &&
                   err.category in _KERNEL_TRIAL_DOMAIN_FAILURES
                    push!(trial_history, (lambda, :domain_rejected))
                    push!(trial_failures, (lambda, err.category))
                    continue
                end
                rethrow()
            end
            allowance = _kmul(_ksub(1, _kdiv(lambda_value, 4)), current_norm)
            if Nemo.is_nonnegative(_ksub(allowance, _residual_norm(trial.f)))
                push!(accepted_lambdas, lambda)
                push!(trial_history, (lambda, :accepted))
                omega = trial_omega
                accepted = true
                break
            else
                push!(trial_history, (lambda, :rejected))
            end
        end
        accepted || _kernel_fail(:STEP_NOT_ACCEPTED, :newton,
                                 string("all ", max_trials,
                                        " ordered line-search trials were rejected"))
    end
    _kernel_fail(:MAX_UPDATES_NOT_CONVERGED, :newton,
                 "accepted-update limit was reached before the frozen stop")
end

function _solve_kernel(input::KernelInput, job::KernelJob;
                       sqrt_fn=sqrt, log_fn=log,
                       seed_function=WP.nlo_imaginary_frequency)
    job in KERNEL_JOBS || throw(ArgumentError("kernel job is outside the frozen four-pair configuration"))
    backend_identity = _kernel_runtime_identity()
    R = Nemo.ArbField(job.bits)
    C = Nemo.AcbField(job.bits)
    (Nemo.precision(R) == job.bits && Nemo.precision(C) == job.bits) ||
        _kernel_fail(:PRECISION_MISMATCH, :runtime_guard, "Arb field precision differs from job identity")

    rg_exact = WP.c13_g_ev_inverse_per_msun() * input.mass_msun
    rg = _point_round_owned!(_kernel_arb(R, rg_exact))
    alpha = _point_round_owned!(_kernel_arb(R, input.alpha))
    spin = _point_round_owned!(_kernel_arb(R, input.spin))
    mu = _kdiv(alpha, rg)
    all(Nemo.isfinite, (rg, alpha, spin, mu)) ||
        _kernel_fail(:NONFINITE, :input_conversion, "physical input conversion is nonfinite")
    all(Nemo.is_positive, (rg, alpha, mu)) ||
        _kernel_fail(:DOMAIN_REJECTED, :input_domain, "r_g, alpha and mu must be positive")
    (Nemo.is_nonnegative(spin) && Nemo.is_positive(R(1) - spin)) ||
        _kernel_fail(:DOMAIN_REJECTED, :input_domain, "spin must lie in [0,1)")
    Nemo.is_positive(R(BigInt(1)//BigInt(5) - alpha)) ||
        _kernel_fail(:DOMAIN_REJECTED, :input_domain, "alpha must lie below 0.2")

    x = _kdiv(alpha, 2)
    x2 = _kpow(x, 2)
    x4 = _kpow(x, 4)
    x5 = _kpow(x, 5)
    seed_factor = _ksub(1, _kdiv(x2, 2))
    seed_factor = _ksub(seed_factor, _kdiv(_kmul(17, x4), 8))
    seed_factor = _kadd(seed_factor, _kdiv(_kmul(_kmul(8, spin), x5), 3))
    u = _kmul(mu, seed_factor)
    runtime = WP.Runtime(R, C, Dict{String,Any}())
    seed_v, alpha_check, omega0 = seed_function(
        runtime; mu, mass_msun=input.mass_msun, spin=input.spin,
        argument="synthetic-kernel-input", alpha_override=input.alpha)
    seed_v = _point_round(seed_v)
    all(Nemo.isfinite, (u, seed_v, alpha_check, omega0)) ||
        _kernel_fail(:NONFINITE, :seed, "analytic seed contains a nonfinite component")
    (Nemo.is_positive(u) && Nemo.is_positive(seed_v)) ||
        _kernel_fail(:DOMAIN_REJECTED, :seed, "analytic seed components must be positive")
    omega = C(u, seed_v)
    _frequency_in_bounds(omega, mu, input.alpha, u, seed_v) ||
        _kernel_fail(:DOMAIN_REJECTED, :seed, "analytic seed lies outside strict frequency bounds")
    exponent = fld(job.precision, 3)
    h = _kmul(mu, _kernel_arb(R, BigInt(1)//BigInt(10)^exponent))
    Nemo.is_positive(h) || _kernel_fail(:NONFINITE, :step_size, "finite-difference step is not positive")

    residual_at = point -> _residual_at(alpha, input.spin, rg, mu, u, seed_v,
                                        point, job.depth; sqrt_fn, log_fn)
    search = safeguarded_newton(
        residual_at, omega, C(h), mu, job.precision;
        residual_passes=F -> _residual_passes(F, job.precision),
        correction_passes=(delta, point) -> _component_screens(delta, point, mu).passed,
        max_updates=50, max_trials=13)
    omega = search.omega
    center = search.center
    gh = search.derivative_h
    h2 = _kdiv(h, 2)
    ih = C(R(0), h)
    gh2 = _finite_difference(alpha, input.spin, rg, mu, u, seed_v, omega,
                             job.depth, C(h2); sqrt_fn, log_fn)
    ghi = _finite_difference(alpha, input.spin, rg, mu, u, seed_v, omega,
                             job.depth, ih; sqrt_fn, log_fn)
    delta_h = _correction(center.f, gh)
    delta_h2 = _correction(center.f, gh2)
    delta_ih = _correction(center.f, ghi)
    delta_diff = _ksub(delta_h, delta_h2)
    screens = (_component_screens(delta_h, omega, mu),
               _component_screens(delta_h2, omega, mu),
               _component_screens(delta_ih, omega, mu),
               _component_screens(delta_diff, omega, mu))
    all(x -> x.passed, screens) ||
        _kernel_fail(:LOCAL_REFERENCE_LIMITED, :local_diagnostic,
                     "one or more component correction screens failed")
    _residual_passes(center.f, job.precision) ||
        _kernel_fail(:LOCAL_REFERENCE_LIMITED, :local_diagnostic,
                     "center residual is outside the frozen screen")
    denominator = max(abs(gh), abs(gh2), abs(ghi))
    _finite_positive(denominator) ||
        _kernel_fail(:LOCAL_REFERENCE_LIMITED, :local_diagnostic,
                     "derivative scale is zero or uncertain")
    derivative_spread = _kdiv(max(_kabs(_ksub(gh, gh2)),
                                  _kabs(_ksub(gh2, ghi))),
                              denominator)
    local_limit = _kernel_arb(R, BigInt(1)//BigInt(10)^20)
    Nemo.is_nonnegative(_ksub(local_limit, derivative_spread)) ||
        _kernel_fail(:LOCAL_REFERENCE_LIMITED, :local_diagnostic,
                     "finite-difference derivative spread exceeds 1e-20")

    qf, ff = try
        _evaluate_forward(center, job.depth; log_fn)
    catch err
        err isa KernelFailure || rethrow()
        _kernel_fail(:FORWARD_REFERENCE_UNAVAILABLE, :forward_diagnostic,
                     string(err.category, ": ", err.detail))
    end
    q_scale = max(R(1), _kabs(qf), _kabs(center.q))
    q_agreement = _kdiv(_kabs(_ksub(qf, center.q)), q_scale)
    forward_limit = _kernel_arb(R, BigInt(1)//BigInt(10)^(job.precision - 30))
    forward_delta = -_kdiv(_ksub(ff, center.f), gh2)
    forward_screens = _component_screens(forward_delta, omega, mu)
    forward_ok = Nemo.is_nonnegative(_ksub(forward_limit, q_agreement)) &&
                 forward_screens.passed
    forward_ok ||
        _kernel_fail(:FORMULATION_NOT_MET, :forward_diagnostic,
                     "forward fraction agreement or correction screens failed")

    omega_dimless = _kmul(rg, omega)
    diagnostics = (precision=job.precision, bits=job.bits, depth=job.depth,
                   rounding_contract=KERNEL_ROUNDING_CONTRACT,
                   operation_order=KERNEL_OPERATION_ORDER,
                   backend_identity,
                   iterations=search.iterations,
                   accepted_lambdas=Tuple(search.accepted_lambdas),
                   trial_history=Tuple(search.trial_history),
                   trial_failures=Tuple(search.trial_failures),
                   tail_inputs=(depth=job.depth,
                                b=center.coefficients.b,
                                q=center.coefficients.q,
                                U=center.coefficients.U,
                                Omega=center.coefficients.Omega),
                   seed_u=u, seed_v=seed_v, omega=omega,
                   q=center.q, residual=center.f, tail=center.tail,
                   derivative_h=gh, derivative_h2=gh2, derivative_ih=ghi,
                   delta_h=delta_h, delta_h2=delta_h2, delta_ih=delta_ih,
                   delta_h_minus_h2=delta_diff,
                   derivative_spread=derivative_spread,
                   forward_q=qf, forward_residual=ff,
                   forward_q_relative_difference=q_agreement,
                   forward_delta=forward_delta, omega_dimensionless=omega_dimless,
                   w_over_mu=_kdiv(imag(omega_dimless), alpha),
                   gamma_eV=_kmul(2, imag(omega)),
                   real_asymptotic=_kdiv(_ksub(1, _kdiv(real(omega), mu)),
                                         _kpow(alpha, 2)),
                   growth_carrier_ratio=_kdiv(imag(omega),
                       _kdiv(_kmul(_kmul(spin, mu), _kpow(alpha, 8)), 48)))
    return KernelJobResult(:ROOT_QUALIFIED, omega, real(omega), imag(omega),
                           diagnostics, nothing)
end

"""Run one frozen precision/depth job. Only synthetic calls are authorized here."""
function solve_kernel_job(input::KernelInput, job::KernelJob;
                          sqrt_fn=sqrt, log_fn=log,
                          seed_function=WP.nlo_imaginary_frequency)
    try
        result = _solve_kernel(input, job; sqrt_fn, log_fn, seed_function)
        _verify_kernel_boundary(result, job)
        return result
    catch err
        if err isa WP.Step2aError
            return KernelJobResult(:SEED_UNAVAILABLE, nothing, nothing, nothing,
                (precision=job.precision, bits=job.bits, depth=job.depth,
                 operation=:nlo_seed, source_failure=err.category,
                 detail=err.message), :SEED_UNAVAILABLE)
        end
        err isa KernelFailure || rethrow()
        return KernelJobResult(err.category, nothing, nothing, nothing,
                               (precision=job.precision, bits=job.bits,
                                depth=job.depth, operation=err.operation,
                                rounding_contract=KERNEL_ROUNDING_CONTRACT,
                                operation_order=KERNEL_OPERATION_ORDER,
                                failure_category=err.category,
                                detail=err.detail), err.category)
    end
end

function kernel_observation(result::KernelJobResult)
    if result.status === :ROOT_QUALIFIED
        return KernelObservation(:ROOT_QUALIFIED, result.omega_r_eV, result.w_eV;
                                 diagnostics=result.diagnostics)
    end
    return KernelObservation(:REFERENCE_LIMITED, nothing, nothing;
        diagnostics=merge(result.diagnostics,
                          (kernel_status=result.status,
                           kernel_failure=result.failure)))
end

"""Production adapter from one frozen node/job to the R-table observation seam."""
function production_kernel_job(node::TensorNode, job::KernelJob, context;
                               sqrt_fn=sqrt, log_fn=log,
                               seed_function=WP.nlo_imaginary_frequency)
    input = KernelInput(context.mass_msun, node.alpha, node.spin)
    result = solve_kernel_job(input, job; sqrt_fn, log_fn, seed_function)
    return kernel_observation(result)
end

function build_production_r_table(node_list::FrozenNodeList, grid::GridSpec;
                                  builder_identity::AbstractString,
                                  kernel_config_identity::AbstractString,
                                  mass_for_node::Function=node -> PREREGISTERED_NODE_MASS_MSUN,
                                  mu_for_node::Union{Nothing,Function}=nothing,
                                  threshold_for_node::Union{Nothing,Function}=nothing,
                                  comparison_bits::Integer=402,
                                  kernel_options::NamedTuple=NamedTuple())
    job = (node, frozen_job, context) ->
        production_kernel_job(node, frozen_job, context; kernel_options...)
    return build_r_table(node_list, grid;
        mass_for_node, mu_for_node, threshold_for_node, kernel_job=job,
        builder_identity, kernel_config_identity, comparison_bits)
end

function _verify_kernel_precision(value, bits::Int, label::AbstractString)
    if value isa Nemo.ArbFieldElem || value isa Nemo.AcbFieldElem
        Nemo.precision(parent(value)) == bits ||
            _kernel_fail(:PRECISION_MISMATCH, :boundary_guard,
                         string(label, " precision differs from its job identity"))
        Nemo.isfinite(value) ||
            _kernel_fail(:NONFINITE, :boundary_guard,
                         string(label, " is nonfinite at the job boundary"))
    elseif value isa NamedTuple
        for name in keys(value)
            _verify_kernel_precision(getproperty(value, name), bits,
                                     string(label, ".", name))
        end
    elseif value isa Tuple || value isa AbstractArray
        for (index, item) in enumerate(value)
            _verify_kernel_precision(item, bits, string(label, "[", index, "]"))
        end
    end
    return nothing
end

function _verify_kernel_boundary(result::KernelJobResult, job::KernelJob)
    result.status == :ROOT_QUALIFIED || return result
    all(value -> !isnothing(value),
        (result.omega_eV, result.omega_r_eV, result.w_eV)) ||
        _kernel_fail(:INVALID_KERNEL_RESULT, :boundary_guard,
                     "qualified kernel result is missing a frequency component")
    _verify_kernel_precision(result.omega_eV, job.bits, "omega")
    _verify_kernel_precision(result.omega_r_eV, job.bits, "omega_r")
    _verify_kernel_precision(result.w_eV, job.bits, "w")
    _verify_kernel_precision(result.diagnostics, job.bits, "diagnostics")
    return result
end

function KernelObservation(result::KernelJobResult)
    return KernelObservation(result.status, result.omega_r_eV, result.w_eV;
                            diagnostics=result.diagnostics)
end
