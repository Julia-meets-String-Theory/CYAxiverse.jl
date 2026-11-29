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

"""Round an Arb/Acb result to the exact midpoint at its bound precision."""
function _point_round(value::Nemo.ArbFieldElem)
    midpoint = Nemo.midpoint(value)
    Nemo.is_exact(midpoint) ||
        _kernel_fail(:ROUNDING_FAILURE, :round_nearest, "Arb midpoint is not exact")
    return parent(value)(midpoint)
end

function _point_round(value::Nemo.AcbFieldElem)
    field = parent(value)
    real_part = _point_round(real(value))
    imag_part = _point_round(imag(value))
    return field(real_part, imag_part)
end

_point_round(value) = value

function _kernel_arb(field::Nemo.ArbField, value::Rational)
    return field(Nemo.QQ(value))
end

function _kernel_arb(field::Nemo.ArbField, value::Integer)
    return field(value)
end

function _kernel_arb(field::Nemo.ArbField, value::Nemo.ArbFieldElem)
    return field(value)
end

function _continued_fraction_coefficients(alpha, spin, rg, omega;
                                          sqrt_fn=sqrt)
    C = parent(omega)
    R = parent(real(omega))
    U = _point_round(C(alpha))
    Omega = _point_round(rg * omega)
    q0_squared = _point_round(U^2 - Omega^2)
    q0 = _point_round(sqrt_fn(q0_squared))
    _require_kernel_finite(q0, :coefficient_domain, "q0")
    Nemo.is_positive(real(q0)) ||
        _kernel_fail(:DOMAIN_REJECTED, :coefficient_domain,
                     "principal q0 must have certified positive real part")
    q = -q0
    _require_kernel_nonzero(q, :coefficient_domain, "q")

    a = _point_round(_kernel_arb(R, spin))
    b_squared = _point_round(R(1) - a^2)
    Nemo.is_positive(b_squared) ||
        _kernel_fail(:DOMAIN_REJECTED, :coefficient_domain,
                     "1-a^2 must be certified positive")
    b = _point_round(sqrt_fn(C(b_squared)))
    _require_kernel_finite(b, :coefficient_domain, "b")
    Nemo.is_positive(real(b)) ||
        _kernel_fail(:DOMAIN_REJECTED, :coefficient_domain,
                     "principal b must have positive real part")

    s = _point_round(a^2 * _point_round(Omega^2 - U^2))
    _require_kernel_finite(s, :coefficient_domain, "s")
    Nemo.is_nonnegative(R(9) - abs(s)) ||
        _kernel_fail(:DOMAIN_REJECTED, :coefficient_domain, "|s| exceeds the retained screen")
    lambda = _point_round(C(2) - s / 5 - 4 * s^2 / 875)
    X = _point_round((Omega - a / 2) / b)
    imaginary = C(R(0), R(1))
    Y = _point_round(2 * imaginary * _point_round(Omega + X))
    Z = _point_round(Omega - imaginary * q)
    V = _point_round(Z^2 / q)

    c0 = _point_round(1 - Y)
    _require_kernel_nonzero(c0, :coefficient_domain, "c0")
    c1 = _point_round(-4 + 2Y + 4 * (b + 1) * q - 2 * (q^2 + Omega^2) / q)
    c2 = _point_round(3 - Y - 2 * (q^2 - Omega^2) / q)
    c3 = _point_round(2 * imaginary * Z * V + a^2 * q^2 + 2 * imaginary * a * q +
                       (V + 1) * (2 * imaginary * X + 2b * q - 1) - lambda)
    c4 = _point_round(V^2 + 2 * imaginary * V * (Omega - X))
    for (name, value) in (("c0", c0), ("c1", c1), ("c2", c2),
                          ("c3", c3), ("c4", c4), ("Omega", Omega))
        _require_kernel_finite(value, :coefficient_domain, name)
    end
    b0 = _point_round(c3 / c0)
    _require_kernel_finite(b0, :coefficient_domain, "b0")
    A = n -> _point_round(n^2 + (c0 + 1) * n + c0)
    B = n -> _point_round(-2 * n^2 + (c1 + 2) * n + c3)
    Cn = n -> _point_round(n^2 + (c2 - 3) * n + c4)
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
    tail = _point_round(-1 + (4 * b * q) / sqrt(R(depth)) +
        (R(3) / 4 + (2 * (b + 1) * Omega^2 - (2b + 1) * U^2) / q) / depth)
    _require_kernel_finite(tail, :tail, "T_N")
    return tail
end

"""Backward recurrence for exact algebra tests and the production kernel."""
function backward_fraction(A::Function, B::Function, C::Function, tail,
                           depth::Integer; b0)
    depth > 0 || throw(ArgumentError("continued-fraction depth must be positive"))
    f = tail
    for n in depth:-1:1
        an, bn, cn = _point_round(A(n)), _point_round(B(n)), _point_round(C(n))
        denominator = _point_round(bn - _point_round(an * f))
        _recurrence_contains_zero(denominator) &&
            _kernel_fail(:UNDEFINED_DIVISION, :backward_fraction,
                         "backward denominator is zero or uncertain")
        f = _point_round(cn / denominator)
    end
    _recurrence_contains_zero(f) &&
        _kernel_fail(:UNDEFINED_DIVISION, :backward_fraction,
                     "final backward fraction is zero or uncertain")
    return _point_round(b0 / f)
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
        n11 = _point_round(-_point_round(p12 * an))
        n12 = _point_round(_point_round(p11 * cn) + _point_round(p12 * bn))
        n21 = _point_round(-_point_round(p22 * an))
        n22 = _point_round(_point_round(p21 * cn) + _point_round(p22 * bn))
        scale = max(abs(n11), abs(n12), abs(n21), abs(n22))
        (isfinite(scale) && scale > 0) ||
            _kernel_fail(:UNDEFINED_DIVISION, :forward_fraction,
                         "forward matrix scale is zero or nonfinite")
        p11, p12, p21, p22 = _point_round(n11 / scale), _point_round(n12 / scale),
                               _point_round(n21 / scale), _point_round(n22 / scale)
    end
    denominator = p11 * tail + p12
    _recurrence_contains_zero(denominator) &&
        _kernel_fail(:UNDEFINED_DIVISION, :forward_fraction,
                     "forward denominator is zero or uncertain")
    numerator = _point_round(b0 * _point_round(_point_round(p21 * tail) + p22))
    return _point_round(numerator / denominator)
end

function evaluate_fraction(alpha, spin, rg, omega, depth::Integer;
                           sqrt_fn=sqrt, log_fn=log)
    coeffs = _continued_fraction_coefficients(alpha, spin, rg, omega; sqrt_fn)
    tail = _tail_term(alpha, spin, rg, omega, depth, coeffs)
    q = _point_round(backward_fraction(coeffs.A, coeffs.B, coeffs.C,
                                       tail, depth; b0=coeffs.b0))
    _require_kernel_finite(q, :backward_fraction, "Q")
    Nemo.is_positive(real(q)) ||
        _kernel_fail(:DOMAIN_REJECTED, :log_branch,
                     "Q must have a certified positive real part for the principal log")
    f = _point_round(log_fn(q))
    _require_kernel_finite(f, :log_branch, "F")
    pi_half = 2 * atan(parent(real(q))(1))
    Nemo.is_positive(pi_half - abs(imag(f))) ||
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
    ff = _point_round(log_fn(qf))
    _require_kernel_finite(ff, :forward_log_branch, "F_f")
    pi_half = 2 * atan(parent(real(qf))(1))
    Nemo.is_positive(pi_half - abs(imag(ff))) ||
        _kernel_fail(:DOMAIN_REJECTED, :forward_log_branch,
                     "F_f does not use the principal logarithm branch")
    return qf, ff
end

function _frequency_in_bounds(omega, mu, alpha, seed_u, seed_v)
    R = parent(real(omega))
    a = _kernel_arb(R, alpha)
    lower = mu * (1 - 5 * a^2 / 16)
    upper = mu * (1 - a^2 / 8)
    re = real(omega)
    imw = imag(omega)
    Nemo.is_positive(re - lower) && Nemo.is_positive(upper - re) &&
        Nemo.is_positive(imw) && Nemo.is_positive(10 * seed_v - imw) &&
        Nemo.is_positive(seed_u / 10 - imw)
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
    plus = _residual_at(alpha, spin, rg, mu, seed_u, seed_v, omega + d, depth;
                        sqrt_fn, log_fn)
    minus = _residual_at(alpha, spin, rg, mu, seed_u, seed_v, omega - d, depth;
                         sqrt_fn, log_fn)
    derivative = _point_round((plus.f - minus.f) / (2d))
    _require_kernel_finite(derivative, :finite_difference, "g_d")
    _require_kernel_nonzero(derivative, :finite_difference, "g_d")
    return derivative
end

function _correction(F, derivative)
    delta = _point_round(-F / derivative)
    _require_kernel_finite(delta, :newton_correction, "delta")
    return delta
end

function _component_screens(delta, omega, mu)
    R = parent(real(omega))
    relative_real = abs(real(delta)) / mu
    relative_imag = abs(imag(delta)) / imag(omega)
    real_limit = R(1) / R(BigInt(10)^8)
    imag_limit = R(1) / R(BigInt(10)^6)
    return (passed=Nemo.is_nonnegative(real_limit - relative_real) &&
                    Nemo.is_nonnegative(imag_limit - relative_imag),
            relative_real=relative_real, relative_imag=relative_imag)
end

function _residual_passes(F, precision::Integer)
    R = parent(real(F))
    limit = _kernel_arb(R, BigInt(1)//BigInt(10)^(precision - 20))
    return Nemo.is_nonnegative(limit - abs(real(F))) &&
           Nemo.is_nonnegative(limit - abs(imag(F)))
end

function _residual_norm(F)
    return max(abs(real(F)), abs(imag(F)))
end

function _fraction_in_field(z::Nemo.AcbFieldElem, value::Rational)
    R = parent(real(z))
    return _point_round(_kernel_arb(R, value))
end

function _finite_difference_residual(residual_at::Function, omega, d)
    plus = residual_at(omega + d)
    minus = residual_at(omega - d)
    derivative = _point_round((plus.f - minus.f) / (2d))
    _require_kernel_finite(derivative, :finite_difference, "g_d")
    _require_kernel_nonzero(derivative, :finite_difference, "g_d")
    return derivative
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
    for j in 0:max_updates
        center = residual_at(omega)
        derivative = _finite_difference_residual(residual_at, omega,
                                                  parent(omega)(h))
        delta = _correction(center.f, derivative)
        if residual_passes(center.f) && correction_passes(delta, omega)
            return (omega=omega, center=center, derivative_h=derivative,
                    delta_h=delta, iterations=j,
                    accepted_lambdas=copy(accepted_lambdas),
                    trial_history=copy(trial_history))
        end
        j == max_updates &&
            _kernel_fail(:MAX_UPDATES_NOT_CONVERGED, :newton,
                         "accepted-update limit was reached before the frozen stop")
        current_norm = _residual_norm(center.f)
        accepted = false
        for k in 0:(max_trials - 1)
            lambda = BigInt(1)//BigInt(2)^k
            lambda_value = _fraction_in_field(omega, lambda)
            trial_omega = _point_round(omega + _point_round(delta * lambda_value))
            trial = try
                residual_at(trial_omega)
            catch err
                if err isa KernelFailure && err.category == :DOMAIN_REJECTED
                    push!(trial_history, (lambda, :domain_rejected))
                    continue
                end
                rethrow()
            end
            allowance = _point_round((1 - lambda_value / 4) * current_norm)
            if Nemo.is_nonnegative(allowance - _residual_norm(trial.f))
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
                       sqrt_fn=sqrt, log_fn=log)
    job in KERNEL_JOBS || throw(ArgumentError("kernel job is outside the frozen four-pair configuration"))
    R = Nemo.ArbField(job.bits)
    C = Nemo.AcbField(job.bits)
    (Nemo.precision(R) == job.bits && Nemo.precision(C) == job.bits) ||
        _kernel_fail(:PRECISION_MISMATCH, :runtime_guard, "Arb field precision differs from job identity")

    rg_exact = WP.c13_g_ev_inverse_per_msun() * input.mass_msun
    rg = _point_round(_kernel_arb(R, rg_exact))
    alpha = _point_round(_kernel_arb(R, input.alpha))
    spin = _point_round(_kernel_arb(R, input.spin))
    mu = _point_round(alpha / rg)
    all(Nemo.isfinite, (rg, alpha, spin, mu)) ||
        _kernel_fail(:NONFINITE, :input_conversion, "physical input conversion is nonfinite")
    all(Nemo.is_positive, (rg, alpha, mu)) ||
        _kernel_fail(:DOMAIN_REJECTED, :input_domain, "r_g, alpha and mu must be positive")
    (Nemo.is_nonnegative(spin) && Nemo.is_positive(R(1) - spin)) ||
        _kernel_fail(:DOMAIN_REJECTED, :input_domain, "spin must lie in [0,1)")
    Nemo.is_positive(R(BigInt(1)//BigInt(5) - alpha)) ||
        _kernel_fail(:DOMAIN_REJECTED, :input_domain, "alpha must lie below 0.2")

    x = _point_round(alpha / 2)
    u = _point_round(mu * (1 - x^2 / 2 - 17 * x^4 / 8 + 8 * spin * x^5 / 3))
    runtime = WP.Runtime(R, C, Dict{String,Any}())
    seed_v, alpha_check, omega0 = WP.nlo_imaginary_frequency(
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
    h = _point_round(mu * _kernel_arb(R, BigInt(1)//BigInt(10)^exponent))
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
    h2 = h / 2
    ih = C(R(0), h)
    gh2 = _finite_difference(alpha, input.spin, rg, mu, u, seed_v, omega,
                             job.depth, C(h2); sqrt_fn, log_fn)
    ghi = _finite_difference(alpha, input.spin, rg, mu, u, seed_v, omega,
                             job.depth, ih; sqrt_fn, log_fn)
    delta_h = _correction(center.f, gh)
    delta_h2 = _correction(center.f, gh2)
    delta_ih = _correction(center.f, ghi)
    delta_diff = delta_h - delta_h2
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
    derivative_spread = max(abs(gh - gh2), abs(gh2 - ghi)) / denominator
    local_limit = _kernel_arb(R, BigInt(1)//BigInt(10)^20)
    Nemo.is_nonnegative(local_limit - derivative_spread) ||
        _kernel_fail(:LOCAL_REFERENCE_LIMITED, :local_diagnostic,
                     "finite-difference derivative spread exceeds 1e-20")

    qf, ff = try
        _evaluate_forward(center, job.depth; log_fn)
    catch err
        err isa KernelFailure || rethrow()
        _kernel_fail(:FORWARD_REFERENCE_UNAVAILABLE, :forward_diagnostic,
                     string(err.category, ": ", err.detail))
    end
    q_scale = max(R(1), abs(qf), abs(center.q))
    q_agreement = abs(qf - center.q) / q_scale
    forward_limit = _kernel_arb(R, BigInt(1)//BigInt(10)^(job.precision - 30))
    forward_delta = -(ff - center.f) / gh2
    forward_screens = _component_screens(forward_delta, omega, mu)
    forward_ok = Nemo.is_nonnegative(forward_limit - q_agreement) &&
                 forward_screens.passed
    forward_ok ||
        _kernel_fail(:FORMULATION_NOT_MET, :forward_diagnostic,
                     "forward fraction agreement or correction screens failed")

    omega_dimless = rg * omega
    diagnostics = (precision=job.precision, bits=job.bits, depth=job.depth,
                   iterations=search.iterations,
                   accepted_lambdas=Tuple(search.accepted_lambdas),
                   trial_history=Tuple(search.trial_history),
                   seed_u=u, seed_v=seed_v, omega=omega,
                   q=center.q, residual=center.f, tail=center.tail,
                   derivative_h=gh, derivative_h2=gh2, derivative_ih=ghi,
                   delta_h=delta_h, delta_h2=delta_h2, delta_ih=delta_ih,
                   delta_h_minus_h2=delta_diff,
                   derivative_spread=derivative_spread,
                   forward_q=qf, forward_residual=ff,
                   forward_q_relative_difference=q_agreement,
                   forward_delta=forward_delta, omega_dimensionless=omega_dimless,
                   w_over_mu=imag(omega_dimless) / alpha,
                   gamma_eV=2 * imag(omega),
                   real_asymptotic=(1 - real(omega) / mu) / alpha^2,
                   growth_carrier_ratio=imag(omega) /
                       (spin * mu * alpha^8 / 48))
    return KernelJobResult(:ROOT_QUALIFIED, omega, real(omega), imag(omega),
                           diagnostics, nothing)
end

"""Run one frozen precision/depth job. Only synthetic calls are authorized here."""
function solve_kernel_job(input::KernelInput, job::KernelJob;
                          sqrt_fn=sqrt, log_fn=log)
    try
        return _solve_kernel(input, job; sqrt_fn, log_fn)
    catch err
        err isa KernelFailure || rethrow()
        return KernelJobResult(err.category, nothing, nothing, nothing,
                               (precision=job.precision, bits=job.bits,
                                depth=job.depth, operation=err.operation,
                                detail=err.detail), err.category)
    end
end

function KernelObservation(result::KernelJobResult)
    return KernelObservation(result.status, result.omega_r_eV, result.w_eV;
                            diagnostics=result.diagnostics)
end
