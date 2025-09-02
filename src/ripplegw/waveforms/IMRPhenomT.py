from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import Array

from ..constants import gt, distance_seconds, parsec_si
from . import TaylorT3
from .IMRPhenomT_coeffs import (
    taylor_t3_t0,
    inspiral_amp_22,
    inspiral_cp_22,
    final_mass,
    final_spin,
    INSPIRAL_AMPLITUDE_FUNCS,
    MERGER_FREQUENCY_FUNCS,
    PEAK_AMPLITUDE_FUNCS,
    PEAK_FREQUENCY_FUNCS,
    QNM_FDAMP_FUNCS,
    QNM_FDAMPN2_FUNCS,
    QNM_FRING_FUNCS,
    RINGDOWN_AMPLITUDE_FUNCS,
    RINGDOWN_D3_FUNCS,
    RINGDOWN_FREQ_FUNCS,
)


@jax.jit
def get_phenom_inspiral_coeffs(theta: Array):
    thetapoints = np.array([0.33,0.45,0.55,0.65,0.75,0.82])
    theta_grid = np.power.outer(thetapoints, np.arange(8, 14))

    args = _get_phenomenological_inputs(theta)
    phenom_values = inspiral_cp_22(*args)
    tt0 = taylor_t3_t0(*args)

    eta = args[0]
    times = -5 / (eta * thetapoints**8)
    t3_omega = 2 * TaylorT3.get_inspiral_Freq(times, theta)
    initial_value = 2 * TaylorT3.get_inspiral_Freq(times[0] - tt0, theta)
    omega_points = jnp.hstack([initial_value, phenom_values])
    scaled_values = 4 * (omega_points - t3_omega) / thetapoints**3

    phenom_coeffs = jnp.linalg.solve(theta_grid, scaled_values)
    return phenom_coeffs


@jax.jit
def get_inspiral_Freq(t: Array, theta: Array):
    m1, m2, _, _ = theta

    eta = m1 * m2 / (m1 + m2)**2

    arg = jnp.array(-eta * t / 5)**-0.125

    omega_n = arg**3 / 8

    t3_frequency = TaylorT3.get_inspiral_Freq(t, theta)
    coeffs = get_phenom_inspiral_coeffs(theta)

    def carry_fn(carry, coeff):
        powarg, total = carry
        total += coeff * powarg
        powarg *= arg
        return (powarg, total), jnp.nan

    (_, total), _ = jax.lax.scan(
        carry_fn,
        (omega_n * arg**8, jnp.zeros(arg.shape)),
        coeffs,
    )

    return total + t3_frequency


@jax.jit
def inspiral_phase_22(t: Array, theta: Array, phi_ref: Array):
    m1, m2, _, _ = theta

    eta = m1 * m2 / (m1 + m2)**2
    arg = jnp.array(-eta * t / 5)**-0.125

    phi_n = 10 / (arg**5 * eta) * arg**8

    t3_phase = TaylorT3.get_inspiral_Phi(t, theta, phi_ref)
    phenom_coeffs = get_phenom_inspiral_coeffs(theta)

    def carry_fn(carry, coeff):
        powarg, power, total = carry
        total += coeff * powarg / power
        powarg *= arg
        power += 1
        return (powarg, power, total), jnp.nan

    (_, _, total), _ = jax.lax.scan(
        carry_fn,
        (phi_n, 3, jnp.zeros(arg.shape)),
        phenom_coeffs,
    )

    return total + t3_phase


@partial(jax.jit, static_argnames=("ell", "m"))
def get_inspiral_Amp(t: Array, theta: Array, ell: int = 2, m: int = 2):
    lm = (ell, m)
    coeffs = INSPIRAL_AMPLITUDE_FUNCS[lm](*_get_phenomenological_inputs(theta))

    m1, m2, _, _ = theta
    eta = m1 * m2 / (m1 + m2)**2

    t = jnp.array(t)

    frequency = get_inspiral_Freq(t=t, theta=theta)
    t3_amp = TaylorT3._get_inspiral_Amp(frequency, theta)
    arg = frequency**(1 / 3)

    def carry_fn(carry, coeff):
        powarg, total = carry
        powarg *= arg
        total += coeff * powarg
        return (powarg, total), jnp.nan

    prefactor = 2 * eta * 4 * (np.pi / 5)**0.5 * arg**9
    (_, total), _ = jax.lax.scan(
        carry_fn,
        (prefactor, jnp.zeros(arg.shape, dtype=complex)),
        coeffs,
    )
    return total + t3_amp


@jax.jit
def real_inspiral_amplitude(t, theta):
    amplitude = get_inspiral_Amp(t=t, theta=theta)
    return jnp.sign(amplitude.real) * abs(amplitude)


@jax.jit
def get_ringdown_Freq(t: Array, theta: Array):
    lm = (2, 2)
    inputs = _get_phenomenological_inputs(theta)
    final_dimensionless_spin = final_spin(*inputs)
    final_dimensionless_mass = final_mass(*inputs)

    omega_ring = 2 * np.pi * QNM_FDAMP_FUNCS[lm](final_dimless_spin=final_dimensionless_spin) / final_dimensionless_mass
    omega_peak = PEAK_FREQUENCY_FUNCS[lm](*inputs)
    c2 = RINGDOWN_FREQ_FUNCS[lm](*inputs)
    c3 = RINGDOWN_D3_FUNCS[lm](*inputs)
    c4 = 0
    c1 = (1 + c3 + c4) / (c2 * (c3 + 2 * c4)) * (omega_ring - omega_peak)

    numerator = c3 * jnp.exp(-c2 * t) + 2 * c4 * jnp.exp(-2 * c2 * t)
    denominator = 1 + c3 * jnp.exp(-c2 * t) + c4 * jnp.exp(-2 * c2 * t)

    return omega_ring - c1 * c2 * numerator / denominator


@partial(jax.jit, static_argnames=("ell", "m"))
def get_ringdown_Phi(t: Array, theta: Array, ell: int = 2, m: int = 2):
    lm = (ell, m)
    inputs = _get_phenomenological_inputs(theta)

    final_dimensionless_spin = final_spin(*inputs)
    final_dimensionless_mass = final_mass(*inputs)

    omega_ring = 2 * np.pi * QNM_FRING_FUNCS[lm](final_dimless_spin=final_dimensionless_spin) / final_dimensionless_mass

    c2 = RINGDOWN_FREQ_FUNCS[lm](*inputs)
    c3 = RINGDOWN_D3_FUNCS[lm](*inputs)
    c4 = 0
    omega_peak = PEAK_FREQUENCY_FUNCS[lm](*inputs)

    c1 = (1 + c3 + c4) / (c2 * (c3 + 2 * c4)) * (omega_ring - omega_peak)

    numerator = 1 + c3 * jnp.exp(-c2 * t) + c4 * jnp.exp(-2 * c2 * t)
    denominator = 1 + c3 + c4
    aux = jnp.log(numerator / denominator)

    return c1 * aux + omega_ring * t


@partial(jax.jit, static_argnames=("ell", "m"))
def get_ringdown_Amp(t: Array, theta: Array, ell: int = 2, m: int = 2):
    lm = (ell, m)
    inputs = _get_phenomenological_inputs(theta)

    peak_amplitude = PEAK_AMPLITUDE_FUNCS[lm](*inputs)[1]
    
    final_dimensionless_spin = final_spin(*inputs)
    final_dimensionless_mass = final_mass(*inputs)
    alpha = (
        2 * np.pi * QNM_FDAMP_FUNCS[lm](final_dimless_spin=final_dimensionless_spin)
    ) / final_dimensionless_mass

    d3 = RINGDOWN_AMPLITUDE_FUNCS[lm](*inputs)
    d2 = (
        2 * np.pi * QNM_FDAMPN2_FUNCS[lm](final_dimensionless_spin) / final_dimensionless_mass
        - alpha
    ) / 2
    d1 = peak_amplitude * alpha * jnp.cosh(d3)**2 / d2
    d4 = peak_amplitude - d1 * jnp.tanh(d3)

    t_peak = 0.0

    delta_t = jnp.maximum(t - t_peak, 0)
    damping = jnp.exp(-alpha * delta_t)
    return damping * (d1 * jnp.tanh(d2 * delta_t + d3) + d4)


@partial(jax.jit, static_argnames=("ell", "m"))
def get_merger_Freq(t: Array, theta: Array, ell: int = 2, m: int = 2):
    r"""
    The frequency model in the merger phase is given phenomenologically by a sum over the hyperbolic sin
    $$\omega^{\rm merger} = \sum_{k=0}^{4} a_k \mathrm{arcsinh}^k(\alpha t).$$
    The coefficients $a_{k}$ are unknown, $t$ is the time in units of mass, and $\alpha$ is a computable function of the intrinsic parameters.
    We will also require the derivative of the frequency w.r.t. $t$
    $$\omega^{\prime{\rm merger}} = \sum_{k=1}^{4} a_{k} \frac{k{\alpha} \operatorname{arsinh}^{k - 1}\left({\alpha}t\right)}{\sqrt{{\alpha}^{2} t^{2} + 1}}.$$

    The $a_{k}$ are computed by requiring $C_1$ continuity of the phase at the beginning an end of the merger phase. The fifth condition is obtained by ensuring the frequency at the merger (defined as $-25 M$) is correct. Explicitly, this is
    $$
    \omega(t_{\rm cut}) = \omega^{\rm insp}(t_{\rm cut}) = \omega_0 \\
    \omega(t_{\rm peak}) = \omega^{\rm RD}(t_{\rm peak}) = \omega_1 \\
    \omega(t_{\rm merger}) = \lambda^{\omega}_{\rm merger} = \omega_2 \\
    \omega^{\prime}(t_{\rm cut}) = \omega^{\prime\rm{insp}}(t_{\rm cut}) = \omega_3 \\
    \omega^{\prime}(t_{\rm{peak}}) = \omega^{\prime\rm{RD}}(t_{\rm{peak}}) = \omega_4
    $$
    Here $t_{\rm peak}$ is the time of the peak of the (\ell, m)=(2,2)$ mode.

    We now have a system of five equations and five unknowns, so we can recast this as a linear problem.
    To compactify the notation to come, we define the following shorthand
    $$
    f_{\rm foo} = \mathrm{arcsinh}(\alpha t_{\rm foo}) \\
    g_{\rm foo} = \frac{\alpha}{\sqrt{\alpha^2 t^2_{\rm foo} - 1}}.
    $$

    The system we need to solve can be written
    $$
    \begin{bmatrix}
    1 & f_{\rm cut} & f^2_{\rm cut} & f^3_{\rm cut} & f^4_{\rm cut} \\
    1 & f_{\rm peak} & f^2_{\rm peak} & f^3_{\rm peak} & f^4_{\rm peak} \\
    1 & f_{\rm merger} & f^2_{\rm merger} & f^3_{\rm merger} & f^4_{\rm merger} \\
    0 & g_{\rm{cut}} & g_{\rm{cut}} f_{\rm cut} & g_{\rm{cut}} f^2_{\rm cut} & g_{\rm{cut}} f^3_{\rm cut}\\
    0 & g_{\rm{peak}} & g_{\rm{peak}} f_{\rm{peak}} & g_{\rm{peak}} f^2_{\rm{peak}} & g_{\rm{peak}} f^3_{\rm{peak}}
    \end{bmatrix}
    \begin{bmatrix}
    a_0 \\ a_1 \\ a_2 \\ a_3 \\ a_4
    \end{bmatrix} = 
    \begin{bmatrix}
    \omega_0 \\ \omega_1 \\ \omega_2 \\ \omega_3 \\ \omega_4
    \end{bmatrix}.
    $$
    This can be solved numerically via standard linear algebra methods.
    """
    lm = (ell, m)
    coeffs = merger_frequency_coefficients(theta, ell, m)
    inputs = _get_phenomenological_inputs(theta)
    final_dimensionless_spin = final_spin(*inputs)
    final_dimensionless_mass = final_mass(*inputs)

    alpha = 2 * np.pi * QNM_FDAMP_FUNCS[lm](final_dimless_spin=final_dimensionless_spin) / final_dimensionless_mass
    omega_ring = 2 * np.pi * QNM_FRING_FUNCS[lm](final_dimensionless_spin) / final_dimensionless_mass

    freq_bar = jnp.sum(coeffs * jnp.arcsinh(alpha * t[..., None])**np.arange(5), axis=-1)

    return omega_ring * (1 - freq_bar)


@partial(jax.jit, static_argnames=("ell", "m"))
def get_merger_Phi(t: Array, theta: Array, ell: int = 2, m: int = 2):
    lm = (ell, m)
    coeffs = merger_frequency_coefficients(theta, ell, m)
    inputs = _get_phenomenological_inputs(theta)
    final_dimensionless_spin = final_spin(*inputs)
    final_dimensionless_mass = final_mass(*inputs)

    alpha = 2 * np.pi * QNM_FDAMP_FUNCS[lm](final_dimless_spin=final_dimensionless_spin) / final_dimensionless_mass
    omega_ring = 2 * np.pi * QNM_FRING_FUNCS[lm](final_dimensionless_spin) / final_dimensionless_mass

    values = integral_powers_arcsinh(t, alpha, len(coeffs))

    return omega_ring * (t - jnp.sum(coeffs * values.T, axis=-1))


@partial(jax.jit, static_argnames=("ell", "m"))
def merger_frequency_coefficients(theta: Array, ell: int = 2, m: int = 2):
    lm = (ell, m)
    inputs = _get_phenomenological_inputs(theta)
    eta = inputs[0]
    # t_cut = -5 / (eta * 0.81**8)
    t_cut = -150.0
    t_peak = 0.0
    t_merger = -5 / (eta * 0.95**8)

    final_dimensionless_spin = final_spin(*inputs)
    final_dimensionless_mass = final_mass(*inputs)

    alpha = 2 * np.pi * QNM_FDAMP_FUNCS[lm](final_dimless_spin=final_dimensionless_spin) / final_dimensionless_mass
    omega_ring = 2 * np.pi * QNM_FRING_FUNCS[lm](final_dimensionless_spin) / final_dimensionless_mass

    f_cuts = jnp.arcsinh(alpha * t_cut)**np.arange(5)
    f_peaks = jnp.arcsinh(alpha * t_peak)**np.arange(5)
    f_mergers = jnp.arcsinh(alpha * t_merger)**np.arange(5)

    g_cut = (1 + alpha**2 * t_cut**2)**-0.5
    g_peak = (1 + alpha**2 * t_peak**2)**-0.5

    omega_cut = m * get_inspiral_Freq(t=t_cut, theta=theta)
    omega_cut_bar = 1 - omega_cut / omega_ring

    omega_peak = get_ringdown_Freq(t=t_peak, theta=theta, ell=ell, m=m)
    omega_peak_bar = 1 - omega_peak / omega_ring

    omega_merger = MERGER_FREQUENCY_FUNCS[lm](*inputs)
    omega_merger_bar = 1 - omega_merger / omega_ring

    matrix = jnp.array([
        f_cuts,
        f_peaks,
        f_mergers,
        jnp.concatenate([jnp.array([0]), g_cut * np.arange(1, 5) * f_cuts[:-1]]),
        jnp.concatenate([jnp.array([0]), g_peak * np.arange(1, 5) * f_peaks[:-1]]),
    ])
    target = jnp.array([
        omega_cut_bar,
        omega_peak_bar,
        omega_merger_bar,
        -2 * jax.grad(get_inspiral_Freq)(t_cut, theta=theta) / omega_ring,
        -jax.grad(get_ringdown_Freq)(t_peak, theta=theta) / omega_ring,
    ])
    coeffs = jnp.linalg.solve(matrix, target)
    return coeffs


@partial(jax.jit, static_argnames=("n",))
def integral_powers_arcsinh(x, a, n):
    z = a * x
    gradient = (1 + z**2)**0.5 / a
    arsinh = jnp.arcsinh(z)
    values = list()
    values.append(x)
    values.append(x * arsinh - gradient)
    for i in range(2, n):
        values.append(
            x * arsinh**i
            - i * gradient * arsinh**(i - 1)
            + i * (i - 1) * values[-2]
        )
    return jnp.array(values)


@partial(jax.jit, static_argnames=("ell", "m"))
def get_merger_Amp(t: Array, theta: Array, ell: int = 2, m: int = 2):
    r"""
    The amplitude model is simpler and depends on the time relative to the peak amplitude $\tau = t - t_{\rm peak}$
    $$
    H^{\rm merger}(t) = b_0 + b_1 \tau^2 + b_2 \mathrm{sech}^{1 / 7}(2\alpha \tau) + b_3 \mathrm{sech}(\alpha\tau).
    $$
    The gradient of the amplitude is given by
    $$H^{\prime{\rm merger}}(t) = 2 b_1 \tau - \frac{2}{7}\alpha b_2 \mathrm{sech}^{1/7}(2\alpha\tau) \mathrm{tanh}(2\alpha\tau) - \alpha b_3 \mathrm{sech}(\alpha\tau) \mathrm{tanh}(\alpha\tau).$$

    For amplitude, we do not require continuity of the derivative at the end of the merger and so we have
    $$
    H(t_{\rm cut}) = H^{\rm insp}(t_{\rm cut}) = h_0 \\
    H(t_{\rm peak}) = H^{\rm insp}(t_{\rm peak}) = h_1 \\
    H(t_{\rm merger}) = \lambda^{H}_{\rm merger} = h_2 \\
    H^{\prime}(t_{\rm cut}) = H^{\prime{\rm insp}}(t_{\rm cut}) = h_3.
    $$

    This time we define
    $$
    \mathrm{sech}(x) = s_{x} \\
    \mathrm{tanh}(x) = t_{x}
    $$
    and write
    $$
    b_0 + b_1 \tau^2_{\rm cut} + b_2 s^{1 / 7}_{2\alpha \tau_{\rm cut}} + b_3 s_{\alpha\tau_{\rm cut}} = h_0 \\
    b_0 + b_1 \tau^2_{\rm peak} + b_2 s^{1 / 7}_{2\alpha \tau_{\rm peak}} + b_3 s_{\alpha\tau_{\rm peak}} = h_1 \\
    b_0 + b_1 \tau^2_{\rm merger} + b_2 s^{1 / 7}_{2\alpha \tau_{\rm merger}} + b_3 s_{\alpha\tau_{\rm merger}} = h_2 \\
    2 b_1 \tau - \frac{2}{7}\alpha b_2 s^{1/7}_{2\alpha\tau_{\rm cut}} t_{2\alpha\tau_{\rm cut}} - \alpha b_3 s_{\alpha\tau_{\rm cut}} t_{\alpha\tau_{\rm cut}} = h_3.
    $$
    Our linear system is then
    $$
    \begin{bmatrix}
    1 & \tau^2_{\rm cut} & s^{1 / 7}_{2\alpha \tau_{\rm cut}} & s_{\alpha\tau_{\rm cut}} \\
    1 & \tau^2_{\rm peak} & s^{1 / 7}_{2\alpha \tau_{\rm peak}} & s_{\alpha\tau_{\rm peak}} \\
    1 & \tau^2_{\rm merger} & s^{1 / 7}_{2\alpha \tau_{\rm merger}} & s_{\alpha\tau_{\rm merger}} \\
    0 & 2\tau_{\rm cut} & -\frac{2}{7}\alpha s^{1/7}_{2\alpha\tau_{\rm cut}} t_{2\alpha\tau_{\rm cut}} & -\alpha s_{\alpha\tau_{\rm cut}} t_{\alpha\tau_{\rm cut}}
    \end{bmatrix}
    \begin{bmatrix}
    b_0 \\ b_1 \\ b_2 \\ b_3
    \end{bmatrix} = 
    \begin{bmatrix}
    h_0 \\ h_1 \\ h_2 \\ h_3
    \end{bmatrix}.
    $$
    """
    lm = (ell, m)
    inputs = _get_phenomenological_inputs(theta)
    coeffs = merger_amplitude_coefficients(theta, ell, m)

    t_peak = 0.0
    tau = t - t_peak
    alpha = 2 * np.pi * QNM_FDAMP_FUNCS[lm](final_dimless_spin=final_spin(*inputs)) / final_mass(*inputs)

    return jnp.sum(coeffs * merger_amplitude_terms(tau, alpha).T, axis=-1)


@jax.jit
def merger_amplitude_terms(tau, alpha):
    return jnp.array([
        jnp.ones_like(tau),
        1 / jnp.cosh(2 * alpha * tau)**(1 / 7),
        1 / jnp.cosh(alpha * tau),
        tau**2,
    ])


@jax.jit
def merger_amplitude_gradient_terms(tau, alpha):
    return jnp.array([
        0,
        -2 / 7 * alpha / jnp.cosh(2 * alpha * tau)**(1 / 7) * jnp.tanh(2 * alpha * tau),
        -alpha / jnp.cosh(alpha * tau) * jnp.tanh(alpha * tau),
        2 * tau,
    ])


@partial(jax.jit, static_argnames=("ell", "m"))
def merger_amplitude_coefficients(theta: Array, ell: int = 2, m: int = 2):
    lm = (ell, m)

    inputs = _get_phenomenological_inputs(theta)

    t_cut = -150.0
    t_merger = -25.0
    t_peak = 0.0

    tau_cut = t_cut - t_peak
    tau_merger = t_merger - t_peak
    tau_peak = 0.0

    alpha = 2 * np.pi * QNM_FDAMP_FUNCS[lm](final_dimless_spin=final_spin(*inputs)) / final_mass(*inputs)

    matrix = jnp.array([
        merger_amplitude_terms(tau_cut, alpha),
        merger_amplitude_terms(tau_merger, alpha),
        merger_amplitude_terms(tau_peak, alpha),
        merger_amplitude_gradient_terms(tau_cut, alpha),
    ])
    target = jnp.array([
        real_inspiral_amplitude(t=t_cut, theta=theta),
        *PEAK_AMPLITUDE_FUNCS[lm](*inputs),
        jax.grad(real_inspiral_amplitude)(t_cut, theta),
    ])
    coeffs = jnp.linalg.solve(matrix, target)
    return coeffs


@jax.jit
def _get_phenomenological_inputs(theta):
    m1, m2, chi1, chi2 = theta

    eta = m1 * m2 / (m1 + m2)**2
    S = (m1**2 * chi1 + m2**2 * chi2) / (m1**2 + m2**2)
    dchi = chi1 - chi2
    delta = abs(m1 - m2) / (m1 + m2)
    return eta, S, dchi, delta


@jax.jit
def IMRPhenomTPhase(t: Array, theta: Array, phi_ref: Array):
    m1, m2, _, _ = theta
    M_s = (m1 + m2) * gt
    tM_s = t / M_s
    Mtot = m1 + m2
    m1 /= Mtot
    m2 /= Mtot
    theta = jnp.array([m1, m2, theta[2], theta[3]])
    t_cut_22 = -5.0 / (m1 * m2 * 0.81**8)
    phi_1 = inspiral_phase_22(jnp.array(t_cut_22), theta, phi_ref) - get_merger_Phi(t_cut_22, theta)
    phi_2 = get_merger_Phi(0.0, theta) - get_ringdown_Phi(0.0, theta)
    return jnp.select(
        [tM_s < t_cut_22, tM_s < 0, tM_s >= 0],
        [
            inspiral_phase_22(tM_s, theta, phi_ref),
            get_merger_Phi(tM_s, theta) + phi_1,
            get_ringdown_Phi(tM_s, theta) + phi_2 + phi_1,
        ],
        0.0,
    )


@partial(jax.jit, static_argnames=("ell", "m"))
def IMRPhenomTHMPhase(t: Array, theta: Array, phi_22: Array, ell: int = 2, m: int = 2):
    m1, m2, _, _ = theta
    M_s = (m1 + m2) * gt
    tM_s = t / M_s
    # Mtot = m1 + m2
    # m1 /= Mtot
    # m2 /= Mtot
    # theta = jnp.array([m1, m2, theta[2], theta[3]])
    # t_cut_22 = -5.0 / (m1 * m2 * 0.81**8)
    # phi_1 = inspiral_phase_22(jnp.array(t_cut_22), theta, phi_ref) - get_merger_Phi(t_cut_22, theta)
    # phi_2 = get_merger_Phi(0.0, theta) - get_ringdown_Phi(0.0, theta)
    phi_cut = jnp.angle(get_inspiral_Amp(-150, theta))
    return jnp.select(
        [tM_s < -150, tM_s < 0, tM_s >= 0],
        [
            m / 2 * phi_22,
            get_merger_Phi(tM_s, theta) - phi_cut,
            get_ringdown_Phi(tM_s, theta) - phi_cut,
        ],
        0.0,
    )


@jax.jit
def IMRPhenomTAmp(t: Array, theta: Array, distance=jnp.array(100.0)):
    m1, m2, _, _ = theta
    M_s = (m1 + m2) * gt
    D_s = distance * parsec_si * distance_seconds
    tM_s = t / M_s
    Mtot = m1 + m2
    m1 /= Mtot
    m2 /= Mtot
    ampfac = M_s / D_s / (np.sqrt(16*np.pi/5) / 2)
    # ampfac = gt / PC_SI * C_SI
    theta = jnp.array([m1, m2, theta[2], theta[3]])
    return ampfac * jnp.select(
        [tM_s < -150, tM_s < 0, tM_s >= 0],
        [
            get_inspiral_Amp(tM_s, theta),
            get_merger_Amp(tM_s, theta).astype(complex),
            get_ringdown_Amp(tM_s, theta).astype(complex),
        ],
        0.0j,
    )


"""
double IMRPhenomTTaylorT3(REAL8 theta, IMRPhenomTPhase22Struct *pPhase){

   REAL8 theta2 = theta*theta;
   REAL8 theta3 = theta2*theta;
   REAL8 theta4 = theta2*theta2;
   REAL8 theta5 = theta3*theta2;
   REAL8 theta6 = theta3*theta3;
   REAL8 theta7 = theta4*theta3;

   REAL8 fac = theta3/8;
   REAL8 logterm = (107*log(theta))/280.;

   REAL8 out = (1 + pPhase->omega1PN*theta2 + pPhase->omega1halfPN*theta3 + pPhase->omega2PN*theta4 + pPhase->omega2halfPN*theta5 + pPhase->omega3PN*theta6 + logterm*theta6 + pPhase->omega3halfPN*theta7);

   return 2*fac*out;
}

double IMRPhenomTInspiralOmegaAnsatz22(REAL8 theta, IMRPhenomTPhase22Struct *pPhase){

   REAL8 theta8 = pow(theta,8);
   REAL8 theta9 = theta8*theta;
   REAL8 theta10 = theta9*theta;
   REAL8 theta11 = theta10*theta;
   REAL8 theta12 = theta11*theta;
   REAL8 theta13 = theta12*theta;

   REAL8 fac = theta*theta*theta/8;

   REAL8 taylort3 = IMRPhenomTTaylorT3(theta, pPhase);

   REAL8 out =  pPhase->omegaInspC1*theta8 + pPhase->omegaInspC2*theta9 + pPhase->omegaInspC3*theta10 + pPhase->omegaInspC4*theta11 + pPhase->omegaInspC5*theta12 + pPhase->omegaInspC6*theta13;

   return taylort3 + 2*fac*out;
}
"""

def test_inspiral_frequency():
    from .TaylorT3 import get_inspiral_Freq as get_inspiral_Freq_T3
    params = (100, 20, 0.9, -0.9)
    eta = 100 * 20 / 120**2

    t = -1000

    t3 = get_inspiral_Freq_T3(t, params)

    theta = (-eta * t / 5)**(-1 / 8)

    fac = theta**3 / 8

    coeffs = get_phenom_inspiral_coeffs(params)
    theta_powers = theta ** (8 + jnp.arange(len(coeffs)))

    expected = fac * jnp.sum(coeffs * theta_powers) + t3

    assert jnp.isclose(expected, get_inspiral_Freq(t, params))


def test_inspiral_amplitude():
    from .TaylorT3 import _get_inspiral_Amp as get_inspiral_Amp_T3

    params = (100, 20, 0.9, -0.9)
    eta = 100 * 20 / 120**2

    t = -1000

    frequency = get_inspiral_Freq(t, params)
    t3 = get_inspiral_Amp_T3(frequency, params)
    x = frequency**(2 / 3)

    fac = 2 * eta * (16 * np.pi / 5)**0.5 * x

    coeffs = inspiral_amp_22(*_get_phenomenological_inputs(params))
    x_powers = x ** (4 + jnp.arange(len(coeffs)) / 2)

    expected = t3 + fac * (jnp.sum(coeffs * x_powers))

    assert jnp.isclose(expected, get_inspiral_Amp(t, params))


def test_inspiral_phase():

    params = (100, 20, 0.9, -0.9)
    eta = 100 * 20 / 120**2

    t = jnp.array([-1000.0, -900.0])

    thetabar = (-eta * t)**(-1 / 8)
    theta = thetabar * 5**0.125
    from .TaylorT3 import PHASING_FUNCS, pn_phasing_6l
    coeffs = jnp.array([func(params) for func in PHASING_FUNCS])
    phenom_coeffs = get_phenom_inspiral_coeffs(params)
    log = jnp.log
    pow = jnp.power

    expected = (
        - 168
        - 280*coeffs[2]*pow(theta,2)
        - 420*coeffs[3]*pow(theta,3)
        - 840*coeffs[4]*pow(theta,4)
        + 840*coeffs[5]*(log(thetabar) + log(eta) / 8)*pow(theta,5)
        + 840*coeffs[6]*pow(theta,6)
        + 420*coeffs[7]*pow(theta,7)
        + 840*pn_phasing_6l(params)*(log(theta) - 1)*pow(theta,6)
        + 280*phenom_coeffs[0]*pow(theta,8)
        + 210*phenom_coeffs[1]*pow(theta,9)
        + 168*phenom_coeffs[2]*pow(theta,10)
        + 140*phenom_coeffs[3]*pow(theta,11)
        + 120*phenom_coeffs[4]*pow(theta,12)
        + 105*phenom_coeffs[5]*pow(theta,13)
    )/(84 * eta*pow(theta,5))

    ours = inspiral_phase_22(t, params, 0.0)

    assert jnp.isclose(jnp.diff(expected), jnp.diff(ours))
