import numpy as np
import jax
import jax.numpy as jnp
from jax import Array

pow = jnp.power
jax.config.update("jax_enable_x64", True)


@jax.jit
def pn_phasing_0(theta):
    return 1.0


@jax.jit
def pn_phasing_1(theta):
    return 0.0


@jax.jit
def pn_phasing_2(theta):
    m1, m2, _, _ = theta
    eta = m1 * m2 / (m1 + m2)**2
    return 743 / 2688 + 11 * eta / 32


@jax.jit
def pn_phasing_3(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2

    term = -3 * np.pi / 10
    for (mass, spin) in ((m1, chi1), (m2, chi2)):
        term += 113 / 160 * mass * spin
        term -= 19 / 80 * eta * spin
    return term


@jax.jit
def pn_phasing_4(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2

    term = (
        1855099 / 14450688
        + 56975 * eta / 258048
        + 371 * eta**2 / 2048
        - 237 * eta *  chi1 * chi2 / 512
    )
    for (mass, spin) in ((m1, chi1**2), (m2, chi2**2)):
        term -= 243 * mass * spin / 1024
        term += 243 * eta * spin / 1024
    return term


@jax.jit
def pn_phasing_5(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2

    delta = m1 - m2

    term = (
        -7729 * np.pi / 21504
        + 13 * np.pi * eta / 256
        + 7 * eta / 128 * delta * (chi1 - chi2)
    )
    for (mass, spin) in ((m1, chi1), (m2, chi2)):
        term += (
            146597 / 64512 * (mass * spin)
            - 1213 * eta * spin / 1152
            - 17 * eta**2 * spin / 128
        )
    return term


@jax.jit
def pn_phasing_6(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2

    eta2 = eta * eta
    eta3 = eta * eta2

    delta = m1 - m2

    # Spin variables
    chi12 = chi1 * chi1
    chi22 = chi2 * chi2

    # the order of operations is important here to avoid
    # overflow in 32-bit precision
    term = (
        -720817631400877 / 288412611379200
        + 107 / 280 * np.euler_gamma
        + 53 / 200 * np.pi**2
        + 25302017977 / 4161798144 * eta
        - 451 / 2048 * np.pi**2 * eta
        - 377345 / 1376256 * eta * chi1 * chi2
        + 453767 / 4915200 * eta * delta * (chi12 - chi22)
        - 30913 / 1835008 * eta2
        - 488071 / 1228800 * eta2 * chi1 * chi2
        + 107 / 280 * np.log(2)
        + 235925 / 1769472 * eta3
    )
    for mass, spin in ((m1, chi1), (m2, chi2)):
        term += (
            - 6127 / 6400 * np.pi * mass * spin
            - 16928263 / 68812800 * mass * spin**2
            + 1051 / 3200 * np.pi * eta * spin
            + 23281001 / 68812800 * eta * spin**2
            + 335129 / 2457600 * eta2 * spin**2
        )
    return term


@jax.jit
def pn_phasing_7(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2

    eta2 = eta * eta
    eta3 = eta * eta2

    delta = m1 - m2

    term = (
        - 188516689 / 433520640 * np.pi
        - 97765 / 258048 * np.pi * eta
        + 3537 / 2560 * np.pi * eta * chi1 * chi2
        - 28633921 / 12386304 * eta * delta * (chi1 - chi2)
        + 71931 / 163840 * eta * delta * (chi1**3 - chi2**3)
        + 141769 / 1290240 * eta2 * np.pi
        + 2591 / 46080 * eta2 * delta * (chi1 - chi2)
    )
    for mass, spin in ((m1, chi1), (m2, chi2)):
        term += (
            6579635551 / 650280960 * mass * spin
            + 3663 / 5120 * np.pi * mass * spin**2
            - 67493 / 81920 * mass * spin**3
            - 1496368361 / 185794560 * eta * spin
            - 3663 / 5120 * np.pi * eta * spin**2
            + 206917 / 163840 * eta * spin**3
            - 192709 / 81920 * eta * chi1 * chi2 * mass * spin
            - 840149 / 15482880 * eta2 * spin
            - 2219 / 40960 * eta2 * spin**3
            + 1343 / 40960 * eta2 * chi1 * chi2 * spin
            - 12029 / 92160 * eta3 * spin
        )
    return term


@jax.jit
def pn_phasing_6l(theta):
    return 107 / 280


@jax.jit
def pn_amplitude_0_22(theta):
    return 1.0


@jax.jit
def pn_amplitude_1_22(theta):
    return 0.0


@jax.jit
def pn_amplitude_2_22(theta):
    m1, m2, _, _ = theta
    eta = m1 * m2 / (m1 + m2)**2

    return -107 / 42 + 55 * eta / 42


@jax.jit
def pn_amplitude_3_22(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2
    delta = m1 - m2

    term = 2 * np.pi - 2 * delta * (chi1 - chi2) / 3
    for spin in (chi1, chi2):
        term += -2 * spin / 3 + 2 * eta * spin / 3
    return term


@jax.jit
def pn_amplitude_4_22(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2

    # Spin variables
    chi12 = chi1 * chi1
    chi22 = chi2 * chi2

    term = (
        - 2173 / 1512
        - 1069 * eta / 216
        + 2047 * eta**2 / 1512
        - eta * (chi1 - chi2)**2
    )
    for mass, spin in ((m1, chi12), (m2, chi22)):
        term += mass * spin
    return term


@jax.jit
def pn_amplitude_5_22(theta):
    mass_1, mass_2, _, _ = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2

    return (
        - 107 * np.pi / 21
        + 34 * np.pi * eta / 21
        - 24j * eta
    )


@jax.jit
def pn_amplitude_6_22(theta):
    mass_1, mass_2, _, _ = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2

    return (
        27027409 / 646800
        - 856 * np.euler_gamma / 105
        + 2 * np.pi**2 / 3
        + 428j * np.pi / 105
        - 428 / 105 * np.log(16)
        - 278185 * eta / 33264
        + 41 * np.pi**2 * eta / 96
        - 20261 * eta**2 / 2772
        + 114635 * eta**3 / 99792
    )


@jax.jit
def pn_amplitude_7_22(theta):
    mass_1, mass_2, _, _ = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2

    return (
        - 2173 * np.pi / 756
        - 2495 * np.pi * eta / 378
        + 14333j * eta / 162
        + 40 * np.pi * eta**2 / 27
        - 4066j * eta**2 / 945
    )


@jax.jit
def pn_amplitude_6l_22(theta):
    return -428 / 105


@jax.jit
def pn_amplitude_0_21(theta):
    return 0.0


@jax.jit
def pn_amplitude_1_21(theta):
    m1, m2, _, _ = theta
    delta = (m1 - m2) / (m1 + m2)
    return delta / 3


@jax.jit
def pn_amplitude_2_21(theta):
    mass_1, mass_2, chi1, chi2 = theta
    m1 = mass_1 / (mass_1 + mass_2)
    m2 = mass_2 / (mass_1 + mass_2)

    return (-chi1*m1 + chi2*m2) / 2


@jax.jit
def pn_amplitude_3_21(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2
    delta = m1 - m2

    return -17 * delta / 84 + 5 * delta * eta / 21


@jax.jit
def pn_amplitude_4_21(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2
    delta = m1 - m2

    # Spin variables
    chi12 = chi1 * chi1
    chi22 = chi2 * chi2

    term = 1j * (
        - delta / 6
        - 2 * delta * np.log(2) / 3
    ) + (
        delta * np.pi / 3
        - (chi1 * m1 + chi2 * m2) / 6
        + 205 * (chi1 - chi2) * eta / 84
        + 11 * (chi1 + chi2) * delta * eta / 28
    )
    for mass, spin in ((m1, chi12), (m2, chi22)):
        term += mass * spin
    return term


@jax.jit
def pn_amplitude_5_21(theta):
    mass_1, mass_2, _, _ = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2
    delta = m1 - m2

    return (
        - 43 * delta / 378
        - 509 * delta * eta / 378
        + 79 * delta * eta**2 / 504
    )


@jax.jit
def pn_amplitude_6_21(theta):
    mass_1, mass_2, _, _ = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2
    delta = m1 - m2

    return (
        delta * eta * np.pi / 84
        - 17 * delta * np.pi / 84
    ) + 1j * (
        17 * delta * (1 + np.log(16)) / 168
        - 353 * delta * eta / 84
        - delta * eta * np.log(2) / 7
    )


@jax.jit
def pn_amplitude_7_21(theta):
    return 0.0


@jax.jit
def pn_amplitude_6l_21(theta):
    return 0.0


@jax.jit
def pn_amplitude_0_33(theta):
    return 0.0


@jax.jit
def pn_amplitude_1_33(theta):
    m1, m2, _, _ = theta
    delta = (m1 - m2) / (m1 + m2)
    return 3 * delta / 4 * (15 / 14)**0.5


@jax.jit
def pn_amplitude_2_33(theta):
    mass_1, mass_2, chi1, chi2 = theta
    m1 = mass_1 / (mass_1 + mass_2)
    m2 = mass_2 / (mass_1 + mass_2)

    return (-chi1*m1 + chi2*m2) / 2


@jax.jit
def pn_amplitude_3_21(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2
    delta = m1 - m2

    return -17 * delta / 84 + 5 * delta * eta / 21


@jax.jit
def pn_amplitude_4_21(theta):
    mass_1, mass_2, chi1, chi2 = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2
    delta = m1 - m2

    # Spin variables
    chi12 = chi1 * chi1
    chi22 = chi2 * chi2

    term = 1j * (
        - delta / 6
        - 2 * delta * np.log(2) / 3
    ) + (
        delta * np.pi / 3
        - (chi1 * m1 + chi2 * m2) / 6
        + 205 * (chi1 - chi2) * eta / 84
        + 11 * (chi1 + chi2) * delta * eta / 28
    )
    for mass, spin in ((m1, chi12), (m2, chi22)):
        term += mass * spin
    return term


@jax.jit
def pn_amplitude_5_21(theta):
    mass_1, mass_2, _, _ = theta
    total_mass = mass_1 + mass_2
    m1 = mass_1 / total_mass
    m2 = mass_2 / total_mass
    eta = m1 * m2
    delta = m1 - m2

    return (
        - 43 * delta / 378
        - 509 * delta * eta / 378
        + 79 * delta * eta**2 / 504
    )


@jax.jit
def pn_amplitude_6_33(theta):
    return 0


@jax.jit
def pn_amplitude_7_33(theta):
    return 0.0


@jax.jit
def pn_amplitude_6l_33(theta):
    return 0.0


@jax.jit
def pn_orbital_0(theta):
    return 1.0


@jax.jit
def pn_orbital_1(theta):
    return 0.0


@jax.jit
def pn_orbital_2(theta):
    m1, m2, _, _ = theta
    eta = m1 * m2 / (m1 + m2)**2

    return 3 / 2 + eta / 6


@jax.jit
def pn_orbital_3(theta):
    m1, m2, chi1, chi2 = theta
    m1 = m1 / (m1 + m2)
    m2 = m2 / (m1 + m2)
    eta = m1 * m2 / (m1 + m2)**2

    return (
        5 * eta / 6 * (chi1 + chi2)
        - 10 / 3 * (m1 * chi1 - m2 * chi2)
    )


@jax.jit
def pn_orbital_4(theta):
    m1, m2, chi1, chi2 = theta
    m1 = m1 / (m1 + m2)
    m2 = m2 / (m1 + m2)
    eta = m1 * m2 / (m1 + m2)**2
    eta2 = eta * eta

    # Spin variables
    chi12 = chi1 * chi1
    chi22 = chi2 * chi2

    term = (
        27 / 8
        - 19 * eta / 8
        + eta2 / 24
        - eta * (chi12 - chi22)
    )
    for mass, spin in ((m1, chi12), (m2, chi22)):
        term += mass * spin
    return term


@jax.jit
def pn_orbital_5(theta):
    m1, m2, chi1, chi2 = theta
    m1 = m1 / (m1 + m2)
    m2 = m2 / (m1 + m2)
    eta = m1 * m2 / (m1 + m2)**2

    term = 0
    for mass, spin in ((m1, chi1), (m2, chi2)):
        term += (
            35 / 8 * eta * spin
            + 7 * eta / 72 * mass * spin
            - 7 * mass * spin
        )
    return term


@jax.jit
def pn_orbital_6(theta):
    m1, m2, _, _ = theta
    m1 = m1 / (m1 + m2)
    m2 = m2 / (m1 + m2)
    eta = m1 * m2 / (m1 + m2)**2
    eta2 = eta * eta
    eta3 = eta * eta2

    return (
        135 / 16
        - 6889 * eta / 144
        + 41 * np.pi**2 * eta / 24
        + 31 * eta2 / 24
        - 7 * eta3 / 1296
    )


@jax.jit
def pn_orbital_7(theta):
    m1, m2, chi1, chi2 = theta
    m1 = m1 / (m1 + m2)
    m2 = m2 / (m1 + m2)
    eta = m1 * m2 / (m1 + m2)**2
    eta2 = eta * eta
    eta3 = eta * eta2

    Seta = (m1 - m2) / (m1 + m2)

    term = (
        633 * Seta * eta * (chi1 - chi2)
        - 7 * eta2 * Seta * (chi1 - chi2) / 16
    )
    for mass, spin in ((m1, chi1), (m2, chi2)):
        term += (
            - 81 * mass * spin / 4
            + 1119 * eta * spin / 32
            + 3 * eta / 2 * (chi1 - chi2) * mass * spin**2
            - 43 * eta2 * spin / 4
            - 3 * eta2 / 2 * spin * (chi1 - chi2)**2
            - eta3 / 16 * spin
        )
    return term


@jax.jit
def pn_orbital_8(theta):
    m1 = m1 / (m1 + m2)
    m2 = m2 / (m1 + m2)
    m1, m2, _, _ = theta
    eta = m1 * m2 / (m1 + m2)**2
    eta2 = eta * eta
    eta3 = eta * eta2

    return (
        2835 / 128
        + 98869 * eta / 5760
        - 128 * eta * np.euler_gamma / 3
        - 6455 * np.pi**2 * eta / 1536
        + 356035 * eta2 / 3456
        - 2255 * np.pi**2 * eta2 / 576
        - 215 * eta3 / 1728
        - 55 * eta**4 / 31104
        - 64 * eta / 3 * np.log(16)
    )


@jax.jit
def pn_orbital_8l(theta):
    return - 128 / 3


AMPLITUDE_FUNCS_22 = [
    pn_amplitude_0_22,
    pn_amplitude_1_22,
    pn_amplitude_2_22,
    pn_amplitude_3_22,
    pn_amplitude_4_22,
    pn_amplitude_5_22,
    pn_amplitude_6_22,
    pn_amplitude_7_22,
]

AMPLITUDE_FUNCS_21 = [
    pn_amplitude_0_21,
    pn_amplitude_1_21,
    pn_amplitude_2_21,
    pn_amplitude_3_21,
    pn_amplitude_4_21,
    pn_amplitude_5_21,
    pn_amplitude_6_21,
    pn_amplitude_7_21,
]

PN_AMPLITUDE_FUNCS = {
    (2, 2): AMPLITUDE_FUNCS_22,
    (2, 1): AMPLITUDE_FUNCS_21,
}
LOG_AMPLITUDE_FUNCS = {
    (2, 2): pn_amplitude_6l_22,
    (2, 1): pn_amplitude_6l_21,
}

PHASING_FUNCS = [
    pn_phasing_0,
    pn_phasing_1,
    pn_phasing_2,
    pn_phasing_3,
    pn_phasing_4,
    pn_phasing_5,
    pn_phasing_6,
    pn_phasing_7,
]


ORBITAL_FUNCS = [
    pn_orbital_0,
    pn_orbital_1,
    pn_orbital_2,
    pn_orbital_3,
    pn_orbital_4,
    pn_orbital_5,
    pn_orbital_6,
    pn_orbital_7,
    pn_orbital_8,
]


@jax.jit
def get_inspiral_Freq(t: Array, theta: Array):
    m1, m2, _, _ = theta
    tM_s = t

    eta = m1 * m2 / (m1 + m2)**2

    arg = jnp.array(-eta * tM_s / 5)**-0.125

    omega_n = arg**3 / 8

    coeffs = jnp.array([func(theta) for func in PHASING_FUNCS])

    def carry_fn(carry, coeff):
        powarg, total = carry
        total += coeff * powarg
        powarg *= arg
        return (powarg, total), jnp.nan

    (_, total), _ = jax.lax.scan(
        carry_fn,
        (omega_n, jnp.zeros(arg.shape)),
        coeffs,
    )
    total += omega_n * pn_phasing_6l(theta) * arg**6 * jnp.log(arg)

    return total


@jax.jit
def get_inspiral_Amp(t: Array, theta: Array):
    frequency = get_inspiral_Freq(t=t, theta=theta)
    return _get_inspiral_Amp(frequency, theta)


@jax.jit
def _get_inspiral_Amp(frequency: Array, theta: Array):
    coeffs = jnp.array([func(theta) for func in AMPLITUDE_FUNCS_22])

    m1, m2, _, _ = theta
    eta = m1 * m2 / (m1 + m2)**2

    arg = (frequency)**(1 / 3)
    x = arg**2

    def carry_fn(carry, coeff):
        powarg, total = carry
        total += coeff * powarg
        powarg *= arg
        return (powarg, total), jnp.nan

    prefactor = 2 * eta * 4 * (np.pi / 5)**0.5 * x
    (_, total), _ = jax.lax.scan(
        carry_fn,
        (prefactor, jnp.zeros(arg.shape, dtype=complex)),
        coeffs,
    )
    total += prefactor * pn_amplitude_6l_22(theta) * x**3 * jnp.log(16 * x)
    return total


@jax.jit
def get_inspiral_Phi(t: Array, theta: Array, phi_ref: Array):
    m1, m2, _, _ = theta
    tM_s = t

    eta = m1 * m2 / (m1 + m2)**2
    arg = jnp.array(-eta * tM_s / 5)**-0.125
    logarg = jnp.log(arg)

    phi_n = 10 / (arg**5 * eta)

    coeffs = jnp.array([func(theta) for func in PHASING_FUNCS])

    def carry_fn(carry, coeff):
        powarg, power, total = carry
        factor = jax.lax.select(
            power == 0,
            logarg - np.log(5**0.125),
            jnp.ones(logarg.shape) / power,
        )
        total += coeff * powarg * factor
        powarg *= arg
        power += 1
        return (powarg, power, total), jnp.nan

    (_, _, total), _ = jax.lax.scan(
        carry_fn,
        (phi_n, -5, jnp.zeros(arg.shape)),
        coeffs,
    )
    total += phi_n * pn_phasing_6l(theta) * arg**6 * (logarg - 1)

    return total + phi_ref


def test_pn_phasing():
    expected = [
        1.0,
        0.0,
        0.3618427,
        -1.0329549,
        0.18763036,
        -1.3475896,
        1.96153263,
        -2.445742,
        107 / 280,
    ]
    for func, value in zip(PHASING_FUNCS + [pn_phasing_6l], expected):
        assert jnp.isclose(func(jnp.array([35.0, 30.0, 0.3, -0.7])), value)


def test_pn_amplitude():
    expected = [
        1.0,
        0.0,
        -2.22217526,
        6.43229773,
        -2.55740569,
        -14.74308978-5.96449704j,
        30.89418643+12.80583005j,
        -13.8959138+21.7222042j,
        -4.0761905,
    ]
    for func, value in zip(AMPLITUDE_FUNCS_22 + [pn_amplitude_6l_22], expected):
        assert jnp.isclose(func(jnp.array([35.0, 30.0, 0.3, -0.7])), value)


def test_inspiral_frequency():

    params = (100, 20, 0.9, -0.9)
    eta = 100 * 20 / 120**2

    t = -1000

    theta = (-eta * t / 5)**(-1 / 8)

    fac = theta**3 / 8
    logterm = pn_phasing_6l(params) * jnp.log(theta) * theta**6

    coeffs = jnp.array([
        func(params) for func in PHASING_FUNCS
    ])
    theta_powers = theta ** jnp.arange(len(PHASING_FUNCS))

    expected = fac * (jnp.sum(coeffs * theta_powers) + logterm)

    assert jnp.isclose(expected, get_inspiral_Freq(t, params))


def test_inspiral_amplitude():

    params = (100, 20, 0.9, -0.9)
    eta = 100 * 20 / 120**2

    t = -1000

    frequency = get_inspiral_Freq(t, params)
    x = frequency**(2 / 3)

    fac = 2 * eta * (16 * np.pi / 5)**0.5 * x
    logterm = pn_amplitude_6l_22(params) * jnp.log(16 * x) * x**3

    coeffs = jnp.array([
        func(params) for func in AMPLITUDE_FUNCS_22
    ])
    x_powers = x ** (jnp.arange(len(AMPLITUDE_FUNCS_22)) / 2)

    expected = fac * (jnp.sum(coeffs * x_powers) + logterm)

    assert jnp.isclose(expected, get_inspiral_Amp(t, params))


def test_inspiral_phase():

    params = (100, 20, 0.9, -0.9)
    eta = 100 * 20 / 120**2

    t = -1000

    thetabar = (-eta * t)**(-1 / 8)
    theta = thetabar * 5**0.125
    coeffs = jnp.array([func(params) for func in PHASING_FUNCS])
    pow = jnp.power

    expected = (
        - 168
        - 280*coeffs[2]*theta**2
        - 420*coeffs[3]*theta**3
        - 840*coeffs[4]*theta**4
        + 840*coeffs[5]*jnp.log(thetabar)*theta**5
        + 840*coeffs[6]*theta**6
        + 420*coeffs[7]*theta**7
        + 840*pn_phasing_6l(params)*(jnp.log(theta) - 1)*theta**6
    )/(84 * eta*theta**5)
    # expected = (
    #     - 168
    #     - 280*coeffs[2]*pow(5,0.25)*pow(thetabar,2)
    #     - 420*coeffs[3]*pow(5,0.375)*pow(thetabar,3)
    #     - 840*coeffs[4]*pow(5,0.5)*pow(thetabar,4)
    #     + 840*coeffs[5]*log(thetabar)*pow(5,0.625)*pow(thetabar,5)
    #     + 840*coeffs[6]*pow(5,0.75)*pow(thetabar,6)
    #     + 420*coeffs[7]*pow(5,0.875)*pow(thetabar,7)
    #     - 840*pn_phasing_6l(params)*pow(5,0.75)*pow(thetabar,6)
    #     + 840*pn_phasing_6l(params)*log(thetabar*pow(5,0.125))*pow(5,0.75)*pow(thetabar,6)
    # )/(84 * pow(5,0.625)*eta*pow(thetabar,5))

    ours = get_inspiral_Phi(t, params, 0.0)

    assert jnp.isclose(expected, ours)
