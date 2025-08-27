from mpmath import mp, mpf, sqrt, exp
from scipy.optimize import root_scalar
from mpmath import mp, mpf, sqrt, exp, quad, pi, findroot
from scipy.optimize import root_scalar
# Set high precision
mp.dps = 1000

# Constants (mpf)
e = mpf('1.602176634e-19')
epsilon_0 = mpf('8.854187817e-12')
k_B = mpf('1.380649e-23')
hbar = mpf('1.054571817e-34')
NA = mpf('6.02214076e23')
m_D = mpf('2.014') * mpf('1.66053906660e-27')   # kg
m_T = mpf('3.016') * mpf('1.66053906660e-27')   # kg
R_gas = mpf('8.314462618')  # J/(mol·K)
Tc = mpf('647.096')         # K
Pc = mpf('22.064e6')        # Pa
omega = mpf('0.344')        # Acentric factor
V0 = mpf('50e6') * e # depth of nuclear potential well
R = mpf('1e-15')   # range of nuclear force

def T(z, Td=mpf('275.15'), T0=mpf('293.15'), z0=mpf('10'), Tvent=mpf('700.15'), zv=mpf('4000'), sigma=mpf('100')):
    spread = sigma ** 2
    exp_term = Tvent * exp(-((mpf(z) - zv) ** 2) / (2 * spread))
    T_1 = Td + (T0 - Td) * exp(-(mpf(z) / z0))
    return T_1 + exp_term

def p(z, B=mpf('6500'), n=mpf('1e5'), g=mpf('9.81'), rho_0=mpf('1027'), P0=mpf('1.01325e5')):
    term1 = (n - 1) / (n * B ** (1/n)) * rho_0 * g * mpf(z)
    term2 = (P0 + B) ** ((n - 1) / n)
    return (term1 + term2) ** (n / (n - 1))

def eos_residual_float(Vm_float, z_float):
    """
    EOS residual function that takes float inputs and returns float residual.
    Vm_float: molar volume in m^3/mol as float
    z_float: depth in meters as float
    """
    try:
        Vm = mp.mpf(Vm_float)
        z = mp.mpf(z_float)

        Tz = T(z)
        Pz = p(z)

        kappa = mpf('0.37464') + mpf('1.54226') * omega - mpf('0.26992') * omega**2
        Tr = Tz / Tc
        alpha = (1 + kappa * (1 - sqrt(Tr)))**2
        a = mpf('0.45724') * (R_gas**2 * Tc**2 / Pc) * alpha
        b = mpf('0.07780') * (R_gas * Tc / Pc)

        denom1 = Vm - b
        denom2 = Vm**2 + 2*b*Vm - b**2

        if denom1 <= 0 or denom2 <= 0 or Vm <= 0:
            return 1e20  # large penalty to avoid invalid region

        term1 = R_gas * Tz / denom1
        term2 = a / denom2

        residual = term1 - term2 - Pz
        return float(residual)
    except Exception:
        return 1e20  # On any error, return large residual

def V(r, dz, fusion_pair):
    r = mpf(r)
    if r <= 0:
        return mpf('1e50')
    if fusion_pair == 'DT':
        V_coulomb = (e**2) / (4 * pi * epsilon_0 * r) * exp(-r/dz)
    else:
        V_coulomb = (e**2) / (4 * pi * epsilon_0 * r) * exp(-r/dz)

    V_nuclear = -V0 * exp(-r / R)
    return V_coulomb + V_nuclear

def r0(E, z, fusion):
    dz = d(z, fusion)
    def func(r): return V(r, dz, fusion) - E
    try:
        return findroot(func, (mpf('1e-16'), mpf('1e-11')), solver='brentq')
    except Exception:
        return mpf('1e-15')


def r1(E, z, fusion):
    dz = d(z, fusion)
    r0_val = r0(E, z, fusion)
    start_guess = max(r0_val * 1.1, mpf('1e-12'))
    r_max = mpf('1e-10')

    def func(r):
        return V(r, dz, fusion) - E

    try:
        root = findroot(func, (start_guess, r_max), solver='brentq', verbose=False)
        return root
    except Exception:
        if func(r_max) < 0:
            return r_max
        else:
            return start_guess


def find_bracket(func, start=1e-6, factor=2.0, max_iter=100):
    """
    Robust bracket finder for root_scalar. Expands interval exponentially until sign change.
    func: function of single float argument
    start: initial guess
    factor: expansion multiplier
    max_iter: max expansion steps
    Returns (a, b) bracket
    """
    a = start
    fa = func(a)
    b = a * factor
    fb = func(b)

    iter_count = 0
    while fa * fb > 0 and iter_count < max_iter:
        a, fa = b, fb
        b *= factor
        fb = func(b)
        iter_count += 1

    if fa * fb > 0:
        raise ValueError("Failed to bracket root after expanding interval")

    return (a, b)

def n_of_z(z):
    """
    Returns number density of particles per m^3 at depth z.
    Uses root finding on EOS residual to find molar volume.
    """
    z_float = float(z)
    try:
        bracket = find_bracket(lambda Vm: eos_residual_float(Vm, z_float), start=1e-6)
        sol = root_scalar(lambda Vm: eos_residual_float(Vm, z_float), method='brentq', bracket=bracket, xtol=1e-12)
        if not sol.converged:
            raise RuntimeError(f"Root finding failed at depth {z}")
        Vm = mpf(sol.root)  # molar volume m^3/mol
        n_mol_per_m3 = mpf('1.0') / Vm
        n_particles_per_m3 = n_mol_per_m3 * NA
        return n_particles_per_m3
    except Exception as e:
        print(f"Warning: Could not solve EOS at depth {z} due to: {e}")
        return mpf('nan')
def d(z, fusion, f=mpf('1.5e-5')):

    # Set this flag to DEBYE if you want to use Debye screening length
    # otherwise atomic spacing will be used to calculate screening effect
    flag = ""
    flag = "DEBYE"
    n_atoms = n_of_z(z)
    tritium_conc = mpf('1e-18')
    n_tritium = n_atoms * tritium_conc
    n_deuterium = f * n_atoms * mpf('0.66667')
    n_total = n_tritium + n_deuterium

    if not flag == 'DEBYE':
        n_deuterium = f * n_atoms * mpf('0.66667')
        spacing = (mpf('1.0') / n_deuterium) ** (mpf('1') / 3)
        spacing = (1 / (f * mpf('0.66667') * n_total) ** (1/3))
    else:
        spacing = sqrt((epsilon_0 * k_B * T(z)) / (n_total * e**2))

    return spacing


def integrand(r, E, dz, mu, fusion):
    V_r = V(r, dz, fusion)
    diff = V_r - E
    return sqrt(2 * mu * diff) / hbar if diff > 0 else mpf(0)

def P_tunnel(E, z, fusion, mu):
    dz = d(z, fusion)
    r_start = r0(E, z, fusion)
    r_end = r1(E, z, fusion)
    if r_start >= r_end:
        return mpf(0)
    integral = quad(lambda r: integrand(r, E, dz, mu, fusion), [r_start, r_end])
    print(f"integral value: {integral}")
    return exp(-2 * integral)


# ----------------------------
# Run Model for DD and DT
# ----------------------------
def run_fusion_case(fusion_pair, depth):
    #depth = mpf(depth)
    print(f"Depth {depth}")
    T_val = T(depth)
    thermal_E = k_B * T_val

    if fusion_pair == 'DD':
        mu = m_D / 2
    elif fusion_pair == 'DT':
        mu = m_D * m_T / (m_D + m_T)

    P = P_tunnel(thermal_E, depth, fusion_pair, mu)
    r0_val = r0(thermal_E, depth, fusion_pair)
    r1_val = r1(thermal_E, depth, fusion_pair)

    print(f"\n=== Fusion Type: {fusion_pair} ===")
    print(f"Depth: {depth} m")
    print(f"Thermal Energy: {thermal_E} J")
    print(f"Tunneling Probability: {P}")
    print(f"Classical Turning Point r0: {r0_val} m")
    print(f"Classical Turning Point r1: {r1_val} m")
    print(f"Pressure: {p(depth)} Pa")
    print(f"Temperature: {T(depth)} K")

    return P

results = []
# Example usage:
if __name__ == "__main__":
    for depth in [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]:
        pp = run_fusion_case('DD', depth)
        results.append(pp)


display_results = []
for result in results:
  display_results.append(float(result))

display_results

import matplotlib.pyplot as plt

depths = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]  # depths in meters
probabilities = display_results

# Create plot
plt.figure(figsize=(12, 16))
plt.plot(probabilities, depths, marker='x', color='black')

# Reverse y-axis so depth increases downward
plt.gca().invert_yaxis()

# Labels and title
plt.xlabel("Probability")
plt.ylabel("Depth (m)")
plt.title("Probability vs Oceanic Depth (m)")

# Optional grid
plt.grid(True)

plt.show()
