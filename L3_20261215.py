"""Surface potential versus gate voltage for a p-type Si MOS capacitor.
Run: python phi_s_vs_vg.py
Requires: numpy, matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt

phi_m = 4.3
chi = 4.05
N_a = 1.5e18  # cm^-3
T_ox = 1.2e-7  # cm
Temp = 300.0  # K
q = 1.602192e-19
n_int = 1.075e10  # cm^-3
k_b = 1.38065e-23
epsilon0 = 8.854e-14  # F/cm
epsilon_SiO2 = 3.9 * epsilon0
epsilon_Si = 11.8 * epsilon0
C_ox = epsilon_SiO2 / T_ox
E_g = 2 * 0.561
V_t = k_b * Temp / q
phi_f = V_t * np.log(N_a / n_int)
V_fb = phi_m - chi - E_g / 2 - phi_f

print(C_ox, V_t, phi_f, V_fb)

def solve_surface_potential(v_gate, initial=0.5, tolerance=1e-10, max_iterations=100):
    """Solve Vg = Vfb + phi_s - Qs/Cox in depletion/inversion (phi_s > 0)."""
    phi_s = initial
    for _ in range(max_iterations):
        u = phi_s / V_t
        F = ((N_a / n_int) * (np.exp(-u) + u - 1) + (n_int / N_a) * (np.exp(u) - u - 1))
        G = ((N_a / n_int) * (1 - np.exp(-u)) + (n_int / N_a) * (np.exp(u) - 1))
        if F <= 0:
            raise ValueError('Nonpositive charge expression; check the bias range.')
        root = np.sqrt(2 * epsilon_Si * k_b * Temp * n_int * F)
        Q_s = -root
        dQdphis = -(q * epsilon_Si * n_int / root) * G
        f = -Q_s / C_ox + phi_s - v_gate + V_fb
        dfdphis = 1 - dQdphis / C_ox
        delta = -f / dfdphis
        phi_s += delta
        if abs(delta) < tolerance:
            return phi_s
    raise RuntimeError(f'No convergence at Vg={v_gate:.4f} V')


def main():
    vg = np.arange(0.0, 1.001, 0.1)
    phi_s = np.array([solve_surface_potential(v) for v in vg])
    print(f'Flatband voltage = {V_fb:.6f} V')
    print(f'phi_s at Vg=0 V = {phi_s[0]:.6f} V')
    print(f'phi_s at Vg=1 V = {phi_s[-1]:.6f} V')
    np.savetxt('phi_s_vs_vg.csv', np.column_stack((vg, phi_s)), delimiter=',', header='Vg_V,phi_s_V', comments='')
    plt.figure(figsize=(9, 6))
    plt.plot(vg, phi_s, "o--", linewidth=2)
    plt.xlabel('Gate Voltage Vg (V)')
    plt.ylabel('Surface Potential phi_s (V)')
    plt.title('Surface Potential vs Gate Voltage')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('phi_s_vs_vg.png', dpi=200)
    #plt.show()


if __name__ == '__main__':
    main()
    #plt.show()
    
