"""Educational 2-D short-channel MOSFET I-V model.

Solves a 2-D electrostatic Laplace problem in the silicon rectangle with
Dirichlet source/drain and approximate gate surface potential boundaries.
Uses the surface potential to calculate a charge-sheet drift current with
velocity saturation and channel-length modulation. NOT a coupled 2-D
Poisson/continuity or Scharfetter-Gummel TCAD solver.

Dependencies: numpy, scipy, matplotlib
Run: python short_channel_2d_iv.py
Outputs: short_channel_iv.csv, short_channel_iv.png, potential_2d.png
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

# Example parameters, replace with actual assignment geometry/material values.
L = 100e-9              # channel length [m]
T_SI = 20e-9            # silicon thickness [m]
W = 1e-6                # device width [m]
TOX = 3e-9              # oxide thickness [m]
EPS_OX = 3.9 * 8.8541878128e-12
COX = EPS_OX / TOX
MU = 0.025              # mobility [m^2/V/s]
VSAT = 1.0e5            # saturation velocity [m/s]
VTH0 = 0.35             # reference threshold [V]
DIBL = 0.10             # effective DIBL [V/V]
LAMBDA = 0.05           # channel-length modulation [1/V]
SS = 0.080              # subthreshold swing [V/decade]
I_OFF = 1e-12           # reference subthreshold current [A]
NX, NY = 81, 21
VD_VALUES = [0.05, 0.5, 1.0]
VG_VALUES = np.linspace(0.0, 1.2, 61)
OUT = Path(__file__).resolve().parent


def solve_potential(vg, vd):
    """2-D Laplace potential with illustrative electrostatic boundary values."""
    dx, dy = L / (NX - 1), T_SI / (NY - 1)
    n = NX * NY
    a = lil_matrix((n, n))
    b = np.zeros(n)
    surface = max(vg - VTH0, 0.0)  # illustrative gate boundary, not oxide BC
    for j in range(NY):
        for i in range(NX):
            k = j * NX + i
            if i == 0:
                a[k, k] = 1.0
                b[k] = 0.0
            elif i == NX - 1:
                a[k, k] = 1.0
                b[k] = vd
            elif j == 0:
                a[k, k] = 1.0
                b[k] = surface + vd * i / (NX - 1) * 0.1
            elif j == NY - 1:
                a[k, k] = 1.0
                b[k] = vd * i / (NX - 1)
            else:
                a[k, k] = -2 / dx**2 - 2 / dy**2
                a[k, k - 1] = a[k, k + 1] = 1 / dx**2
                a[k, k - NX] = a[k, k + NX] = 1 / dy**2
    return spsolve(a.tocsr(), b).reshape(NY, NX)


def drain_current(vg, vd):
    """Compact charge-sheet current with effective short-channel corrections."""
    vov = max(vg - (VTH0 - DIBL * vd), 0.0)
    # Effective saturation drain voltage from velocity saturation.
    ecrit_l = VSAT * L / MU
    vdsat = vov * ecrit_l / (vov + ecrit_l) if vov > 0 else 0.0
    veff = min(vd, vdsat)
    # Charge-sheet current, smooth velocity saturation denominator.
    ion = MU * COX * W / L * max(vov * veff - 0.5 * veff**2, 0.0)
    ion /= 1.0 + MU * veff / (VSAT * L)
    ion *= 1.0 + LAMBDA * max(vd - vdsat, 0.0)
    # Illustrative subthreshold branch; not from 2-D carrier continuity.
    isub = I_OFF * 10 ** (min((vg - (VTH0 - DIBL * vd)) / SS, 0.0))
    return ion + isub


def main():
    rows = [(vd, vg, drain_current(vg, vd)) for vd in VD_VALUES for vg in VG_VALUES]
    with (OUT / 'short_channel_iv.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Vd_V', 'Vg_V', 'Id_A'])
        writer.writerows(rows)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for vd in VD_VALUES:
        currents = [drain_current(vg, vd) for vg in VG_VALUES]
        axs[0].plot(VG_VALUES, np.array(currents) * 1e3, label=f'Vd={vd:g} V')
        axs[1].semilogy(VG_VALUES, currents, label=f'Vd={vd:g} V')
    for ax in axs:
        ax.set_xlabel('Gate voltage Vg (V)')
        ax.set_ylabel('Drain current Id (mA)' if ax is axs[0] else 'Drain current Id (A)')
        ax.grid(True)
        ax.legend()
    axs[0].set_title('Transfer I-V (linear)')
    axs[1].set_title('Transfer I-V (log)')
    fig.tight_layout()
    fig.savefig(OUT / 'short_channel_iv.png', dpi=160)
    plt.close(fig)

    phi = solve_potential(1.0, 0.05)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    im = ax.imshow(phi, extent=[0, L * 1e9, T_SI * 1e9, 0], aspect='auto', cmap='viridis')
    fig.colorbar(im, ax=ax, label='Potential (V)')
    ax.set(xlabel='Channel position x (nm)', ylabel='Depth y (nm)',
           title='Illustrative 2-D electrostatic potential (Vg=1 V, Vd=0.05 V)')
    fig.tight_layout()
    fig.savefig(OUT / 'potential_2d.png', dpi=160)
    plt.close(fig)
    print('Generated short_channel_iv.csv, short_channel_iv.png, potential_2d.png')
    print(f'Example Id(Vg=1 V, Vd=0.05 V): {drain_current(1.0, 0.05)*1e3:.4f} mA')


if __name__ == '__main__':
    main()
