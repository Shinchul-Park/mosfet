"""2D Poisson + Scharfetter-Gummel educational MOSFET solver.
Outputs IDVG, IDVD, surface potential, and fine-grid 2D potential.
Refactored HW17 v4 educational solver. Device geometry and numerical equations unchanged.
Not a calibrated TCAD model; convergence and current conservation require checking.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix,coo_matrix,diags
from scipy.sparse.linalg import spsolve
# ================================================================
# HW17 DEVICE DECK: edit this section for future simulations.
# Units: length nm, concentration cm^-3, mobility cm^2/(V s), V.
# ================================================================
# GRID
GRID = dict(length_x_nm=150., depth_z_nm=120., step_nm=5.,
            source_end_nm=50., drain_start_nm=100., junction_depth_nm=12.,
            oxide_thickness_nm=1.2)

# ELECTRODE: all four terminal potentials in volts.
# Gate and drain are offsets to SOLVE sweeps; source and body are fixed biases.
ELECTRODE = dict(gate_voltage_V=0.0, source_voltage_V=0.0,
                 drain_voltage_V=0.0, body_voltage_V=0.0,
                 gate_work_function_eV=4.03, silicon_affinity_eV=4.0727,
                 effective_gate_density_cm3=2.85665e19)

# PHYSICS
PHYSICS = dict(q_C=1.602176634e-19, thermal_voltage_V=0.025852,
               intrinsic_density_cm3=1.075e10, acceptor_cm3=1e18,
               donor_cm3=2e20, vacuum_permittivity_F_cm=8.8541878128e-14,
               silicon_epsilon_r=11.7, oxide_epsilon_r=3.9,
               electron_mobility_cm2_Vs=300., hole_mobility_cm2_Vs=100.)

# PLOT
PLOT = dict(idvg=True, idvd=True, surface_potential=True,
            potential_2d=True, dpi=180)

# MATH: nonlinear damping and convergence thresholds
MATH = dict(poisson_newton_iterations=40, equilibrium_iterations=90,
            poisson_step_limit_V=0.06, poisson_tolerance_V=2e-6,
            equilibrium_tolerance_V=1e-5, coupling_damping=0.3,
            coupled_tolerance_V=3e-4, minimum_coupled_iterations=6)

# SOLVE: gate/drain voltage sweeps relative to ELECTRODE offsets.
# Source and body voltages are absolute fixed terminal potentials.
SOLVE = dict(idvg_drain_V=[0.05, 0.10],
             idvg_gate_V=np.linspace(0., 1., 11),
             idvd_gate_V=[0.5, 0.8, 1.0],
             idvd_drain_V=np.linspace(0., 0.5, 11),
             quick_gate_V=[0., 0.5, 1.],
             quick_drain_V=[0., 0.05, 0.1],
             max_iterations=100)

# Derived constants: do not normally edit below this line.
q=PHYSICS['q_C'];vt=PHYSICS['thermal_voltage_V'];ni=PHYSICS['intrinsic_density_cm3']
na=PHYSICS['acceptor_cm3'];nd=PHYSICS['donor_cm3'];eps0=PHYSICS['vacuum_permittivity_F_cm']
esi=PHYSICS['silicon_epsilon_r']*eps0;eox=PHYSICS['oxide_epsilon_r']*eps0
mu_n=PHYSICS['electron_mobility_cm2_Vs'];mu_p=PHYSICS['hole_mobility_cm2_Vs']
phi_n=vt*np.arcsinh(nd/(2*ni));phi_p=-vt*np.arcsinh(na/(2*ni))

# Gate boundary and Bernoulli transport function
def bg(vg):
    return ELECTRODE['silicon_affinity_eV'] + vt * np.log(ELECTRODE['effective_gate_density_cm3'] / ni) - ELECTRODE['gate_work_function_eV'] + vg

def bern(x):
    x = np.asarray(x)
    o = np.empty_like(x)
    small = np.abs(x) < 0.0001
    pos = x > 50
    neg = x < -50
    o[small] = 1 - x[small] / 2 + x[small] ** 2 / 12 - x[small] ** 4 / 720
    o[pos] = x[pos] * np.exp(-x[pos]) / (1 - np.exp(-x[pos]))
    o[neg] = -x[neg] / (1 - np.exp(x[neg]))
    mid = ~(small | pos | neg)
    o[mid] = x[mid] / np.expm1(x[mid])
    return o


# Cell-centred finite-volume geometry and boundary conditions
class Grid:

    def __init__(self, step):
        self.step = step
        self.h = step * 1e-07
        self.nx = round(GRID['length_x_nm'] / step)
        self.nz = round(GRID['depth_z_nm'] / step)
        if abs(self.nx * step - GRID['length_x_nm']) > 1e-08 or abs(self.nz * step - GRID['depth_z_nm']) > 1e-08:
            raise ValueError('step must divide both domain dimensions')
        self.N = self.nx * self.nz
        self.x = (np.arange(self.nx) + 0.5) * step
        self.z = (np.arange(self.nz) + 0.5) * step
        xx, zz = np.meshgrid(self.x, self.z)
        self.dop = np.where(((xx < GRID['source_end_nm']) | (xx > GRID['drain_start_nm'])) & (zz < GRID['junction_depth_nm']), nd, -na).ravel()
        self.bound = np.zeros((self.nz, self.nx), bool)
        self.bound[:, 0] = self.z < GRID['junction_depth_nm']
        self.bound[:, -1] = self.z < GRID['junction_depth_nm']
        self.bound[-1, :] = True
        self.bound = np.where(self.bound.ravel())[0]
        self.gate = np.where((self.x >= GRID['source_end_nm']) & (self.x <= GRID['drain_start_nm']))[0]
        edges = []
        for j in range(self.nz):
            for i in range(self.nx):
                k = j * self.nx + i
                if i + 1 < self.nx:
                    edges.append((k, k + 1))
                if j + 1 < self.nz:
                    edges.append((k, k + self.nx))
        self.edges = np.array(edges)
        self.a, self.b = self.edges.T
        a = lil_matrix((self.N, self.N))
        c = esi / self.h ** 2
        for i, j in edges:
            a[i, i] += c
            a[j, j] += c
            a[i, j] -= c
            a[j, i] -= c
        self.lap = a.tocsr()
        self.gatec = eox / (GRID['oxide_thickness_nm'] * 1e-07 + self.h * eox / (2 * esi)) / self.h

    def fixed(self, vd):
        return np.array([phi_p + ELECTRODE['body_voltage_V'] if k // self.nx == self.nz - 1 else phi_n + (vd if k % self.nx == self.nx - 1 else ELECTRODE['source_voltage_V']) for k in self.bound])


# Scharfetter-Gummel carrier continuity
def cont(g, phi, electron=True):
    delta = np.clip((phi[g.b] - phi[g.a]) / vt, -120, 120)
    forward = bern(-delta if electron else delta)
    reverse = bern(delta if electron else -delta)
    f = forward
    r = reverse
    i = g.a
    j = g.b
    rows = np.concatenate((i, i, j, j))
    cols = np.concatenate((i, j, i, j))
    values = np.concatenate((f, -r, -f, r))
    a = coo_matrix((values, (rows, cols)), shape=(g.N, g.N)).tocsr().tolil()
    rhs = np.zeros(g.N)
    for k in g.bound:
        a.rows[k] = [int(k)]
        a.data[k] = [1.0]
        rhs[k] = (ni ** 2 / na if electron else na) if k // g.nx == g.nz - 1 else nd if electron else ni ** 2 / nd
    return np.maximum(spsolve(a.tocsr(), rhs), 1e-40)


# Nonlinear Poisson update
def pn(g, phi, nref, pref, vg, vd):
    a = g.lap.tolil()
    rhs = np.zeros(g.N)
    for k in g.gate:
        a[k, k] += g.gatec
        rhs[k] += g.gatec * bg(vg)
    a = a.tocsr()
    phi = phi.copy()
    phi[g.bound] = g.fixed(vd)
    ref = phi.copy()
    for _ in range(MATH['poisson_newton_iterations']):
        u = np.clip((phi - ref) / vt, -40, 40)
        n = nref * np.exp(u)
        p = pref * np.exp(-u)
        res = a @ phi - rhs - q * (g.dop + p - n)
        res[g.bound] = phi[g.bound] - g.fixed(vd)
        jac = (a + diags(q * (n + p) / vt)).tolil()
        for k in g.bound:
            jac.rows[k] = [int(k)]
            jac.data[k] = [1.0]
        change = np.clip(spsolve(jac.tocsr(), -res), -MATH['poisson_step_limit_V'], MATH['poisson_step_limit_V'])
        phi += change
        phi[g.bound] = g.fixed(vd)
        if np.max(np.abs(change)) < MATH['poisson_tolerance_V']:
            break
    u = np.clip((phi - ref) / vt, -40, 40)
    return (phi, nref * np.exp(u), pref * np.exp(-u))


# Equilibrium initialization
def equilibrium(g, vg):
    a = g.lap.tolil()
    rhs = np.zeros(g.N)
    for k in g.gate:
        a[k, k] += g.gatec
        rhs[k] += g.gatec * bg(vg)
    for k in g.bound:
        a.rows[k] = [int(k)]
        a.data[k] = [1.0]
    rhs[g.bound] = g.fixed(0)
    phi = spsolve(a.tocsr(), rhs)
    n = np.full(g.N, ni)
    p = np.full(g.N, ni)
    for _ in range(MATH['equilibrium_iterations']):
        new, n, p = pn(g, phi, n, p, vg, 0)
        err = np.max(np.abs(new - phi))
        phi = new
        if err < MATH['equilibrium_tolerance_V']:
            break
    return (phi, n, p)


# Coupled Gummel iteration
def solve(g, vg, vd, old=None, max_iter=100):
    phi, n, p = equilibrium(g, vg) if old is None else tuple((v.copy() for v in old))
    ok = False
    err = np.inf
    for it in range(1, max_iter + 1):
        nn = cont(g, phi, True)
        pp = cont(g, phi, False)
        new, nnew, pnew = pn(g, phi, nn, pp, vg, vd)
        err = np.max(np.abs(new - phi))
        d = MATH['coupling_damping']
        phi = (1 - d) * phi + d * new
        n = (1 - d) * n + d * nnew
        p = (1 - d) * p + d * pnew
        if not np.all(np.isfinite(phi)):
            break
        if err < MATH['coupled_tolerance_V'] and it >= MATH['minimum_coupled_iterations']:
            ok = True
            break
    return ((phi, cont(g, phi, True), cont(g, phi, False)), ok, it, err)


# Channel-cut current extraction
def currents(g, state):
    phi, n, p = state
    arr = []
    for i in range(round(GRID['source_end_nm'] / g.step), round(GRID['drain_start_nm'] / g.step) - 1):
        a = np.arange(g.nz) * g.nx + i
        b = a + 1
        delta = (phi[b] - phi[a]) / vt
        jn = q * mu_n * vt / g.h * (n[a] * bern(-delta) - n[b] * bern(delta))
        jp = q * mu_p * vt / g.h * (p[a] * bern(delta) - p[b] * bern(-delta))
        arr.append(np.sum(jn + jp) * g.h * 0.0001)
    arr = np.array(arr)
    return (np.mean(arr), np.ptp(arr) / max(abs(np.mean(arr)), 1e-30))


# Configuration validation
def validate_deck():
    if GRID['step_nm'] <= 0 or GRID['oxide_thickness_nm'] <= 0:
        raise ValueError('Grid step and oxide thickness must be positive')
    if not 0 < GRID['source_end_nm'] < GRID['drain_start_nm'] < GRID['length_x_nm']:
        raise ValueError('Source/gate/drain positions are inconsistent')
    if not 0 < GRID['junction_depth_nm'] < GRID['depth_z_nm']:
        raise ValueError('Junction depth must be within silicon')
    if not 0 < MATH['coupling_damping'] <= 1:
        raise ValueError('Coupling damping must be in (0, 1]')


# Bias sweeps, plots and CSV exports
def main():
    validate_deck()
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=float, default=GRID['step_nm'])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--max-iter', type=int, default=SOLVE['max_iterations'])
    args = ap.parse_args()
    g = Grid(args.step)
    out = Path(__file__).resolve().parent
    vgs = np.array(SOLVE['quick_gate_V']) if args.quick else np.asarray(SOLVE['idvg_gate_V'])
    vds = (np.array(SOLVE['quick_drain_V']) if args.quick else np.asarray(SOLVE['idvd_drain_V'])) + ELECTRODE['drain_voltage_V']
    vgs = vgs + ELECTRODE['gate_voltage_V']
    records = []
    outputs = []
    profiles = {}
    potential = None
    header = 'Vg_V,Vd_V,Id_A_per_um,converged,iterations,potential_step_V,current_spread'

    def checkpoint():
        if records:
            np.savetxt(out / 'HW17_refactored_IDVG.csv', records, delimiter=',', header=header, comments='')
        if outputs:
            np.savetxt(out / 'HW17_refactored_IDVD.csv', outputs, delimiter=',', header=header, comments='')
        if records and PLOT['idvg']:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for v in sorted(set((r[1] for r in records))):
                z = np.array([r for r in records if r[1] == v])
                ax.plot(z[:, 0], z[:, 2] * 1000000.0, 'o-', label=f'Vd={v:g} V')
            ax.set(xlabel='Vg (V)', ylabel='Id (uA/um)', title=f'IDVG - {args.step:g} nm grid')
            ax.grid(True)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / 'HW17_refactored_IDVG.png', dpi=PLOT['dpi'])
            plt.close(fig)
        if outputs and PLOT['idvd']:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for v in sorted(set((r[0] for r in outputs))):
                z = np.array([r for r in outputs if r[0] == v])
                ax.plot(z[:, 1], z[:, 2] * 1000000.0, 'o-', label=f'Vg={v:g} V')
            ax.set(xlabel='Vd (V)', ylabel='Id (uA/um)', title=f'IDVD - {args.step:g} nm grid')
            ax.grid(True)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / 'HW17_refactored_IDVD.png', dpi=PLOT['dpi'])
            plt.close(fig)
    for vd in np.asarray(SOLVE['idvg_drain_V']) + ELECTRODE['drain_voltage_V']:
        old = None
        for vg in vgs:
            state, ok, it, err = solve(g, float(vg), vd, old, args.max_iter)
            cur, spread = currents(g, state) if ok else (np.nan, np.nan)
            records.append([vg, vd, cur, int(ok), it, err, spread])
            checkpoint()
            print('IDVG', vg, vd, cur * 1000000.0, ok, flush=True)
            if ok:
                old = state
            if ok and abs(vg - (1 + ELECTRODE['gate_voltage_V'])) < 1e-09:
                profiles[vd] = state[0].reshape(g.nz, g.nx)[0].copy()
            if ok and abs(vg - (1 + ELECTRODE['gate_voltage_V'])) < 1e-09 and (abs(vd - (0.05 + ELECTRODE['drain_voltage_V'])) < 1e-09):
                potential = state[0].reshape(g.nz, g.nx)
    for vg in np.asarray(SOLVE['idvd_gate_V']) + ELECTRODE['gate_voltage_V']:
        old = None
        for vd in vds:
            if abs(vd - ELECTRODE['source_voltage_V']) < 1e-12 and abs(ELECTRODE['body_voltage_V'] - ELECTRODE['source_voltage_V']) < 1e-12:
                outputs.append([vg, vd, 0.0, 1, 0, 0.0, 0.0])
                checkpoint()
                print('IDVD', vg, vd, 0.0, True, '(zero-bias boundary)', flush=True)
                continue
            state, ok, it, err = solve(g, vg, float(vd), old, args.max_iter)
            cur, spread = currents(g, state) if ok else (np.nan, np.nan)
            outputs.append([vg, vd, cur, int(ok), it, err, spread])
            checkpoint()
            print('IDVD', vg, vd, cur * 1000000.0, ok, flush=True)
            if ok:
                old = state
    header = 'Vg_V,Vd_V,Id_A_per_um,converged,iterations,potential_step_V,current_spread'
    np.savetxt(out / 'HW17_refactored_IDVG.csv', records, delimiter=',', header=header, comments='')
    np.savetxt(out / 'HW17_refactored_IDVD.csv', outputs, delimiter=',', header=header, comments='')
    for name, data, group, xcol in [('IDVG', records, 1, 0), ('IDVD', outputs, 0, 1)]:
        if not PLOT[name.lower()]:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for v in sorted(set((r[group] for r in data))):
            z = np.array([r for r in data if r[group] == v])
            ax.plot(z[:, xcol], z[:, 2] * 1000000.0, 'o-', label=f"{('Vd' if group == 1 else 'Vg')}={v:g} V")
        ax.set(xlabel='Vg (V)' if group == 1 else 'Vd (V)', ylabel='Id (uA/um)', title=f'{name} - {args.step:g} nm grid')
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f'HW17_refactored_{name}.png', dpi=PLOT['dpi'])
        plt.close(fig)
    if profiles and PLOT['surface_potential']:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for vd, z in profiles.items():
            ax.plot(g.x, z, label=f'Vg={1 + ELECTRODE["gate_voltage_V"]:g} V, Vd={vd:g} V')
        ax.axvspan(GRID['source_end_nm'], GRID['drain_start_nm'], color='gray', alpha=0.12, label='Gate region')
        ax.set(xlabel='x (nm)', ylabel='Top silicon potential (V)', title=f'Surface potential (z={args.step / 2:g} nm)')
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / 'HW17_refactored_surface_potential.png', dpi=PLOT['dpi'])
        plt.close(fig)
    if potential is not None and PLOT['potential_2d']:
        fig, ax = plt.subplots(figsize=(9, 5))
        cs = ax.contourf(g.x, g.z, potential, levels=50, cmap='viridis')
        fig.colorbar(cs, ax=ax, label='Potential (V)')
        ax.set(xlabel='x (nm)', ylabel='z (nm)', title=f'2D potential at Vg={1 + ELECTRODE["gate_voltage_V"]:g} V, Vd={0.05 + ELECTRODE["drain_voltage_V"]:g} V ({args.step:g} nm mesh)')
        ax.invert_yaxis()
        ax.set_aspect('equal', adjustable='box')
        fig.tight_layout()
        fig.savefig(out / 'HW17_refactored_potential_2D.png', dpi=PLOT['dpi'])
        plt.close(fig)
        np.savetxt(out / 'HW17_refactored_potential_2D.csv', potential, delimiter=',')
if __name__ == '__main__':
    main()
