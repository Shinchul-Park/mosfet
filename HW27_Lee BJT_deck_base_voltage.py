"""HW19: 2D NPN BJT, self-consistent Poisson + drift-diffusion (Scharfetter-Gummel).
No recombination/generation. Run: python HW19_BJT_deck.py
Units: cm, V, cm^-3, A/cm (2D currents per unit out-of-plane depth).
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, diags
from scipy.sparse.linalg import spsolve

# ==============================================================
# HW19 2D NPN BJT INPUT DECK (edit these six sections only)
# Geometry: nm; doping: cm^-3; mobility: cm^2/(V s)
# ==============================================================
# GRID: BJT uses emitter/base/collector, not MOSFET S/D/G.
GRID = dict(width_nm=800.0, depth_nm=700.0, nx=40, ny=35,
            emitter_x0_nm=320.0, emitter_x1_nm=480.0,
            emitter_depth_nm=80.0, base_depth_nm=240.0,
            base_left_x0_nm=60.0, base_left_x1_nm=240.0,
            base_right_x0_nm=560.0, base_right_x1_nm=740.0,
            base_contact_depth_nm=40.0)

# ELECTRODE: absolute reference voltages (V); ideal ohmic contacts.
# base_voltage_V is the starting base bias offset. SOLVE adds VBE to it.
ELECTRODE = dict(emitter_voltage_V=0.0, base_voltage_V=0.0,
                 collector_voltage_V=0.60)

# PHYSICS: no recombination/generation; constant mobility.
PHYSICS = dict(ND_emitter_cm3=1e18, NA_base_cm3=1e16,
               ND_collector_cm3=1e14, NA_base_contact_cm3=1e16,
               ni_cm3=1.075e10, temperature_K=300.0,
               mu_n_cm2_Vs=1000.0, mu_p_cm2_Vs=350.0,
               silicon_relative_permittivity=11.7,
               q_C=1.602176634e-19, kb_J_K=1.380649e-23,
               eps0_F_cm=8.8541878128e-14)

# PLOT: BJT outputs Gummel plot (IC, IB vs VBE) and 2D potential.
PLOT = dict(gummel=True, potential_2d=True, dpi=180,
            output_dir='HW19_BJT_deck_results')

# MATH: Gummel numerical convergence controls.
MATH = dict(max_gummel=100, tolerance_V=2e-5,
            damping=0.35, poisson_step_limit_V=0.1,
            bernoulli_clip=80.0)

# SOLVE: applied base-emitter voltage sweep relative to the base offset.
# Absolute base voltage = emitter_voltage_V + base_voltage_V + VBE.
SOLVE = dict(sweep_electrode='base',
             VBE_values=(0.50, 0.55, 0.60, 0.65))


def validate_deck():
    if GRID['nx'] < 3 or GRID['ny'] < 3:
        raise ValueError('nx and ny must be at least 3')
    if not (0 < GRID['emitter_x0_nm'] < GRID['emitter_x1_nm'] < GRID['width_nm']):
        raise ValueError('Emitter geometry outside device')
    if not (0 < GRID['emitter_depth_nm'] < GRID['base_depth_nm'] < GRID['depth_nm']):
        raise ValueError('Vertical junction geometry invalid')
    if not (0 < MATH['damping'] <= 1 and MATH['max_gummel'] > 0):
        raise ValueError('Invalid numerical damping or iteration count')
    if PHYSICS['ni_cm3'] <= 0 or min(PHYSICS[k] for k in
        ('ND_emitter_cm3', 'NA_base_cm3', 'ND_collector_cm3')) <= 0:
        raise ValueError('Carrier concentrations must be positive')
    if SOLVE['sweep_electrode'] != 'base':
        raise ValueError('This HW19 solver supports base-voltage sweeps only')
    if not SOLVE['VBE_values']:
        raise ValueError('VBE sweep cannot be empty')


validate_deck()
q, kb, eps0 = PHYSICS['q_C'], PHYSICS['kb_J_K'], PHYSICS['eps0_F_cm']
Vt = kb*PHYSICS['temperature_K']/q
EPS = PHYSICS['silicon_relative_permittivity']*eps0
nx, ny = GRID['nx'], GRID['ny']
N = nx*ny
x = np.linspace(0, GRID['width_nm']*1e-7, nx)
y = np.linspace(0, GRID['depth_nm']*1e-7, ny)
dx, dy = x[1]-x[0], y[1]-y[0]
X,Y = np.meshgrid(x,y)
# Vertical NPN: emitter top center; base top sides; collector bottom.
ND = np.full((ny,nx), PHYSICS['ND_collector_cm3'])
NA = np.zeros((ny,nx))
NA[Y < GRID['base_depth_nm']*1e-7] = PHYSICS['NA_base_cm3']
base_contact = (Y < GRID['base_contact_depth_nm']*1e-7) & (((X>=GRID['base_left_x0_nm']*1e-7)&(X<=GRID['base_left_x1_nm']*1e-7)) | ((X>=GRID['base_right_x0_nm']*1e-7)&(X<=GRID['base_right_x1_nm']*1e-7)))
NA[base_contact] = PHYSICS['NA_base_contact_cm3']
emitter = (Y < GRID['emitter_depth_nm']*1e-7) & (X >= GRID['emitter_x0_nm']*1e-7) & (X <= GRID['emitter_x1_nm']*1e-7)
ND[emitter], NA[emitter] = PHYSICS['ND_emitter_cm3'], 0.0
C = ND-NA
# Ohmic contact masks. Top: center emitter, left/right base; bottom collector.
contact = np.zeros((ny,nx), dtype=bool)
contact[0,:] = False
contact[-1,:] = True
is_em = (x >= GRID['emitter_x0_nm']*1e-7) & (x <= GRID['emitter_x1_nm']*1e-7)
contact_type = np.full((ny,nx), -1, dtype=int)
is_base = ((x>=GRID['base_left_x0_nm']*1e-7)&(x<=GRID['base_left_x1_nm']*1e-7)) | ((x>=GRID['base_right_x0_nm']*1e-7)&(x<=GRID['base_right_x1_nm']*1e-7))
contact_type[0,is_base] = 1  # base
contact_type[0,is_em] = 0   # emitter
contact[0,is_em|is_base] = True
contact_type[-1,:] = 2     # collector
fixed = contact.ravel()
free = ~fixed

def bernoulli(z):
    z = np.clip(z, -MATH['bernoulli_clip'], MATH['bernoulli_clip'])
    return np.where(np.abs(z)<1e-3, 1-z/2+z*z/12-z**4/720, z/np.expm1(np.where(np.abs(z)<1e-3, 1, z)))

# Nearest-neighbor edges; each edge oriented from a to b.
a,b,h,area = [],[],[],[]
for j in range(ny):
    for i in range(nx):
        k=j*nx+i
        if i+1<nx: a.append(k);b.append(k+1);h.append(dx);area.append(dy)
        if j+1<ny: a.append(k);b.append(k+nx);h.append(dy);area.append(dx)
a,b,h,area = map(np.asarray,(a,b,h,area))
# Face area / cell area for finite-volume residuals.
cell_area = dx*dy

def contact_values(vbe,vce):
    # vbe is the sweep VBE; base_voltage_V is an additional base offset.
    vb = ELECTRODE['emitter_voltage_V'] + ELECTRODE['base_voltage_V'] + vbe
    bias = np.choose(contact_type.clip(0), [ELECTRODE['emitter_voltage_V'], vb, vce])
    dop = C
    n0 = (dop + np.sqrt(dop*dop+4*PHYSICS['ni_cm3']**2))/2
    p0 = PHYSICS['ni_cm3']**2/n0
    psi0 = Vt*np.log(n0/PHYSICS['ni_cm3']) + bias
    nbc = n0  # ideal ohmic contacts: majority carrier density set by doping
    pbc = p0
    return psi0.ravel(), nbc.ravel(), pbc.ravel()

def edge_matrix(plus,minus):
    """Flux a->b = plus*u[a] - minus*u[b]; conservative row assembly."""
    M=lil_matrix((N,N))
    for k in range(len(a)):
        ia,ib=a[k],b[k]; p,m=plus[k],minus[k]
        M[ia,ia]+=p;M[ia,ib]-=m
        M[ib,ia]-=p;M[ib,ib]+=m
    return M.tocsr()

def continuity(psi,bc,carrier):
    delta=(psi[b]-psi[a])/Vt
    coeff=(PHYSICS['mu_n_cm2_Vs'] if carrier=='n' else PHYSICS['mu_p_cm2_Vs'])*Vt*area/h
    if carrier=='n':
        plus=coeff*bernoulli(-delta);minus=coeff*bernoulli(delta)
    else:
        plus=coeff*bernoulli(delta);minus=coeff*bernoulli(-delta)
    M=edge_matrix(plus,minus)
    u=np.empty(N);u[fixed]=bc[fixed]
    u[free]=spsolve(M[free,:][:,free],-M[free,:][:,fixed]@u[fixed])
    return np.maximum(u,1e-15)

# Laplacian stiffness matrix (positive diagonal), homogeneous insulating side boundaries.
K=edge_matrix(EPS*area/h,EPS*area/h)

def poisson(psi,n,p,psibc):
    # -div(eps grad psi) = q*(p-n+C); fixed-carrier Newton correction.
    rhs=q*(p-n+C.ravel())*cell_area
    residual=K@psi-rhs
    residual[fixed]=psi[fixed]-psibc[fixed]
    # Gummel nonlinear charge response with Boltzmann linearization.
    diag=q*(n+p)*cell_area/Vt
    J=K+diags(diag)
    step=spsolve(J[free,:][:,free],-residual[free])
    out=psi.copy();out[free]+=np.clip(step,-MATH['poisson_step_limit_V'],MATH['poisson_step_limit_V'])*MATH['damping']
    out[fixed]=psibc[fixed]
    return out,float(np.max(np.abs(out-psi)))

def solve(vbe,vce,initial=None):
    psibc,nbc,pbc=contact_values(vbe,vce)
    psi=psibc.copy() if initial is None else initial.copy()
    psi[fixed]=psibc[fixed]
    # equilibrium density guess
    n=np.maximum(C.ravel(),PHYSICS['ni_cm3']**2/np.maximum(-C.ravel(),1))
    p=PHYSICS['ni_cm3']**2/np.maximum(n,1)
    for iteration in range(MATH['max_gummel']):
        n=continuity(psi,nbc,'n')
        p=continuity(psi,pbc,'p')
        psi,change=poisson(psi,n,p,psibc)
        if change<MATH['tolerance_V']: break
    else:
        print(f'WARNING: VBE={vbe:.3f}: Gummel iteration not converged ({change:.2e} V)')
    n=continuity(psi,nbc,'n');p=continuity(psi,pbc,'p')
    return psi,n,p,iteration+1,change

def terminal_currents(psi,n,p):
    # Charge current a->b, electron and hole Scharfetter-Gummel fluxes.
    delta=(psi[b]-psi[a])/Vt
    jn=q*PHYSICS['mu_n_cm2_Vs']*Vt/h*(n[a]*bernoulli(-delta)-n[b]*bernoulli(delta))
    jp=q*PHYSICS['mu_p_cm2_Vs']*Vt/h*(p[a]*bernoulli(delta)-p[b]*bernoulli(-delta))
    flux=(jn+jp)*area
    currents=np.zeros(3)
    for k,(ia,ib) in enumerate(zip(a,b)):
        ta=contact_type.ravel()[ia];tb=contact_type.ravel()[ib]
        if ta>=0 and tb<0: currents[ta]+=flux[k]
        if tb>=0 and ta<0: currents[tb]-=flux[k]
    return currents  # signed currents INTO semiconductor, A/cm

def plot_potential(out, psi, vbe):
    plt.figure(figsize=(9,5))
    plt.pcolormesh(X*1e7,Y*1e7,psi.reshape(ny,nx),shading='auto',cmap='viridis')
    plt.gca().invert_yaxis();plt.colorbar(label='Electrostatic potential (V)')
    plt.xlabel('x (nm)');plt.ylabel('z (nm)')
    plt.title(f'2D potential at VBE={vbe + ELECTRODE["base_voltage_V"]:.2f} V, VCE={ELECTRODE["collector_voltage_V"] - ELECTRODE["emitter_voltage_V"]:.2f} V')
    from matplotlib.patches import Rectangle
    ax=plt.gca()
    for left,right,name,color in [(GRID['emitter_x0_nm'],GRID['emitter_x1_nm'],'E','#e53935'),(GRID['base_left_x0_nm'],GRID['base_left_x1_nm'],'B','#ff9800'),(GRID['base_right_x0_nm'],GRID['base_right_x1_nm'],'B','#ff9800')]:
        ax.add_patch(Rectangle((left,-24),right-left,24,facecolor=color,edgecolor='black',clip_on=False,zorder=5))
        ax.text((left+right)/2,-12,name,ha='center',va='center',color='white',weight='bold',clip_on=False,zorder=6)
    ax.add_patch(Rectangle((0,GRID['depth_nm']),GRID['width_nm'],22,facecolor='#1976d2',edgecolor='black',clip_on=False,zorder=5))
    ax.text(GRID['width_nm']/2,GRID['depth_nm']+11,'C',ha='center',va='center',color='white',weight='bold',clip_on=False,zorder=6)
    ax.set_ylim(GRID['depth_nm']+30,-35)
    plt.tight_layout();plt.savefig(out/'potential_2d.png',dpi=PLOT['dpi']);plt.close()


def plot_gummel(out, data):
    plt.figure(figsize=(8,5))
    plt.semilogy(data[:,0],np.maximum(np.abs(data[:,3]),1e-30),'o-',label='Collector current |IC|')
    plt.semilogy(data[:,0],np.maximum(np.abs(data[:,2]),1e-30),'s-',label='Base current |IB|')
    plt.xlabel('Base-emitter voltage VBE (V)');plt.ylabel('Current magnitude (A/cm)')
    plt.title('2D NPN BJT - Gummel plot (VCE fixed)')
    plt.grid(True,which='both',alpha=.3);plt.legend();plt.tight_layout()
    plt.savefig(out/'gummel_plot.png',dpi=PLOT['dpi']);plt.close()


def main():
    """Run the unchanged HW19 BJT bias sweep and export results."""
    out=Path(PLOT['output_dir']);out.mkdir(exist_ok=True)
    print('HW19 2D NPN, R=G=0, currents in A/cm')
    print('Base offset (V):', ELECTRODE['base_voltage_V'])
    results=[];initial=None
    for vbe in SOLVE['VBE_values']:
        psi,n,p,it,err=solve(vbe,ELECTRODE['collector_voltage_V'],initial)
        initial=psi.copy()
        I=terminal_currents(psi,n,p)
        results.append((vbe,*I,it,err))
        print(f'VBE={vbe:.3f} V | IE={I[0]:.4e} IB={I[1]:.4e} IC={I[2]:.4e} | iter={it}, dpsi={err:.2e}')
    data=np.array(results)
    np.savetxt(out/'terminal_currents.csv',data,delimiter=',',header='VBE_V,IE_A_per_cm,IB_A_per_cm,IC_A_per_cm,iterations,delta_psi_V',comments='')
    if PLOT['potential_2d']:
        plot_potential(out, psi, SOLVE['VBE_values'][-1])
    if PLOT['gummel']:
        plot_gummel(out, data)
    print('Current balance max |IE+IB+IC|:', np.max(np.abs(data[:,1]+data[:,2]+data[:,3])))
    print('Saved to',out.resolve())

if __name__=='__main__': main()
