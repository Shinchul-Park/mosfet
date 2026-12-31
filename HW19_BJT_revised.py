"""HW19: 2D NPN BJT, self-consistent Poisson + drift-diffusion (Scharfetter-Gummel).
No recombination/generation. Run: python HW19_BJT.py
Units: cm, V, cm^-3, A/cm (2D currents per unit out-of-plane depth).
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, diags
from scipy.sparse.linalg import spsolve

@dataclass
class Settings:
    width_nm: float = 800.0
    depth_nm: float = 700.0
    nx: int = 40
    ny: int = 35
    emitter_x0_nm: float = 320.0
    emitter_x1_nm: float = 480.0
    emitter_depth_nm: float = 80.0
    base_depth_nm: float = 240.0
    ND_emitter: float = 1e18
    NA_base: float = 1e16
    ND_collector: float = 1e14
    ni: float = 1.075e10
    temperature_K: float = 300.0
    mu_n: float = 1000.0
    mu_p: float = 350.0
    VCE: float = 0.60
    VBE_values: tuple = (0.50, 0.55, 0.60, 0.65)
    max_gummel: int = 100
    tolerance_V: float = 2e-5
    damping: float = 0.35
    output_dir: str = 'HW19_revised_results'

S = Settings()  # EDIT NOTEBOOK RUN SETTINGS HERE
q, kb, eps0 = 1.602176634e-19, 1.380649e-23, 8.8541878128e-14
Vt = kb*S.temperature_K/q
EPS = 11.7*eps0
nx, ny = S.nx, S.ny
N = nx*ny
x = np.linspace(0, S.width_nm*1e-7, nx)
y = np.linspace(0, S.depth_nm*1e-7, ny)
dx, dy = x[1]-x[0], y[1]-y[0]
X,Y = np.meshgrid(x,y)
# Vertical NPN: emitter top center; base top sides; collector bottom.
ND = np.full((ny,nx), S.ND_collector)
NA = np.zeros((ny,nx))
NA[Y < S.base_depth_nm*1e-7] = S.NA_base
base_contact = (Y < 40e-7) & (((X>=60e-7)&(X<=240e-7)) | ((X>=560e-7)&(X<=740e-7)))
NA[base_contact] = 1e16
emitter = (Y < S.emitter_depth_nm*1e-7) & (X >= S.emitter_x0_nm*1e-7) & (X <= S.emitter_x1_nm*1e-7)
ND[emitter], NA[emitter] = S.ND_emitter, 0.0
C = ND-NA
# Ohmic contact masks. Top: center emitter, left/right base; bottom collector.
contact = np.zeros((ny,nx), dtype=bool)
contact[0,:] = False
contact[-1,:] = True
is_em = (x >= S.emitter_x0_nm*1e-7) & (x <= S.emitter_x1_nm*1e-7)
contact_type = np.full((ny,nx), -1, dtype=int)
is_base = ((x>=60e-7)&(x<=240e-7)) | ((x>=560e-7)&(x<=740e-7))
contact_type[0,is_base] = 1  # base
contact_type[0,is_em] = 0   # emitter
contact[0,is_em|is_base] = True
contact_type[-1,:] = 2     # collector
fixed = contact.ravel()
free = ~fixed

def bernoulli(z):
    z = np.clip(z, -80, 80)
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
    bias = np.choose(contact_type.clip(0), [0.0,vbe,vce])
    dop = C
    n0 = (dop + np.sqrt(dop*dop+4*S.ni**2))/2
    p0 = S.ni**2/n0
    psi0 = Vt*np.log(n0/S.ni) + bias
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
    coeff=(S.mu_n if carrier=='n' else S.mu_p)*Vt*area/h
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
    out=psi.copy();out[free]+=np.clip(step,-0.1,0.1)*S.damping
    out[fixed]=psibc[fixed]
    return out,float(np.max(np.abs(out-psi)))

def solve(vbe,vce,initial=None):
    psibc,nbc,pbc=contact_values(vbe,vce)
    psi=psibc.copy() if initial is None else initial.copy()
    psi[fixed]=psibc[fixed]
    # equilibrium density guess
    n=np.maximum(C.ravel(),S.ni**2/np.maximum(-C.ravel(),1))
    p=S.ni**2/np.maximum(n,1)
    for iteration in range(S.max_gummel):
        n=continuity(psi,nbc,'n')
        p=continuity(psi,pbc,'p')
        psi,change=poisson(psi,n,p,psibc)
        if change<S.tolerance_V: break
    else:
        print(f'WARNING: VBE={vbe:.3f}: Gummel iteration not converged ({change:.2e} V)')
    n=continuity(psi,nbc,'n');p=continuity(psi,pbc,'p')
    return psi,n,p,iteration+1,change

def terminal_currents(psi,n,p):
    # Charge current a->b, electron and hole Scharfetter-Gummel fluxes.
    delta=(psi[b]-psi[a])/Vt
    jn=q*S.mu_n*Vt/h*(n[a]*bernoulli(-delta)-n[b]*bernoulli(delta))
    jp=q*S.mu_p*Vt/h*(p[a]*bernoulli(delta)-p[b]*bernoulli(-delta))
    flux=(jn+jp)*area
    currents=np.zeros(3)
    for k,(ia,ib) in enumerate(zip(a,b)):
        ta=contact_type.ravel()[ia];tb=contact_type.ravel()[ib]
        if ta>=0 and tb<0: currents[ta]+=flux[k]
        if tb>=0 and ta<0: currents[tb]-=flux[k]
    return currents  # signed currents INTO semiconductor, A/cm

def main():
    out=Path(S.output_dir);out.mkdir(exist_ok=True)
    print('HW19 2D NPN, R=G=0, currents in A/cm')
    results=[];initial=None
    for vbe in S.VBE_values:
        psi,n,p,it,err=solve(vbe,S.VCE,initial)
        initial=psi.copy()
        I=terminal_currents(psi,n,p)
        results.append((vbe,*I,it,err))
        print(f'VBE={vbe:.3f} V | IE={I[0]:.4e} IB={I[1]:.4e} IC={I[2]:.4e} | iter={it}, dpsi={err:.2e}')
    data=np.array(results)
    np.savetxt(out/'terminal_currents.csv',data,delimiter=',',header='VBE_V,IE_A_per_cm,IB_A_per_cm,IC_A_per_cm,iterations,delta_psi_V',comments='')
    plt.figure(figsize=(9,5))
    plt.pcolormesh(X*1e7,Y*1e7,psi.reshape(ny,nx),shading='auto',cmap='viridis')
    plt.gca().invert_yaxis();plt.colorbar(label='Electrostatic potential (V)')
    plt.xlabel('x (nm)');plt.ylabel('z (nm)')
    plt.title(f'2D potential with electrodes at VBE={S.VBE_values[-1]:.2f} V, VCE={S.VCE:.2f} V')
    from matplotlib.patches import Rectangle
    ax=plt.gca()
    for left,right,name,color in [(320,480,'E','#e53935'),(60,240,'B','#ff9800'),(560,740,'B','#ff9800')]:
        ax.add_patch(Rectangle((left,-24),right-left,24,facecolor=color,edgecolor='black',clip_on=False,zorder=5))
        ax.text((left+right)/2,-12,name,ha='center',va='center',color='white',weight='bold',clip_on=False,zorder=6)
    ax.add_patch(Rectangle((0,700),800,22,facecolor='#1976d2',edgecolor='black',clip_on=False,zorder=5))
    ax.text(400,711,'C',ha='center',va='center',color='white',weight='bold',clip_on=False,zorder=6)
    ax.set_ylim(730,-35)
    plt.tight_layout();plt.savefig(out/'potential_2d.png',dpi=180);plt.close()
    plt.figure(figsize=(8,5))
    plt.semilogy(data[:,0],np.maximum(np.abs(data[:,3]),1e-30),'o-',label='Collector current |IC|')
    plt.semilogy(data[:,0],np.maximum(np.abs(data[:,2]),1e-30),'s-',label='Base current |IB|')
    plt.xlabel('Base-emitter voltage VBE (V)');plt.ylabel('Current magnitude (A/cm)')
    plt.title('2D NPN BJT - Gummel plot (VCE fixed)')
    plt.grid(True,which='both',alpha=.3);plt.legend();plt.tight_layout()
    plt.savefig(out/'gummel_plot.png',dpi=180);plt.close()
    print('Current balance max |IE+IB+IC|:', np.max(np.abs(data[:,1]+data[:,2]+data[:,3])))
    print('Saved to',out.resolve())

if __name__=='__main__': main()
