"""2-D electrostatic gate-bottom + sidewall capacitance reconstruction.
Based on HW13_김규빈.pptx. Units: cm internally; plots: nm, F/cm^2.
Laplace with uniform oxide permittivity (as in the reference slides).
Gate is x <= 0, z >= Tox; bottom and vertical sidewall held at 1 V.
The interface z=0 is 0 V; outer boundaries are zero normal flux.
This is a 2-D cross-section, not a full 3-D device model.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

OUT = Path(__file__).resolve().parent
EPS0 = 8.854e-14  # F/cm
EPS_OX = 3.9 * EPS0
NM = 1e-7         # cm
V_GATE, V_INTERFACE = 1.0, 0.0
DX_NM = 0.05
X_LEFT_NM, X_RIGHT_NM = -10.0, 20.0
TOX_SWEEP_NM = (1.0, 2.0, 3.0)
TGATE_SWEEP_NM = (0.8, 1.2, 1.6)


def solve_laplace(tox_nm, tgate_nm, h_nm=DX_NM):
    """Solve div(epsilon grad(phi))=0 on the oxide / gate-edge domain."""
    if tox_nm <= 0 or tgate_nm <= 0 or h_nm <= 0:
        raise ValueError('All thicknesses and grid spacing must be positive')
    nx = int(round((X_RIGHT_NM-X_LEFT_NM)/h_nm))+1
    n_ox = int(round(tox_nm/h_nm))
    n_gate = int(round(tgate_nm/h_nm))
    nz = n_ox+n_gate+1
    x = np.linspace(X_LEFT_NM,X_RIGHT_NM,nx)
    z = np.arange(nz)*h_nm
    edge = int(round(-X_LEFT_NM/h_nm))

    # Gate metal occupies x<=0 and z>=Tox. It is not part of the PDE domain.
    active = np.ones((nz,nx),dtype=bool)
    active[n_ox+1:, :edge] = False
    fixed = np.zeros_like(active)
    boundary = np.zeros_like(active,dtype=float)
    fixed[0,:] = True
    boundary[0,:] = V_INTERFACE
    # Metal bottom and sidewall are 1V. Include the metal-edge node.
    fixed[n_ox,:edge+1] = True
    boundary[n_ox,:edge+1] = V_GATE
    fixed[n_ox+1:,edge] = True
    boundary[n_ox+1:,edge] = V_GATE

    ids = np.full((nz,nx),-1,dtype=int)
    ids[active] = np.arange(active.sum())
    rr=[]; cc=[]; vv=[]
    for iz,ix in np.argwhere(active):
        row=ids[iz,ix]
        if fixed[iz,ix]:
            rr.append(row);cc.append(row);vv.append(1.0)
            continue
        # Finite-volume Laplace: omit missing neighbor = Neumann zero flux.
        diag=0.0
        for dz,dx in ((-1,0),(1,0),(0,-1),(0,1)):
            zz,xx=iz+dz,ix+dx
            if 0<=zz<nz and 0<=xx<nx and active[zz,xx]:
                diag+=1.0
                rr.append(row);cc.append(ids[zz,xx]);vv.append(-1.0)
        rr.append(row);cc.append(row);vv.append(diag)
    A=coo_matrix((vv,(rr,cc)),shape=(active.sum(),active.sum())).tocsr()
    rhs=np.zeros(active.sum())
    rhs[ids[fixed]]=boundary[fixed]
    solution=spsolve(A,rhs)
    phi=np.full((nz,nx),np.nan)
    phi[active]=solution
    # 2nd-order forward derivative at the semiconductor interface.
    # E_z=-dphi/dz; phi=0 at z=0. Use |E_z| for C density.
    ez=-( -3*phi[0,:]+4*phi[1,:]-phi[2,:])/(2*h_nm*NM)
    cap=EPS_OX*np.abs(ez)/(V_GATE-V_INTERFACE)
    return x,z,phi,ez,cap


def main():
    records=[]
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for tox in TOX_SWEEP_NM:
        x,z,phi,ez,cap=solve_laplace(tox,1.2)
        axs[0].plot(x,cap,label=f'Tox = {tox:g} nm')
        records.extend(("Tox",tox,1.2,xx,cc) for xx,cc in zip(x,cap))
        center=np.argmin(abs(x+5))
        theory=EPS_OX/(tox*NM)
        print(f'Tox={tox:g} nm, Tgate=1.2 nm: C(-5 nm)={cap[center]:.5e} F/cm2; parallel plate={theory:.5e}')
    for tgate in TGATE_SWEEP_NM:
        x,z,phi,ez,cap=solve_laplace(1.0,tgate)
        axs[1].plot(x,cap,label=f'Tgate = {tgate:g} nm')
        records.extend(("Tgate",1.0,tgate,xx,cc) for xx,cc in zip(x,cap))
    for ax,title in zip(axs,['Tox sweep (Tgate = 1.2 nm)','Tgate sweep (Tox = 1 nm)']):
        ax.axvline(0,color='gray',ls=':',lw=1)
        ax.set(xlabel='x (nm)',ylabel='Capacitance density (F/cm²)',title=title,xlim=(X_LEFT_NM,X_RIGHT_NM))
        ax.grid(True,alpha=.3);ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'HW13_sidewall_capacitance_sweeps.png',dpi=180)
    plt.close(fig)

    x,z,phi,ez,cap=solve_laplace(1.0,1.2)
    fig,ax=plt.subplots(figsize=(8,4.6))
    m=ax.pcolormesh(x,z,phi,shading='auto',cmap='viridis',vmin=0,vmax=1)
    ax.set(xlabel='x (nm)',ylabel='z (nm)',title='2D potential: Tox=1 nm, Tgate=1.2 nm')
    fig.colorbar(m,ax=ax,label='Potential (V)')
    fig.tight_layout();fig.savefig(OUT/'HW13_sidewall_potential_2D.png',dpi=180);plt.close(fig)
    with open(OUT/'HW13_sidewall_capacitance_results.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['sweep','Tox_nm','Tgate_nm','x_nm','C_F_per_cm2'])
        writer.writerows(records)
    print('Saved 2 figures and 1 CSV in',OUT)

if __name__=='__main__':
    main()
