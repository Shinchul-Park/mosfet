"""HW13: 2D Laplace, horizontal gate vs L-shaped gate with sidewall.
The region above the gate is oxide/dielectric with uniform epsilon_ox.
This is an illustrative electrostatic geometry, not a multilayer stack.
Units: nm for geometry, F/cm^2 for local capacitance, F/cm for integrated C.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

OUT = Path(__file__).resolve().parent
EPS0 = 8.854187817e-14
EPS_OX = 3.9 * EPS0
V_GATE, V_INTERFACE = 1.0, 0.0
T_OX_NM, T_GATE_NM = 1.2, 3.0
X_LEFT_NM, X_RIGHT_NM = -10.0, 10.0
TOP_CLEARANCE_NM, GRID_STEP_NM = 4.0, 0.1


def mesh():
    h=GRID_STEP_NM
    def steps(v):
        n=round(v/h)
        if not np.isclose(n*h,v,atol=1e-9):
            raise ValueError('Geometry must be divisible by GRID_STEP_NM')
        return int(n)
    nx=steps(X_RIGHT_NM-X_LEFT_NM)+1
    nz=steps(T_OX_NM+T_GATE_NM+TOP_CLEARANCE_NM)+1
    return np.linspace(X_LEFT_NM,X_RIGHT_NM,nx),np.arange(nz)*h


def boundaries(x,z,sidewall):
    nz,nx=len(z),len(x)
    fixed=np.zeros((nz,nx),bool)
    values=np.zeros((nz,nx))
    fixed[0,:]=True
    iz=int(np.argmin(abs(z-T_OX_NM)))
    ix=int(np.argmin(abs(x)))
    fixed[iz,:ix+1]=True
    values[iz,:ix+1]=V_GATE
    if sidewall:
        top=int(np.argmin(abs(z-(T_OX_NM+T_GATE_NM))))
        fixed[iz:top+1,ix]=True
        values[iz:top+1,ix]=V_GATE
    return fixed,values


def solve(x,z,sidewall):
    nx,nz=len(x),len(z)
    dx=(x[1]-x[0])*1e-7
    dz=(z[1]-z[0])*1e-7
    wx,wz=1/dx**2,1/dz**2
    scale=max(wx,wz)
    wx/=scale;wz/=scale
    fixed,values=boundaries(x,z,sidewall)
    A=lil_matrix((nx*nz,nx*nz))
    b=np.zeros(nx*nz)
    for iz in range(nz):
        for ix in range(nx):
            row=iz*nx+ix
            if fixed[iz,ix]:
                A[row,row]=1.0;b[row]=values[iz,ix]
                continue
            diag=0.
            for jz,jx,w in ((iz,ix-1,wx),(iz,ix+1,wx),
                            (iz-1,ix,wz),(iz+1,ix,wz)):
                if 0<=jx<nx and 0<=jz<nz:
                    A[row,jz*nx+jx]=-w
                    diag+=w
            A[row,row]=diag
    mat=A.tocsr()
    sol=spsolve(mat,b)
    if not np.all(np.isfinite(sol)):
        raise RuntimeError('Nonfinite Laplace solution')
    residual=np.max(np.abs(mat@sol-b))
    return sol.reshape(nz,nx),residual


def interface_capacitance(phi,z):
    dz=(z[1]-z[0])*1e-7
    ez=-(phi[1,:]-phi[0,:])/dz
    c=EPS_OX*np.abs(ez)/abs(V_GATE-V_INTERFACE)
    return ez,c


def main():
    x,z=mesh()
    ph0,r0=solve(x,z,False)
    ph1,r1=solve(x,z,True)
    ez0,c0=interface_capacitance(ph0,z)
    ez1,c1=interface_capacitance(ph1,z)
    ctot0=np.trapz(c0,x*1e-7)
    ctot1=np.trapz(c1,x*1e-7)
    right=x>0
    right0=np.trapz(c0[right],x[right]*1e-7)
    right1=np.trapz(c1[right],x[right]*1e-7)
    analytic=EPS_OX/(T_OX_NM*1e-7)

    fig,axs=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
    for ax,phi,title,side in zip(axs,(ph0,ph1),('Horizontal gate','L-shaped gate'),(False,True)):
        im=ax.pcolormesh(x,z,phi,shading='auto',vmin=0,vmax=1,cmap='viridis')
        ax.plot([X_LEFT_NM,0],[T_OX_NM,T_OX_NM],color='#e34a42',lw=3)
        if side:
            ax.plot([0,0],[T_OX_NM,T_OX_NM+T_GATE_NM],color='#e34a42',lw=3)
        ax.plot([X_LEFT_NM,X_RIGHT_NM],[0,0],color='#73a9e8',lw=2)
        ax.set(title=title,xlabel='x (nm)',ylabel='z (nm)',aspect='equal')
    fig.colorbar(im,ax=axs,label='Potential (V)',shrink=.75)
    fig.savefig(OUT/'HW13_Lee_potential_maps.png',dpi=180)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(x,c0*1e6,lw=2,label='Horizontal gate')
    ax.plot(x,c1*1e6,lw=2,label=f'L-shaped gate (sidewall {T_GATE_NM:g} nm)')
    ax.axvline(0,ls=':',color='gray',label='Gate edge')
    ax.axhline(analytic*1e6,ls='--',color='gray',label='Parallel-plate Cox')
    ax.set(xlabel='Position x (nm)',ylabel='Local capacitance (uF/cm²)',
           title='Interface capacitance: effect of the gate sidewall')
    ax.grid(True,alpha=.3);ax.legend();fig.tight_layout()
    fig.savefig(OUT/'HW13_Lee_capacitance_comparison.png',dpi=180)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(6,4))
    ax.bar(['Horizontal','L-shaped'],[ctot0*1e12,ctot1*1e12])
    ax.set(ylabel='Integrated capacitance (pF/cm)',
           title=f'Increase = {(ctot1/ctot0-1)*100:.2f}%')
    fig.tight_layout();fig.savefig(OUT/'HW13_Lee_integrated_capacitance.png',dpi=180)
    plt.close(fig)
    with open(OUT/'HW13_Lee_capacitance_profile.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['x_nm','Ez_horizontal_V_per_cm','Ez_L_V_per_cm',
                                     'C_horizontal_F_per_cm2','C_L_F_per_cm2'])
        w.writerows(zip(x,ez0,ez1,c0,c1))
    with open(OUT/'HW13_Lee_summary.txt','w') as f:
        f.write(f'Tox={T_OX_NM} nm; sidewall height={T_GATE_NM} nm; grid={GRID_STEP_NM} nm\n')
        f.write(f'Max residual: horizontal={r0:.3e}, L-shaped={r1:.3e}\n')
        f.write(f'Integrated C horizontal = {ctot0:.8e} F/cm\n')
        f.write(f'Integrated C L-shaped = {ctot1:.8e} F/cm\n')
        f.write(f'Increase = {(ctot1/ctot0-1)*100:.4f}%\n')
        f.write(f'Right-side C horizontal={right0:.8e} F/cm; L-shaped={right1:.8e} F/cm\n')
        f.write('Above gate: uniform oxide permittivity, not an explicitly modeled additional material.\n')
    print(f'C horizontal={ctot0:.6e} F/cm; L-shaped={ctot1:.6e} F/cm; increase={(ctot1/ctot0-1)*100:.2f}%')
    print('Residuals',r0,r1)

if __name__=='__main__':main()
