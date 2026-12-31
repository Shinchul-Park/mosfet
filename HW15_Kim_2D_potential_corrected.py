"""HW15 short-channel MOSFET: 2D nonlinear Poisson potential.
Produces 2D potential maps and phi(x,z=0) for junction depths 12,24,48 nm.
Geometry/doping adapted from HW15_김규빈.pptx. Coordinates: z=0 at Si/oxide.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, diags
from scipy.sparse.linalg import spsolve

OUT=Path(__file__).resolve().parent
q=1.602192e-19; kb=1.38065e-23; temp=300.; vt=kb*temp/q
ni=1.075e10; na=1e18; nd=2e20
EPS0=8.854e-14; EPS_SI=11.8*EPS0; EPS_OX=3.9*EPS0
PHI_M=4.03; CHI=4.0727; EG=1.122
VG=0.; VS=0.; VD=0.
L_NM=150.; LG_NM=50.; JUNCTIONS=(12.,24.,48.)
SILICON_DEPTH_NM=120.; TOX_NM=1.2
DX_NM=1.0; DZ_SI_NM=1.0; DZ_OX_NM=0.2
MAX_ITER=80; TOL=1e-8


def geometry(junction_nm):
    x=np.arange(0,L_NM+DX_NM/2,DX_NM)
    z=np.r_[np.arange(-SILICON_DEPTH_NM,0,DZ_SI_NM),
             np.arange(0,TOX_NM+DZ_OX_NM/2,DZ_OX_NM)]
    nx,nz=len(x),len(z)
    X,Z=np.meshgrid(x,z)
    si=Z<=0
    # Source 0-50nm, channel 50-100nm, drain 100-150nm.
    donor=si & (Z>=-junction_nm) & ((X<=50)|(X>=100))
    doping=np.where(donor,nd,-na)
    eps=np.where(si,EPS_SI,EPS_OX)
    fixed=np.zeros((nz,nx),bool);bc=np.zeros((nz,nx))
    # Dirichlet source/drain contacts at the Si surface.
    surface=np.argmin(abs(z))
    phi_f=vt*np.log(na/ni)
    phi_contact=vt*np.arcsinh(nd/(2*ni))
    fixed[surface,x<=50]=True;bc[surface,x<=50]=phi_contact+VS
    fixed[surface,x>=100]=True;bc[surface,x>=100]=phi_contact+VD
    # Bottom p-substrate reference and top metal gate.
    fixed[0,:]=True;bc[0,:]=-phi_f
    gate=(x>=50)&(x<=100)
    phi_gate=VG-PHI_M+CHI+EG/2
    fixed[-1,gate]=True;bc[-1,gate]=phi_gate
    return x,z,si,doping,eps,fixed,bc,surface


def operator(x,z,eps):
    nz,nx=eps.shape; size=nx*nz
    a=lil_matrix((size,size))
    # Finite volume: div(epsilon grad(phi)) in cm units, normalized by EPS_SI.
    for j in range(nz):
        for i in range(nx):
            k=j*nx+i; diag=0.
            for jj,ii in ((j,i-1),(j,i+1),(j-1,i),(j+1,i)):
                if not (0<=ii<nx and 0<=jj<nz):continue
                step=(x[ii]-x[i] if ii!=i else z[jj]-z[j])*1e-7
                if step==0:continue
                e=2*eps[j,i]*eps[jj,ii]/(eps[j,i]+eps[jj,ii])
                # Face flux with variable z step and cell width.
                if ii!=i:
                    area=0.5*((z[min(j+1,nz-1)]-z[max(j-1,0)])*1e-7)
                else:
                    area=0.5*((x[min(i+1,nx-1)]-x[max(i-1,0)])*1e-7)
                weight=e*area/abs(step)/EPS_SI
                a[k,jj*nx+ii]=-weight;diag+=weight
            a[k,k]=diag
    return a.tocsr()


def solve(junction_nm):
    x,z,si,doping,eps,fixed,bc,surface=geometry(junction_nm)
    nz,nx=eps.shape; n=nx*nz
    a=operator(x,z,eps)
    free=np.flatnonzero(~fixed.ravel()); bound=np.flatnonzero(fixed.ravel())
    aff=a[free,:][:,free].tocsr(); afb=a[free,:][:,bound].tocsr()
    rhs_bc=-afb@bc.ravel()[bound]
    # Integrated charge over finite-volume cells, normalized by EPS_SI.
    dx=DX_NM*1e-7
    dz=np.empty(nz)
    dz[1:-1]=(z[2:]-z[:-2])*0.5e-7
    dz[0]=(z[1]-z[0])*0.5e-7
    dz[-1]=(z[-1]-z[-2])*0.5e-7
    volume=(dz[:,None]*np.ones((1,nx))*dx).ravel()
    silicon=si.ravel()[free]; dop=doping.ravel()[free]
    scale=q*volume[free]/EPS_SI
    phi=np.zeros(n);phi[bound]=bc.ravel()[bound]
    phi[free]=np.interp(np.repeat(x[None,:],nz,axis=0).ravel()[free],
                        [0,50,75,100,150],[.61,.61,.46,.61,.61])
    history=[]
    for it in range(MAX_ITER):
        u=np.clip(phi[free]/vt,-75,75)
        # Carrier concentrations relative to p-substrate equilibrium.
        p=ni*np.exp(-u)
        ne=ni*np.exp(u)
        rho=q*(dop+p-ne)*silicon
        drho=-q*(p+ne)/vt*silicon
        f=aff@phi[free]-rhs_bc-rho*volume[free]/EPS_SI
        jac=aff-diags(drho*volume[free]/EPS_SI)
        step=spsolve(jac,-f)
        if not np.all(np.isfinite(step)):raise RuntimeError('Nonfinite Newton step')
        alpha=min(1.,0.15/max(np.max(np.abs(step)),1e-30))
        norm=np.max(np.abs(f))
        for _ in range(24):
            test=phi[free]+alpha*step
            ut=np.clip(test/vt,-75,75)
            rt=q*(dop+ni*np.exp(-ut)-ni*np.exp(ut))*silicon
            ft=aff@test-rhs_bc-rt*volume[free]/EPS_SI
            if np.max(np.abs(ft))<=norm:break
            alpha*=0.5
        phi[free]=test
        err=np.max(np.abs(alpha*step));history.append(err)
        if err<TOL:break
    else:
        raise RuntimeError(f'No convergence for junction={junction_nm} nm')
    return x,z,phi.reshape(nz,nx),surface,history


def main():
    results=[]; profiles=[]
    fig,axs=plt.subplots(1,3,figsize=(15,4),sharex=True,sharey=True,constrained_layout=True)
    for ax,depth in zip(axs,JUNCTIONS):
        x,z,phi,iz,hist=solve(depth)
        profiles.append((depth,x,phi[iz,:]))
        mesh=ax.pcolormesh(x,z,phi,shading='auto',cmap='jet',vmin=-0.5,vmax=0.65)
        ax.contour(x,z,phi,levels=np.arange(-0.4,0.61,0.1),colors='k',linewidths=0.55,alpha=0.65)
        ax.plot([0,50],[ -depth,-depth],ls=':',color='white',lw=1.2)
        ax.plot([100,150],[-depth,-depth],ls=':',color='white',lw=1.2)
        ax.axvline(50,ls=':',color='white',lw=1.0)
        ax.axvline(100,ls=':',color='white',lw=1.0)
        ax.set_ylim(-70,0)
        ax.axhline(0,color='white',ls=':',lw=.8)
        ax.set(title=f'Junction depth = {depth:g} nm',xlabel='x (nm)')
        center=float(np.interp(75,x,phi[iz,:]))
        results.append([depth,center,len(hist),hist[-1]])
        print(f'Xj={depth:g} nm; center potential={center:.6f} V; iterations={len(hist)}')
    axs[0].set_ylabel('z (nm)')
    fig.colorbar(mesh,ax=axs,label='Electric potential (V)',shrink=.85)
    fig.savefig(OUT/'HW15_corrected_2D_potential.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for depth,x,profile in profiles:
        ax.plot(x,profile,label=f'Xj = {depth:g} nm')
    ax.set(xlabel='Channel position x (nm)',ylabel='Electrostatic potential at z=0 (V)',
           title='HW15: surface potential vs junction depth')
    ax.grid(True,alpha=.3);ax.legend();fig.tight_layout()
    fig.savefig(OUT/'HW15_corrected_interface_potential.png',dpi=180);plt.close(fig)
    with open(OUT/'HW15_corrected_interface_potential.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['x_nm']+[f'phi_Xj_{d:g}nm_V' for d,_,_ in profiles])
        w.writerows(zip(profiles[0][1],*[p for _,_,p in profiles]))
    with open(OUT/'HW15_corrected_summary.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['junction_depth_nm','center_potential_V','iterations','last_update_V']);w.writerows(results)

if __name__=='__main__':main()
