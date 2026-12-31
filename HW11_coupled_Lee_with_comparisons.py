"""HW07 reference + HW11 fully coupled MOSFET ID-VD solver.

The HW07 charge-sheet equations are taken from user-provided test_converted.py.
HW11 solves surface-potential and electron-continuity equations together.
Its Jacobian includes dQn/dphi_n (including the implicit phi_s response).
Units: cm, V, C, A. Run: python HW11_coupled_corrected.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from pathlib import Path

q=1.602192e-19; kB=1.38065e-23; T=300.0; VT=kB*T/q
ni=1.075e10; Nc=2.85665e19; chi=4.05; Phi_m=4.03
Na=1e18; tox=1.2e-7; mu_n=300.0; LG=1e-4; W=1e-4; VS=0.0
eps0=8.854187817e-14; eps_si=11.7*eps0; eps_ox=3.9*eps0
Cox=eps_ox/tox
phi_inf=-VT*np.arcsinh(Na/(2*ni))
Vfb=Phi_m-chi-VT*np.log(Nc/ni)+phi_inf
OUTPUT=Path(__file__).resolve().parent


def charge_term(ps,pn):
    a=np.exp(-phi_inf/VT)*np.expm1(-ps/VT)+np.exp(-phi_inf/VT)*ps/VT
    b=np.exp((phi_inf-pn)/VT)*np.expm1(ps/VT)-np.exp((phi_inf-pn)/VT)*ps/VT
    return np.maximum(a+b,1e-300)


def Qs(ps,pn):
    return -np.sqrt(2*eps_si*kB*T*ni*charge_term(ps,pn))


def surface_residual(ps,pn,vg):
    return vg-Vfb+Qs(ps,pn)/Cox-ps


def solve_surface(vg,pn,guess=1.5):
    ps=max(guess,1e-8)
    for _ in range(100):
        f=surface_residual(ps,pn,vg)
        h=1e-5
        d=(surface_residual(ps+h,pn,vg)-surface_residual(max(ps-h,1e-8),pn,vg))/(ps+h-max(ps-h,1e-8))
        step=np.clip(-f/d,-0.1,0.1)
        ps_new=max(ps+step,1e-8)
        if abs(ps_new-ps)<1e-10: return ps_new
        ps=ps_new
    raise RuntimeError('Surface-potential solver did not converge')


def Qn(ps,pn,nquad=120):
    """Integrate electron density / vertical field; Gauss midpoint avoids 0/0."""
    if ps<=1e-8: return -1e-30
    phi=(np.arange(nquad)+0.5)*ps/nquad
    field=np.sqrt(2*kB*T*ni*charge_term(phi,pn)/eps_si)
    ne=ni*np.exp((phi_inf+phi-pn)/VT)
    return -q*np.sum(ne/field)*(ps/nquad)


def local_values(ps,pn,vg):
    return surface_residual(ps,pn,vg),Qn(ps,pn)


def local_derivatives(ps,pn,vg):
    """Central differences include dQs/dps, dQs/dpn, dQn/dps, dQn/dpn."""
    h=1e-5
    pplus,qplus=local_values(ps+h,pn,vg)
    pminus,qminus=local_values(max(ps-h,1e-8),pn,vg)
    ds=np.array([pplus-pminus,qplus-qminus])/(ps+h-max(ps-h,1e-8))
    pplus,qplus=local_values(ps,pn+h,vg)
    pminus,qminus=local_values(ps,pn-h,vg)
    dn=np.array([pplus-pminus,qplus-qminus])/(2*h)
    return ds,dn


def system(z,vg,vd,nx,with_jac=True):
    ps=z[:nx]; pn=z[nx:]
    f=np.empty(2*nx); qn=np.empty(nx)
    jac=lil_matrix((2*nx,2*nx)) if with_jac else None
    dqds=np.zeros(nx); dqdn=np.zeros(nx)
    for i in range(nx):
        f[i],qn[i]=local_values(ps[i],pn[i],vg)
        if with_jac:
            ds,dn=local_derivatives(ps[i],pn[i],vg)
            jac[i,i]=ds[0]; jac[i,nx+i]=dn[0]
            dqds[i]=ds[1]; dqdn[i]=dn[1]
    f[nx]=pn[0]-VS
    f[-1]=pn[-1]-vd
    if with_jac:
        jac[nx,nx]=1.0; jac[-1,-1]=1.0
    scale=1e-6
    for i in range(1,nx-1):
        row=nx+i
        right=pn[i+1]-pn[i]
        left=pn[i]-pn[i-1]
        # Conservation: Qn[i]*(pn[i+1]-pn[i]) - Qn[i-1]*(pn[i]-pn[i-1])=0
        f[row]=(qn[i]*right-qn[i-1]*left)/scale
        if with_jac:
            jac[row,i]=dqds[i]*right/scale
            jac[row,i-1]=-dqds[i-1]*left/scale
            jac[row,nx+i+1]=qn[i]/scale
            jac[row,nx+i]=(dqdn[i]*right-qn[i]-qn[i-1])/scale
            jac[row,nx+i-1]=(-dqdn[i-1]*left+qn[i-1])/scale
    return f,jac.tocsr() if with_jac else None,qn


def solve_hw11(vg,vd,nx=81,previous=None,tol=1e-7,max_iter=70):
    pn=np.linspace(VS,vd,nx) if previous is None else previous[1]+(vd-previous[1][-1])*np.linspace(0,1,nx)
    pn[0]=VS; pn[-1]=vd
    ps=np.array([solve_surface(vg,p,previous[0][i] if previous is not None else 1.5) for i,p in enumerate(pn)])
    z=np.r_[ps,pn]
    for iteration in range(1,max_iter+1):
        f,j,qn=system(z,vg,vd,nx)
        norm=np.max(np.abs(f))
        if norm<tol: break
        update=spsolve(j,-f)
        if not np.all(np.isfinite(update)): break
        # Backtracking, including positivity and residual reduction.
        alpha=min(1.0,0.2/max(np.max(np.abs(update)),1e-12))
        accepted=False
        for _ in range(24):
            trial=z+alpha*update
            if np.min(trial[:nx])>1e-8:
                trial[nx]=VS; trial[-1]=vd
                ftrial,_,_=system(trial,vg,vd,nx,False)
                if np.max(np.abs(ftrial))<norm:
                    z=trial; accepted=True; break
            alpha*=0.5
        if not accepted: break
    else:
        iteration=max_iter
    f,_,qn=system(z,vg,vd,nx,False)
    converged=np.max(np.abs(f))<tol
    if not converged:
        return np.nan,z[:nx].copy(),z[nx:].copy(),iteration,False
    dx=LG/(nx-1)
    current=-W*mu_n*np.mean(qn[:-1]*np.diff(z[nx:])/dx)
    return float(current),z[:nx].copy(),z[nx:].copy(),iteration,True


def sweep(vg_values=np.arange(0.4,1.11,0.1),vd_values=np.arange(0,1.101,0.1),nx=41):
    results=[]
    for vg in vg_values:
        previous=None
        for vd in vd_values:
            current,ps,pn,niter,ok=solve_hw11(vg,vd,nx,previous)
            if not ok:
                print(f'NON-CONVERGED VG={vg:.2f} VD={vd:.2f} iterations={niter}')
                # retry with intermediate voltage continuation
                if previous is not None:
                    last=previous[1][-1]
                    for vstep in np.linspace(last,vd,11)[1:]:
                        current,ps,pn,niter,ok=solve_hw11(vg,vstep,nx,previous)
                        if not ok: break
                        previous=(ps,pn)
                if not ok: raise RuntimeError(f'Failed VG={vg:.2f}, VD={vd:.2f}; no fabricated data')
            previous=(ps,pn)
            results.append((vg,vd,current,niter))
            print(f'VG={vg:.2f} VD={vd:.2f} ID={current:.6e} A iter={niter}')
    return np.array(results)


def main():
    data=sweep()
    np.savetxt(OUTPUT/'HW11_IDVD_results.csv',data,delimiter=',',header='VG_V,VD_V,ID_A,iterations',comments='')
    fig,ax=plt.subplots(figsize=(8,6))
    for vg in np.unique(data[:,0]):
        d=data[np.isclose(data[:,0],vg)]
        ax.plot(d[:,1],d[:,2],'-o',markersize=3,label=f'VG = {vg:.1f} V')
    ax.set(xlabel='Drain voltage (V)',ylabel='Drain current (A)',title='HW11 coupled Newton ID-VD')
    ax.grid(True); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(OUTPUT/'HW11_IDVD_corrected.png',dpi=180)
    #plt.close(fig)
    plt.show()



# Additional results: HW07 vs HW11 iterations and HW11 Nx sensitivity.
# HW07 is the sequential, under-relaxed iteration from test_converted.py,
# using the same Lee charge equations for an apples-to-apples solver comparison.
def solve_hw07(vg, vd, nx=41, previous=None, relaxation=0.25,
               tolerance=1e-6, max_iter=200):
    from scipy.sparse import diags
    pn = np.linspace(VS, vd, nx) if previous is None else (previous +
          (vd-previous[-1])*np.linspace(0,1,nx))
    pn[0],pn[-1]=VS,vd
    ps=np.full(nx,1.5)
    dx=LG/(nx-1)
    if vd==0:
        return 0.0,pn,1,True
    for iteration in range(1,max_iter+1):
        qn=np.empty(nx)
        for i in range(nx):
            ps[i]=solve_surface(vg,pn[i],ps[i])
            qn[i]=Qn(ps[i],pn[i])
        # Discrete electron-continuity equation with Dirichlet boundaries.
        a=lil_matrix((nx,nx)); b=np.zeros(nx)
        a[0,0]=1.; a[-1,-1]=1.; b[0]=VS; b[-1]=vd
        for i in range(1,nx-1):
            left=qn[i-1]*mu_n/dx
            right=qn[i]*mu_n/dx
            a[i,i-1]=left
            a[i,i]=-(left+right)
            a[i,i+1]=right
        target=spsolve(a.tocsr(),b)
        pn_new=pn+relaxation*(target-pn)
        pn_new[0],pn_new[-1]=VS,vd
        error=np.max(np.abs(pn_new-pn))
        pn=pn_new
        if error<tolerance:
            for i in range(nx):
                ps[i]=solve_surface(vg,pn[i],ps[i]); qn[i]=Qn(ps[i],pn[i])
            current=-W*mu_n*np.mean(qn[:-1]*np.diff(pn)/dx)
            return float(current),pn,iteration,True
    return np.nan,pn,max_iter,False


def additional_results(vd_values=np.arange(0,1.101,0.1),vg=1.1,
                       nx_compare=(21,41,81),nx_iterations=41):
    import csv
    iteration_rows=[]
    previous7=None; previous11=None
    for vd in vd_values:
        i7,pn7,it7,ok7=solve_hw07(vg,vd,nx_iterations,previous7)
        if ok7: previous7=pn7.copy()
        else: previous7=None
        i11,ps11,pn11,it11,ok11=solve_hw11(vg,vd,nx_iterations,previous11)
        if ok11: previous11=(ps11.copy(),pn11.copy())
        else: previous11=None
        iteration_rows.append([vd,it7 if ok7 else np.nan,it11 if ok11 else np.nan,int(ok7),int(ok11)])
        print(f'Comparison VD={vd:.2f}: HW07={it7} ({ok7}), HW11={it11} ({ok11})',flush=True)
    fig,ax=plt.subplots(figsize=(7,6))
    rows=np.array(iteration_rows)
    ax.plot(rows[:,0],rows[:,1],'-o',label='Homework #7')
    ax.plot(rows[:,0],rows[:,2],'-s',label='Homework #11')
    ax.set(xlabel='Drain voltage (V)',ylabel='Number of iterations',title=f'Convergence comparison, VG={vg:.1f} V, Nx={nx_iterations}')
    ax.grid(True);ax.legend();fig.tight_layout()
    fig.savefig(OUTPUT/'Lee_HW07_vs_HW11_iterations.png',dpi=180);plt.close(fig)
    with open(OUTPUT/'Lee_HW07_vs_HW11_iterations.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['VD_V','HW07_iterations','HW11_iterations','HW07_converged','HW11_converged']);w.writerows(iteration_rows)

    grid_rows=[]
    fig,ax=plt.subplots(figsize=(7,6))
    for nx in nx_compare:
        previous=None; currents=[]
        for vd in vd_values:
            current,ps,pn,it,ok=solve_hw11(vg,vd,nx,previous)
            if ok:previous=(ps.copy(),pn.copy())
            else:previous=None
            currents.append(current if ok else np.nan)
            grid_rows.append([nx,vg,vd,current if ok else np.nan,it,int(ok)])
            print(f'Grid Nx={nx}, VD={vd:.2f}: ID={current:.6e}, converged={ok}',flush=True)
        ax.plot(vd_values,currents,'-o',markersize=4,label=f'Nx = {nx}')
    ax.set(xlabel='Drain voltage (V)',ylabel='Drain current (A)',title=f'Grid comparison, VG={vg:.1f} V')
    ax.grid(True);ax.legend();fig.tight_layout()
    fig.savefig(OUTPUT/'Lee_HW11_Nx_comparison.png',dpi=180);plt.close(fig)
    with open(OUTPUT/'Lee_HW11_Nx_comparison.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['Nx','VG_V','VD_V','ID_A','iterations','converged']);w.writerows(grid_rows)

if __name__=='__main__':
    main()
    additional_results()
