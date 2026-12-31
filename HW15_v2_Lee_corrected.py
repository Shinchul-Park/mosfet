"""Complete HW15_이동빈 reconstruction with explicit nonlinear Poisson discretization.
Oxide is a series gate boundary, not a volumetric oxide mesh.
Outputs 1D interface potential, 2D maps, CSV, and convergence metrics.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve

OUT=Path(__file__).resolve().parent
@dataclass
class Device:
    q:float=1.602192e-19
    kb:float=1.38065e-23
    temp:float=300.
    ni:float=1.075e10
    na:float=1e18
    nd:float=2e20
    eps_si:float=11.8*8.854e-14
    eps_ox:float=3.9*8.854e-14
    tox_nm:float=1.2
    device_width_nm:float=150.
    silicon_depth_nm:float=120.
    side_length_nm:float=50.
    gate_length_nm:float=50.
    junction_depths_nm:tuple=(12.,24.,48.)
    vg:float=0.
    vs:float=0.
    vd:float=0.
    # Gate metal work function boundary relative to intrinsic Si potential.
    # VG=0 does NOT mean electrostatic potential at the gate equals 0 V.
    phi_m:float=4.03
    chi_si:float=4.0727
    eg_si:float=1.122
    @property
    def phi_gate(self):
        return self.chi_si + self.eg_si/2 - self.phi_m
    @property
    def vt(self):return self.kb*self.temp/self.q
    @property
    def phi_n_contact(self):return self.vt*np.arcsinh(self.nd/(2*self.ni))
    @property
    def phi_p_contact(self):return -self.vt*np.arcsinh(self.na/(2*self.ni))


def make_grid(dev,h):
    nx=int(round(dev.device_width_nm/h));nz=int(round(dev.silicon_depth_nm/h))
    if not np.isclose(nx*h,dev.device_width_nm) or not np.isclose(nz*h,dev.silicon_depth_nm):
        raise ValueError('Grid spacing must divide both 150 and 120 nm')
    return (np.arange(nx)+.5)*h,(np.arange(nz)+.5)*h


def doping_map(dev,x,z,xj):
    X,Z=np.meshgrid(x,z)
    sd=((X<dev.side_length_nm)|(X>=dev.side_length_nm+dev.gate_length_nm))&(Z<xj)
    net=np.full(X.shape,-dev.na)
    net[sd]=dev.nd
    return net


def free_charge_and_slope(dev, potential, dop):
    """Charge rho=q*(Nd-Na+p-n) and drho/dphi, equilibrium.

    dop is the signed net ionized dopant density in cm^-3.
    potential is electrostatic potential in V relative to intrinsic level.
    Boltzmann statistics: n=ni*exp(phi/VT), p=ni*exp(-phi/VT).
    Clipping prevents overflow during Newton trial steps; a physically
    valid accepted solution should remain well inside the clip range.
    """
    y = np.asarray(potential, dtype=float) / dev.vt
    n = dev.ni * np.exp(np.clip(y, -90.0, 90.0))
    p = dev.ni * np.exp(np.clip(-y, -90.0, 90.0))
    rho = dev.q * (np.asarray(dop) + p - n)
    drho = -dev.q * (n + p) / dev.vt
    return rho, drho


def discretize_nonlinear_2d_poisson(dev, potential, dop, K, rhs, area):
    """Return residual and sparse Jacobian for the nonlinear 2D Poisson FVM.

    Discretized equation: K @ phi - rhs - rho(phi)*cell_area = 0.
    Jacobian: K - diag((drho/dphi)*cell_area).
    K, rhs and area come from build_matrix(), in centimeter units.
    """
    rho, drho = free_charge_and_slope(dev, potential, dop)
    residual = K @ potential - rhs - rho * area
    jacobian = K - diags(drho * area, format='csr')
    return residual, jacobian


def build_matrix(dev,x,z,xj):
    nx,nz=len(x),len(z);dx=(x[1]-x[0])*1e-7;dz=(z[1]-z[0])*1e-7
    area=dx*dz;gx=dev.eps_si*dz/dx;gz=dev.eps_si*dx/dz
    cg=dx/((dz/2)/dev.eps_si+(dev.tox_nm*1e-7)/dev.eps_ox)
    cx_boundary=2*dev.eps_si*dz/dx
    cz_boundary=2*dev.eps_si*dx/dz
    rows=[];cols=[];vals=[];rhs=np.zeros(nx*nz)
    gate=(x>=dev.side_length_nm)&(x<=dev.side_length_nm+dev.gate_length_nm)
    for iz in range(nz):
        depth=z[iz]
        for ix in range(nx):
            i=iz*nx+ix;diag=0.
            def neighbor(j,c):
                nonlocal diag
                diag+=c;rows.append(i);cols.append(j);vals.append(-c)
            def boundary(c,v):
                nonlocal diag
                diag+=c;rhs[i]+=c*v
            if ix>0:neighbor(i-1,gx)
            elif depth<xj:boundary(cx_boundary,dev.phi_n_contact+dev.vs)
            if ix<nx-1:neighbor(i+1,gx)
            elif depth<xj:boundary(cx_boundary,dev.phi_n_contact+dev.vd)
            if iz>0:neighbor(i-nx,gz)
            elif gate[ix]:boundary(cg,dev.phi_gate+dev.vg)
            if iz<nz-1:neighbor(i+nx,gz)
            else:boundary(cz_boundary,dev.phi_p_contact)
            rows.append(i);cols.append(i);vals.append(diag)
    return csr_matrix((vals,(rows,cols)),shape=(nx*nz,nx*nz)),rhs,area


def solve_one(dev,xj,h=2.,verbose=False):
    x,z=make_grid(dev,h);nx,nz=len(x),len(z)
    dop=doping_map(dev,x,z,xj).ravel()
    K,rhs,area=build_matrix(dev,x,z,xj)
    phi=dev.vt*np.arcsinh(dop/(2*dev.ni))
    history=[];scale=max(float(np.max(np.abs(rhs))),float(np.max(np.abs(K@phi))),1e-30)
    for iteration in range(1,81):
        residual,J=discretize_nonlinear_2d_poisson(dev,phi,dop,K,rhs,area)
        norm=np.max(np.abs(residual))/scale
        history.append(norm)
        if norm<1e-9:break
        step=spsolve(J,-residual)
        if not np.all(np.isfinite(step)):raise RuntimeError('Nonfinite Newton correction')
        lam=min(1.,.15/max(np.max(np.abs(step)),1e-30))
        accepted=False
        for _ in range(18):
            trial=phi+lam*step
            rho_trial,_=free_charge_and_slope(dev,trial,dop)
            trialnorm=np.max(np.abs(K@trial-rhs-rho_trial*area))/scale
            if trialnorm<norm or trialnorm<1e-9:
                phi=trial;accepted=True;break
            lam*=.5
        if not accepted:raise RuntimeError(f'Line search failed for Xj={xj}, iter={iteration}')
    else:raise RuntimeError(f'No convergence for Xj={xj}')
    potential=phi.reshape(nz,nx)
    cs=dev.eps_si/(h*1e-7/2)
    co=dev.eps_ox/(dev.tox_nm*1e-7)
    surface=potential[0,:].copy()
    gate=(x>=dev.side_length_nm)&(x<=dev.side_length_nm+dev.gate_length_nm)
    surface[gate]=(cs*potential[0,gate]+co*(dev.phi_gate+dev.vg))/(cs+co)
    center=surface[np.argmin(abs(x-dev.device_width_nm/2))]
    if verbose:print(f'Xj={xj:g} nm: center={center:.6f} V; iterations={iteration}; residual={history[-1]:.2e}',flush=True)
    return dict(x=x,z=z,potential=potential,surface=surface,center=center,iterations=iteration,residual=history[-1],history=history)


def main():
    dev=Device();results={}
    print(f'Gate electrostatic boundary: {dev.phi_gate + dev.vg:.4f} V')
    for xj in dev.junction_depths_nm:results[xj]=solve_one(dev,xj,2.,True)
    fig,ax=plt.subplots(figsize=(8,5))
    for xj,r in results.items():ax.plot(r['x'],r['surface'],label=f'Junction depth = {xj:g} nm')
    ax.set(xlabel='Channel position x (nm)',ylabel='Electrostatic potential at interface (V)',title='HW15: Junction-depth effect at VG = VD = 0 V',xlim=(0,150))
    ax.grid(alpha=.3);ax.legend();fig.tight_layout()
    fig.savefig(OUT/'HW15_v2_interface_potential.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4.2),sharex=True,sharey=True,constrained_layout=True)
    for ax,(xj,r) in zip(axs,results.items()):
        m=ax.pcolormesh(r['x'],r['z'],r['potential'],cmap='coolwarm',shading='auto',vmin=-.5,vmax=.65)
        ax.invert_yaxis();ax.set(title=f'Xj = {xj:g} nm',xlabel='x (nm)')
    axs[0].set_ylabel('Depth below surface (nm)')
    fig.colorbar(m,ax=axs,label='Potential (V)',shrink=.85)
    fig.savefig(OUT/'HW15_v2_2D_potential.png',dpi=180);plt.close(fig)
    with open(OUT/'HW15_v2_interface_data.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['x_nm']+[f'Xj_{xj:g}_V' for xj in results])
        w.writerows(zip(next(iter(results.values()))['x'],*(r['surface'] for r in results.values())))
    with open(OUT/'HW15_v2_summary.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['Xj_nm','center_V','iterations','scaled_residual'])
        w.writerows((xj,r['center'],r['iterations'],r['residual']) for xj,r in results.items())
    print('Done')

def extract_pptx_images(pptx_path, slide_numbers=(4, 5, 6, 7, 8), output_dir=None):
    """Extract pictures from selected PPTX slides (slide numbers are 1-based).

    Original presentation is never modified. Existing files are not overwritten.
    """
    from pptx import Presentation
    pptx_path = Path(pptx_path).expanduser().resolve()
    if not pptx_path.is_file():
        raise FileNotFoundError(f"PowerPoint file not found: {pptx_path}")
    output_dir = Path(output_dir) if output_dir else pptx_path.parent / "hw15_extracted_images"
    output_dir.mkdir(parents=True, exist_ok=True)
    presentation = Presentation(str(pptx_path))
    written = []
    for slide_no in slide_numbers:
        if not 1 <= slide_no <= len(presentation.slides):
            raise ValueError(f"Slide {slide_no} outside 1..{len(presentation.slides)}")
        for shape_no, shape in enumerate(presentation.slides[slide_no - 1].shapes):
            if shape.shape_type != 13:
                continue
            extension = shape.image.ext.lower()
            target = output_dir / f"new15_s{slide_no}_{shape_no}.{extension}"
            if target.exists():
                print(f"Skipped existing: {target}")
                continue
            target.write_bytes(shape.image.blob)
            written.append(target)
            print(f"Saved: {target} ({shape.image.size})")
    print(f"Extracted {len(written)} new image(s) to {output_dir}")
    return written


def cli():
    parser = argparse.ArgumentParser(description="HW15 2D Poisson simulation and PPTX image extraction")
    parser.add_argument("--extract-pptx", type=Path, help="PPTX file to extract images from")
    parser.add_argument("--slides", type=int, nargs="+", default=[4, 5, 6, 7, 8], help="1-based slide numbers")
    parser.add_argument("--image-dir", type=Path, help="Directory for extracted images")
    parser.add_argument("--simulate", action="store_true", help="Run the nonlinear Poisson simulation")
    args = parser.parse_args()
    if args.extract_pptx:
        extract_pptx_images(args.extract_pptx, args.slides, args.image_dir)
    if args.simulate or not args.extract_pptx:
        main()


if __name__ == "__main__":
    cli()

