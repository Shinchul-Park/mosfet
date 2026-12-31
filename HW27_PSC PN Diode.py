"""Educational 1D abrupt silicon PN diode derived from HW19 BJT physical parameters.
Uniform in x (1 um). Depletion-approximation Poisson field + analytical
minority diffusion and SRH depletion recombination/generation.
NOT a self-consistent 2D drift-diffusion TCAD solver; no avalanche/tunneling.
Currents are A/cm^2 and A for the specified cross-sectional area.
Run: python Diode_PN_from_BJT.py
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ======================== EDITABLE DEVICE DECK ========================
# GRID: y is the junction-normal direction, x is uniform (no x variation).
GRID = dict(x_width_um=1.0, y_p_um=1.0, y_n_um=7.0,
            y_points=1601, device_depth_um=1.0)  # out-of-plane depth for A
            
# ELECTRODE: fixed reference voltages; sweep values in SOLVE are added to VA-VC.
ELECTRODE = dict(anode_voltage_V=0.0, cathode_voltage_V=0.0)

# PHYSICS: 300 K Si, abrupt P+/N junction. Tau values are illustrative.
PHYSICS = dict(NA_cm3=1e18, ND_cm3=1e16, ni_cm3=1.075e10,
               temperature_K=300.0, mu_n_cm2_Vs=1000.0,
               mu_p_cm2_Vs=350.0, epsilon_si_r=11.7,
               tau_n_p_s=1e-6, tau_p_n_s=1e-6,
               tau_srh_s=1e-6, q_C=1.602176634e-19,
               kb_J_K=1.380649e-23, eps0_F_cm=8.8541878128e-14)
               
# PLOT: output both curves and 1D electrostatic profiles.
PLOT = dict(forward=True, reverse=True, potential=True, efield=True,
            dpi=180, output_dir='Diode_PN_results')
            
# MATH: safe exponent clipping and reverse depletion check.
MATH = dict(exp_clip=100.0, min_current_A=1e-30,
            max_depletion_fraction=0.90)
            
# SOLVE: anode-to-cathode voltage, forward and reverse sweeps.
SOLVE = dict(forward_V=np.linspace(0.0, 0.85, 86),
             reverse_V=-np.linspace(0.0, 100.0, 121),
             profile_reverse_V=-100.0, profile_forward_V=0.0)
# ======================================================================

def parameters():
    p=PHYSICS; g=GRID
    q=p['q_C']; vt=p['kb_J_K']*p['temperature_K']/q
    eps=p['epsilon_si_r']*p['eps0_F_cm']
    na=p['NA_cm3']; nd=p['ND_cm3']; ni=p['ni_cm3']
    vbi=vt*np.log(na*nd/ni**2)
    dn=p['mu_n_cm2_Vs']*vt; dp=p['mu_p_cm2_Vs']*vt
    ln=np.sqrt(dn*p['tau_n_p_s']); lp=np.sqrt(dp*p['tau_p_n_s'])
    js=q*ni**2*(dn/(na*ln)+dp/(nd*lp))
    area=g['x_width_um']*g['device_depth_um']*1e-8
    return dict(q=q,vt=vt,eps=eps,vbi=vbi,js=js,area=area,ln=ln,lp=lp)

def depletion(v,p):
    """Depletion widths from Poisson for reverse/low-forward biases."""
    na=PHYSICS['NA_cm3'];nd=PHYSICS['ND_cm3'];q=p['q'];eps=p['eps']
    barrier=max(p['vbi']-v,0.0)
    w=np.sqrt(2*eps*barrier/q*(1/na+1/nd))
    return w*nd/(na+nd),w*na/(na+nd)

def validate(p):
    g=GRID
    if min(g['x_width_um'],g['device_depth_um'],g['y_p_um'],g['y_n_um'])<=0 or g['y_points']<10:
        raise ValueError('Device dimensions must be positive; y_points >= 10')
    if any(PHYSICS[k]<=0 for k in ('NA_cm3','ND_cm3','ni_cm3','tau_n_p_s','tau_p_n_s','tau_srh_s')):
        raise ValueError('Doping, ni and lifetimes must be positive')
    for v in np.r_[SOLVE['reverse_V'],SOLVE['profile_reverse_V']] + ELECTRODE['anode_voltage_V'] - ELECTRODE['cathode_voltage_V']:
        wp,wn=depletion(float(v),p)
        if wp > g['y_p_um']*1e-4*MATH['max_depletion_fraction'] or wn > g['y_n_um']*1e-4*MATH['max_depletion_fraction']:
            raise ValueError(f'Depletion region reaches a contact at V={v:g} V; increase y_p_um/y_n_um')

def currents(v,p):
    """Return signed diffusion, SRH depletion and total current density (A/cm2).
    Forward SRH: simplified ideality-2 term. Reverse SRH: depletion generation.
    Reverse current saturates at -Js - Jgen; no breakdown physics.
    """
    vt=p['vt'];ni=PHYSICS['ni_cm3'];tau=PHYSICS['tau_srh_s']
    expo=np.exp(np.clip(v/vt,-MATH['exp_clip'],MATH['exp_clip']))
    jdiff=p['js']*(expo-1.0)
    wp,wn=depletion(v,p)
    w=wp+wn
    if v>=0:
        # Approximate SRH ideality-2 forward recombination in depletion region.
        jrec=p['q']*ni*w/(2*tau)*np.expm1(np.clip(v/(2*vt),0,MATH['exp_clip']))
    else:
        # Depletion generation rises with reverse depletion width.
        jrec=-p['q']*ni*w/(2*tau)*(1-np.exp(np.clip(v/(2*vt),-MATH['exp_clip'],0)))
    return jdiff,jrec,jdiff+jrec

def field_potential(v,p):
    """Depletion-approximation E(y) and electrostatic potential psi(y).
    y=0 at metallurgical junction; potential zero on P neutral side.
    Integral of -E equals Vbi-V for reverse/low-forward bias.
    """
    g=GRID;na=PHYSICS['NA_cm3'];nd=PHYSICS['ND_cm3']
    y=np.linspace(-g['y_p_um']*1e-4,g['y_n_um']*1e-4,g['y_points'])
    wp,wn=depletion(v,p)
    e=np.zeros_like(y)
    pm=(y>=-wp)&(y<0); nm=(y>=0)&(y<=wn)
    e[pm]=-p['q']*na*(y[pm]+wp)/p['eps']
    e[nm]=p['q']*nd*(y[nm]-wn)/p['eps']
    psi=np.zeros_like(y)
    psi[pm]=p['q']*na*(y[pm]+wp)**2/(2*p['eps'])
    psi[nm]=p['q']*na*wp**2/(2*p['eps'])+p['q']*nd*(wn*y[nm]-y[nm]**2/2)/p['eps']
    psi[y>wn]=p['vbi']-v if p['vbi']>v else 0.0
    return y*1e4,psi,e,wp*1e4,wn*1e4

def save_csv(path,headers,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)

def plot_curve(v,rows,p,forward,out):
    fig,ax=plt.subplots(figsize=(7,4.6))
    names=['Diffusion','SRH recombination' if forward else 'SRH generation','Total']
    for k,name in enumerate(names):
        ax.semilogy(v if forward else -v,np.maximum(np.abs(rows[:,k])*p['area'],MATH['min_current_A']),label=name)
    ax.set(xlabel='VF (V)' if forward else 'Reverse voltage magnitude VR (V)',
           ylabel='Current magnitude (A)',title='Forward IF-VF' if forward else 'Reverse IR-VR (no avalanche)')
    ax.grid(True,which='both',alpha=.3);ax.legend();fig.tight_layout()
    fig.savefig(out/('forward_IFVF.png' if forward else 'reverse_IRVR.png'),dpi=PLOT['dpi']);plt.close(fig)

def main():
    p=parameters();validate(p)
    out=Path(__file__).resolve().parent/PLOT['output_dir'];out.mkdir(exist_ok=True)
    for key,forward in [('forward_V',True),('reverse_V',False)]:
        v=np.asarray(SOLVE[key],dtype=float) + ELECTRODE['anode_voltage_V'] - ELECTRODE['cathode_voltage_V']
        if (forward and np.any(v<0)) or (not forward and np.any(v>0)):
            raise ValueError('Forward sweep must be >=0 and reverse sweep <=0')
        rows=np.asarray([currents(float(z),p) for z in v])
        save_csv(out/('forward_IFVF.csv' if forward else 'reverse_IRVR.csv'),
                 ['V_anode_minus_cathode_V','Jdiff_A_cm2','J_SRH_A_cm2','Jtotal_A_cm2',
                  'Idiff_A','I_SRH_A','Itotal_A'],
                 np.column_stack([v,rows,rows*p['area']]))
        if PLOT['forward' if forward else 'reverse']:
            plot_curve(v,rows,p,forward,out)
    for v in (SOLVE['profile_forward_V'] + ELECTRODE['anode_voltage_V'] - ELECTRODE['cathode_voltage_V'],
              SOLVE['profile_reverse_V'] + ELECTRODE['anode_voltage_V'] - ELECTRODE['cathode_voltage_V']):
        y,psi,e,wp,wn=field_potential(float(v),p)
        label='zero_bias' if v==0 else f'{v:g}V'.replace('-','minus')
        save_csv(out/f'profile_{label}.csv',['y_um','potential_V','E_V_cm'],zip(y,psi,e))
        for enabled,name,values,ylabel in [(PLOT['potential'],'potential',psi,'Potential (V)'),
                                          (PLOT['efield'],'efield',e,'Electric field (V/cm)')]:
            if not enabled:continue
            fig,ax=plt.subplots(figsize=(8,4.5))
            ax.plot(y,values);ax.axvline(0,color='gray',linestyle='--',label='PN junction')
            ax.axvspan(-wp,wn,color='orange',alpha=.12,label='Depletion region')
            ax.set(xlabel='y (um), P left / N right',ylabel=ylabel,title=f'{name} at V_A-V_C={v:g} V')
            ax.grid(True,alpha=.3);ax.legend();fig.tight_layout()
            fig.savefig(out/f'{name}_{label}.png',dpi=PLOT['dpi']);plt.close(fig)
    reverse_bias=SOLVE['profile_reverse_V'] + ELECTRODE['anode_voltage_V'] - ELECTRODE['cathode_voltage_V']
    wp,wn=depletion(reverse_bias,p)
    print(f"Vbi={p['vbi']:.4f} V; Js(diffusion)={p['js']:.3e} A/cm2")
    print(f"Reverse {reverse_bias:g} V: Wp={wp*1e4:.4f} um, Wn={wn*1e4:.4f} um")
    print(f"Area={p['area']:.3e} cm2 (x width times out-of-plane depth)")
    print('Results:',out)
    print('LIMITATION: no avalanche, tunneling, series resistance or full 2D drift-diffusion.')

if __name__=='__main__':
    main()
