"""Han Dongyeon HW17: Python reconstruction from presentation screenshots.

IMPORTANT: The PPTX contains equation/code fragments and plotted results, not
a complete machine-readable C source. This is a RUNNABLE approximation of
the stated 2D Poisson + Scharfetter-Gummel drift-diffusion equations, NOT a
line-by-line C-to-Python translation. Do not assume matching numerical curves.

2D Poisson + Scharfetter-Gummel educational MOSFET solver.
Outputs IDVG, IDVD, surface potential, and fine-grid 2D potential.
This is a reconstruction, not the exact HW17 original. Run with --step 2.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix,coo_matrix,diags
from scipy.sparse.linalg import spsolve
q=1.602176634e-19; vt=.025852; ni=1.075e10
na=1e18;nd=2e20; eps0=8.8541878128e-14
esi=11.7*eps0;eox=3.9*eps0;mu_n=300.;mu_p=100.
phi_n=vt*np.arcsinh(nd/(2*ni));phi_p=-vt*np.arcsinh(na/(2*ni))

def bg(vg):return 4.0727+vt*np.log(2.85665e19/ni)-4.03+vg

def bern(x):
 x=np.asarray(x);o=np.empty_like(x);small=np.abs(x)<1e-4;pos=x>50;neg=x< -50
 o[small]=1-x[small]/2+x[small]**2/12-x[small]**4/720
 o[pos]=x[pos]*np.exp(-x[pos])/(1-np.exp(-x[pos]))
 o[neg]=-x[neg]/(1-np.exp(x[neg]))
 mid=~(small|pos|neg);o[mid]=x[mid]/np.expm1(x[mid]);return o

class Grid:
 def __init__(self,step):
  self.step=step;self.h=step*1e-7;self.nx=round(150/step);self.nz=round(120/step)
  if abs(self.nx*step-150)>1e-8 or abs(self.nz*step-120)>1e-8:raise ValueError('step must divide 150 and 120')
  self.N=self.nx*self.nz;self.x=(np.arange(self.nx)+.5)*step;self.z=(np.arange(self.nz)+.5)*step
  xx,zz=np.meshgrid(self.x,self.z)
  self.dop=np.where(((xx<50)|(xx>100))&(zz<12),nd,-na).ravel()
  self.bound=np.zeros((self.nz,self.nx),bool);self.bound[:,0]=self.z<12;self.bound[:,-1]=self.z<12;self.bound[-1,:]=True
  self.bound=np.where(self.bound.ravel())[0]
  self.gate=np.where((self.x>=50)&(self.x<=100))[0]
  edges=[]
  for j in range(self.nz):
   for i in range(self.nx):
    k=j*self.nx+i
    if i+1<self.nx:edges.append((k,k+1))
    if j+1<self.nz:edges.append((k,k+self.nx))
  self.edges=np.array(edges);self.a,self.b=self.edges.T
  a=lil_matrix((self.N,self.N));c=esi/self.h**2
  for i,j in edges:a[i,i]+=c;a[j,j]+=c;a[i,j]-=c;a[j,i]-=c
  self.lap=a.tocsr();self.gatec=eox/(1.2e-7+self.h*eox/(2*esi))/self.h
 def fixed(self,vd):
  return np.array([phi_p if k//self.nx==self.nz-1 else phi_n+(vd if k%self.nx==self.nx-1 else 0.) for k in self.bound])

def cont(g,phi,electron=True):
 delta=np.clip((phi[g.b]-phi[g.a])/vt,-120,120)
 forward=bern(-delta if electron else delta);reverse=bern(delta if electron else -delta)
 f=forward;r=reverse;i=g.a;j=g.b
 rows=np.concatenate((i,i,j,j));cols=np.concatenate((i,j,i,j))
 values=np.concatenate((f,-r,-f,r))
 a=coo_matrix((values,(rows,cols)),shape=(g.N,g.N)).tocsr().tolil()
 rhs=np.zeros(g.N)
 for k in g.bound:
  a.rows[k]=[int(k)];a.data[k]=[1.]
  rhs[k]=(ni**2/na if electron else na) if k//g.nx==g.nz-1 else (nd if electron else ni**2/nd)
 return np.maximum(spsolve(a.tocsr(),rhs),1e-40)

def pn(g,phi,nref,pref,vg,vd):
 a=g.lap.tolil();rhs=np.zeros(g.N)
 for k in g.gate:a[k,k]+=g.gatec;rhs[k]+=g.gatec*bg(vg)
 a=a.tocsr();phi=phi.copy();phi[g.bound]=g.fixed(vd);ref=phi.copy()
 for _ in range(40):
  u=np.clip((phi-ref)/vt,-40,40);n=nref*np.exp(u);p=pref*np.exp(-u)
  res=a@phi-rhs-q*(g.dop+p-n);res[g.bound]=phi[g.bound]-g.fixed(vd)
  jac=(a+diags(q*(n+p)/vt)).tolil()
  for k in g.bound:jac.rows[k]=[int(k)];jac.data[k]=[1.]
  change=np.clip(spsolve(jac.tocsr(),-res),-.06,.06)
  phi+=change;phi[g.bound]=g.fixed(vd)
  if np.max(np.abs(change))<2e-6:break
 u=np.clip((phi-ref)/vt,-40,40)
 return phi,nref*np.exp(u),pref*np.exp(-u)

def equilibrium(g,vg):
 a=g.lap.tolil();rhs=np.zeros(g.N)
 for k in g.gate:a[k,k]+=g.gatec;rhs[k]+=g.gatec*bg(vg)
 for k in g.bound:a.rows[k]=[int(k)];a.data[k]=[1.]
 rhs[g.bound]=g.fixed(0)
 phi=spsolve(a.tocsr(),rhs);n=np.full(g.N,ni);p=np.full(g.N,ni)
 for _ in range(90):
  new,n,p=pn(g,phi,n,p,vg,0)
  err=np.max(np.abs(new-phi));phi=new
  if err<1e-5:break
 return phi,n,p

def solve(g,vg,vd,old=None,max_iter=100):
 phi,n,p=equilibrium(g,vg) if old is None else tuple(v.copy() for v in old)
 ok=False;err=np.inf
 for it in range(1,max_iter+1):
  nn=cont(g,phi,True);pp=cont(g,phi,False)
  new,nnew,pnew=pn(g,phi,nn,pp,vg,vd)
  err=np.max(np.abs(new-phi));phi=.7*phi+.3*new;n=.7*n+.3*nnew;p=.7*p+.3*pnew
  if not np.all(np.isfinite(phi)):break
  if err<3e-4 and it>5:ok=True;break
 return (phi,cont(g,phi,True),cont(g,phi,False)),ok,it,err

def currents(g,state):
 phi,n,p=state;arr=[]
 for i in range(round(50/g.step),round(100/g.step)-1):
  a=np.arange(g.nz)*g.nx+i;b=a+1;delta=(phi[b]-phi[a])/vt
  jn=q*mu_n*vt/g.h*(n[a]*bern(-delta)-n[b]*bern(delta))
  jp=q*mu_p*vt/g.h*(p[a]*bern(delta)-p[b]*bern(-delta))
  arr.append(np.sum(jn+jp)*g.h*1e-4)
 arr=np.array(arr)
 return np.mean(arr),np.ptp(arr)/max(abs(np.mean(arr)),1e-30)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--step',type=float,default=5);ap.add_argument('--quick',action='store_true');ap.add_argument('--max-iter',type=int,default=100)
 args=ap.parse_args();g=Grid(args.step);out=Path(__file__).resolve().parent
 vgs=np.array([0,.5,1.]) if args.quick else np.linspace(0,1,11)
 vds=np.array([0,.05,.1]) if args.quick else np.linspace(0,.5,11)
 records=[];outputs=[];profiles={};potential=None
 header='Vg_V,Vd_V,Id_A_per_um,converged,iterations,potential_step_V,current_spread'
 def checkpoint():
  if records:np.savetxt(out/'Han_HW17_Python_IDVG.csv',records,delimiter=',',header=header,comments='')
  if outputs:np.savetxt(out/'Han_HW17_Python_IDVD.csv',outputs,delimiter=',',header=header,comments='')
  if records:
   fig,ax=plt.subplots(figsize=(7,4.5))
   for v in sorted(set(r[1] for r in records)):
    z=np.array([r for r in records if r[1]==v]);ax.plot(z[:,0],z[:,2]*1e6,'o-',label=f'Vd={v:g} V')
   ax.set(xlabel='Vg (V)',ylabel='Id (uA/um)',title=f'IDVG - {args.step:g} nm grid');ax.grid(True);ax.legend();fig.tight_layout();fig.savefig(out/'Han_HW17_Python_IDVG.png',dpi=160);plt.close(fig)
  if outputs:
   fig,ax=plt.subplots(figsize=(7,4.5))
   for v in sorted(set(r[0] for r in outputs)):
    z=np.array([r for r in outputs if r[0]==v]);ax.plot(z[:,1],z[:,2]*1e6,'o-',label=f'Vg={v:g} V')
   ax.set(xlabel='Vd (V)',ylabel='Id (uA/um)',title=f'IDVD - {args.step:g} nm grid');ax.grid(True);ax.legend();fig.tight_layout();fig.savefig(out/'Han_HW17_Python_IDVD.png',dpi=160);plt.close(fig)

 for vd in [.05,.1]:
  old=None
  for vg in vgs:
   state,ok,it,err=solve(g,float(vg),vd,old,args.max_iter)
   cur,spread=currents(g,state) if ok else (np.nan,np.nan)
   records.append([vg,vd,cur,int(ok),it,err,spread]);checkpoint();print('IDVG',vg,vd,cur*1e6,ok,flush=True)
   if ok:old=state
   if ok and abs(vg-1)<1e-9:profiles[vd]=state[0].reshape(g.nz,g.nx)[0].copy()
   if ok and abs(vg-1)<1e-9 and vd==.05:potential=state[0].reshape(g.nz,g.nx)
 for vg in [.5,.8,1.]:
  old=None
  for vd in vds:
   if vd==0:
    outputs.append([vg,0.,0.,1,0,0.,0.]);checkpoint()
    print('IDVD',vg,0.,0.,True,'(zero-bias boundary)',flush=True)
    continue
   state,ok,it,err=solve(g,vg,float(vd),old,args.max_iter)
   cur,spread=currents(g,state) if ok else (np.nan,np.nan)
   outputs.append([vg,vd,cur,int(ok),it,err,spread]);checkpoint();print('IDVD',vg,vd,cur*1e6,ok,flush=True)
   if ok:old=state
 header='Vg_V,Vd_V,Id_A_per_um,converged,iterations,potential_step_V,current_spread'
 np.savetxt(out/'Han_HW17_Python_IDVG.csv',records,delimiter=',',header=header,comments='')
 np.savetxt(out/'Han_HW17_Python_IDVD.csv',outputs,delimiter=',',header=header,comments='')
 for name,data,group,xcol in [('IDVG',records,1,0),('IDVD',outputs,0,1)]:
  fig,ax=plt.subplots(figsize=(7,4.5))
  for v in sorted(set(r[group] for r in data)):
   z=np.array([r for r in data if r[group]==v]);ax.plot(z[:,xcol],z[:,2]*1e6,'o-',label=f'{"Vd" if group==1 else "Vg"}={v:g} V')
  ax.set(xlabel='Vg (V)' if group==1 else 'Vd (V)',ylabel='Id (uA/um)',title=f'{name} - {args.step:g} nm grid')
  ax.grid(True);ax.legend();fig.tight_layout();fig.savefig(out/f'Han_HW17_Python_{name}.png',dpi=180);plt.close(fig)
 if profiles:
  fig,ax=plt.subplots(figsize=(8,4.5))
  for vd,z in profiles.items():ax.plot(g.x,z,label=f'Vg=1 V, Vd={vd:g} V')
  ax.axvspan(50,100,color='gray',alpha=.12,label='Gate region')
  ax.set(xlabel='x (nm)',ylabel='Top silicon potential (V)',title=f'Surface potential (z={args.step/2:g} nm)')
  ax.grid(True);ax.legend();fig.tight_layout();fig.savefig(out/'Han_HW17_Python_surface_potential.png',dpi=180);plt.close(fig)
 if potential is not None:
  fig,ax=plt.subplots(figsize=(9,5))
  cs=ax.contourf(g.x,g.z,potential,levels=50,cmap='viridis');fig.colorbar(cs,ax=ax,label='Potential (V)')
  ax.set(xlabel='x (nm)',ylabel='z (nm)',title=f'2D potential at Vg=1 V, Vd=0.05 V ({args.step:g} nm mesh)')
  ax.invert_yaxis();ax.set_aspect('equal',adjustable='box');fig.tight_layout();fig.savefig(out/'Han_HW17_Python_potential_2D.png',dpi=180);plt.close(fig)
  np.savetxt(out/'Han_HW17_Python_potential_2D.csv',potential,delimiter=',')
if __name__=='__main__':main()
