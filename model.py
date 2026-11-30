"""Autonomous PZF model and deterministic RK4/variational integrator."""
import numpy as np
from numba import njit
BASE=dict(T=24.,s0=3.7,Toptg1=32.,sigmaT=4.,L=40.,beta=.03,gamma=11.5,m10=.08,AE1=.45,n1=.3,dTmax=.5,Tmaxd=30.,sigmad=6.,b1=2.05,b2=2.2,b3=.7,k=.5,Toptg2=25.,delta=4.,alpha=1.,phi=.3,A=.7,b4=.5,m20=.08,AE2=.55,n2=.5)
NAMES=list(BASE)
def params(changes=None, overrides=None):
 p=BASE.copy();p.update(changes or {})
 T=p['T']; rates=dict(s=p['s0']*np.exp(-.5*((T-p['Toptg1'])/p['sigmaT'])**2),S=1/(1+np.exp(p['k']*(T-p['Toptg2']))),d=p['dTmax']*np.exp(-.5*((T-p['Tmaxd'])/p['sigmad'])**2),m1=p['m10']*np.exp(-p['AE1']/(p['n1']*T)),m2=p['m20']*np.exp(-p['AE2']/(p['n2']*T)))
 rates.update(overrides or {})
 return np.array([rates['s'],p['L'],p['b1'],p['b2'],p['beta'],p['gamma'],rates['m1'],rates['d'],p['b3'],1-rates['S'],p['delta']+p['alpha']*p['phi']*p['A'],p['phi']*p['A'],p['b4'],rates['m2']])
@njit(cache=True)
def rhs(y,p):
 P,Z,F=y[:3];s,L,b1,b2,beta,gamma,m1,d,b3,h,D,a,b4,m2=p
 q=beta*P*P+gamma;r=D+Z
 return np.array([s*P*(1-P/L)-b1*P*Z/q,b2*P*Z/q-m1*Z-d*Z*Z-b3*h*Z*F/r,b4*h*(Z+a)*F/r-m2*F])
@njit(cache=True)
def jac(y,p):
 P,Z,F=y[:3];s,L,b1,b2,beta,gamma,m1,d,b3,h,D,a,b4,m2=p
 q=beta*P*P+gamma;r=D+Z
 return np.array([[s*(1-2*P/L)-b1*Z*(gamma-beta*P*P)/q**2,-b1*P/q,0.], [b2*Z*(gamma-beta*P*P)/q**2,b2*P/q-m1-2*d*Z-b3*h*F*D/r**2,-b3*h*Z/r], [0.,b4*h*F*(D-a)/r**2,b4*h*(Z+a)/r-m2]])
@njit(cache=True)
def aug(y,p):
 out=np.empty(6);out[:3]=rhs(y,p);out[3:]=jac(y,p)@y[3:];return out
@njit(cache=True)
def step(y,p,dt,variational=False):
 if variational:
  k1=aug(y,p);k2=aug(y+dt*k1/2,p);k3=aug(y+dt*k2/2,p);k4=aug(y+dt*k3,p)
 else:
  k1=rhs(y,p);k2=rhs(y+dt*k1/2,p);k3=rhs(y+dt*k2/2,p);k4=rhs(y+dt*k3,p)
 return y+dt*(k1+2*k2+2*k3+k4)/6
@njit(cache=True)
def simulate(p,y0=np.array([10.,2.,5.]),transient=2000.,duration=2000.,dt=.05,sample_dt=.5,lle=False):
 n0=round(transient/dt);n=round(duration/dt);stride=round(sample_dt/dt);renorm=round(1/dt)
 y=np.empty(6 if lle else 3);y[:3]=y0
 if lle:y[3:]=np.array([1.,1.,1.])/np.sqrt(3)
 out=np.empty((n//stride+1,3));out[0]=y[:3];ls=0.;acc=0.;j=0
 for i in range(n0+n):
  y=step(y,p,dt,lle)
  if not np.all(np.isfinite(y)) or np.max(y[:3])>1.e12 or np.min(y[:3])<0:
   return out[:j+1]*np.nan,np.nan,y[:3]
  if lle and (i+1)%renorm==0:
   norm=np.linalg.norm(y[3:]); y[3:]/=norm
   if i>=n0:ls+=np.log(norm);acc+=1.
  if i+1==n0:out[0]=y[:3]
  if i>=n0 and (i+1-n0)%stride==0:
   j+=1;out[j]=y[:3]
 return out[:j+1],ls/(acc*renorm*dt) if lle else np.nan,y[:3]
CHAOS=dict(s0=4.5,L=20.,gamma=5.,m10=.1,Toptg2=24.,b4=1.1,b1=.9)
