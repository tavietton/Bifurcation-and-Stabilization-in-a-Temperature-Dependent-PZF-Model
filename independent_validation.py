"""Independent DOP853 checks of the autonomous PZF model.

Run beside model.py: python independent_validation.py
Outputs independent_validation.json; no figures or manuscript files are modified.
The differential equations and Jacobian below are implemented independently of
model.py. Only the comparison check imports the production implementation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import solve_ivp

DEFAULTS=dict(T=24.,s0=3.7,Toptg1=32.,sigmaT=4.,L=40.,beta=.03,gamma=11.5,
 m10=.08,AE1=.45,n1=.3,dTmax=.5,Tmaxd=30.,sigmad=6.,b1=2.05,b2=2.2,b3=.7,
 k=.5,Toptg2=25.,delta=4.,alpha=1.,phi=.3,A=.7,b4=.5,m20=.08,AE2=.55,n2=.5)

def independent_parameters(changes):
 p=DEFAULTS|changes;T=p['T']
 p.update(s=p['s0']*np.exp(-(T-p['Toptg1'])**2/(2*p['sigmaT']**2)),
  d=p['dTmax']*np.exp(-(T-p['Tmaxd'])**2/(2*p['sigmad']**2)),
  h=1-1/(1+np.exp(p['k']*(T-p['Toptg2']))),
  m1=p['m10']*np.exp(-p['AE1']/(p['n1']*T)),
  m2=p['m20']*np.exp(-p['AE2']/(p['n2']*T)))
 return p

def independent_rhs(x,p):
 P,Z,F=x;D=p['beta']*P*P+p['gamma'];C=p['delta']+p['alpha']*p['phi']*p['A']
 return np.array([P*(p['s']*(1-P/p['L'])-p['b1']*Z/D),
  Z*(p['b2']*P/D-p['m1']-p['d']*Z-p['b3']*p['h']*F/(C+Z)),
  F*(p['b4']*p['h']*(Z+p['phi']*p['A'])/(C+Z)-p['m2'])])

def independent_jacobian(x,p):
 P,Z,F=x;be=p['beta'];D=be*P*P+p['gamma'];C=p['delta']+p['alpha']*p['phi']*p['A'];h=p['h'];q=p['phi']*p['A']
 return np.array([[p['s']*(1-2*P/p['L'])-p['b1']*Z*(p['gamma']-be*P*P)/D**2,-p['b1']*P/D,0],
  [p['b2']*Z*(p['gamma']-be*P*P)/D**2,p['b2']*P/D-p['m1']-2*p['d']*Z-p['b3']*h*F*C/(C+Z)**2,-p['b3']*h*Z/(C+Z)],
  [0,p['b4']*h*F*(C-q)/(C+Z)**2,p['b4']*h*(Z+q)/(C+Z)-p['m2']]])

def compare_implementations():
 from model import rhs,jac,params
 p=independent_parameters({});v=params();err=np.zeros(3)
 for x in np.random.default_rng(217).uniform(.1,40,(100,3)):
  production_jac=jac(x,v)
  finite_difference=np.column_stack([(rhs(x+np.eye(3)[j]*1e-5,v)-rhs(x-np.eye(3)[j]*1e-5,v))/2e-5 for j in range(3)])
  err=np.maximum(err,[np.max(np.abs(rhs(x,v)-independent_rhs(x,p))),
   np.max(np.abs(production_jac-independent_jacobian(x,p))),np.max(np.abs(production_jac-finite_difference))])
 return dict(seed=217,number_of_states=100,state_range=[.1,40],finite_difference_step=1e-5,
  rhs_max_abs_difference=float(err[0]),jacobian_max_abs_difference=float(err[1]),
  jacobian_finite_difference_max_abs_difference=float(err[2]))

def baseline_equilibrium():
 p=independent_parameters({});q=p['phi']*p['A'];C=p['delta']+p['alpha']*q
 Z=(p['m2']*C-p['b4']*p['h']*q)/(p['b4']*p['h']-p['m2'])
 roots=np.roots([p['s']*p['beta'],-p['s']*p['L']*p['beta'],p['s']*p['gamma'],p['L']*(p['b1']*Z-p['s']*p['gamma'])])
 results=[]
 for r in roots:
  if abs(r.imag)>1e-9 or not 0<r.real<p['L']:continue
  P=float(r.real);F=(C+Z)/(p['b3']*p['h'])*(p['b2']*P/(p['beta']*P*P+p['gamma'])-p['m1']-p['d']*Z)
  if F<=0:continue
  x=[P,float(Z),float(F)];e=np.linalg.eigvals(independent_jacobian(x,p))
  results.append(dict(equilibrium=x,residual_max_abs=float(np.max(np.abs(independent_rhs(x,p)))),
   eigenvalues_real_imag=[[float(z.real),float(z.imag)] for z in e]))
 return results

def independent_lle(changes,transient=3000,duration=5000):
 p=independent_parameters(changes);x=np.r_[[10.,2.,5.],np.ones(3)/np.sqrt(3)]
 def augmented(t,x):return np.r_[independent_rhs(x[:3],p),independent_jacobian(x[:3],p)@x[3:]]
 total=0.;last_half=0.
 for i in range(transient+duration):
  sol=solve_ivp(augmented,(0.,1.),x,method='DOP853',rtol=1e-10,atol=1e-12,max_step=.5)
  if not sol.success:raise RuntimeError(sol.message)
  x=sol.y[:,-1];norm=np.linalg.norm(x[3:]);x[3:]/=norm
  if i>=transient:total+=np.log(norm)
  if i>=transient+duration//2:last_half+=np.log(norm)
 return dict(parameter_overrides=changes,lle=float(total/duration),last_half_lle=float(last_half/(duration//2)),final_state=x[:3].tolist())

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',default='independent_validation.json');args=parser.parse_args()
 out=dict(versions=dict(numpy=np.__version__,scipy=scipy.__version__),
  comparison=compare_implementations(),baseline_equilibria=baseline_equilibrium(),
  settings=dict(method='DOP853',rtol=1e-10,atol=1e-12,max_step=.5,transient=3000,duration=5000,
   initial_state=[10,2,5],initial_tangent='(1,1,1)/sqrt(3)',renormalization_interval=1),cases={})
 e=dict(s0=4.5,L=20,gamma=5,m10=.1,Toptg2=24,b4=1.1)
 cases={'baseline':{},'caption_e':e|{'b1':.9},'caption_f':e|{'b1':1.1},'caption_g':dict(s0=4.1,L=20,gamma=5,b1=.9,Toptg2=24)}
 for name,ch in cases.items():
  out['cases'][name]=independent_lle(ch);Path(args.output).write_text(json.dumps(out,indent=2)+'\n');print(name,out['cases'][name]['lle'],flush=True)
