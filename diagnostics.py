from model import *
from pathlib import Path
import json
G=dict(s0=4.1,L=20.,gamma=5.,b1=.9,Toptg2=24.)
OUT=Path('outputs')
for name,p in [('chaotic_g',G),('b1_1.1',{**G,'b1':1.1}),('alpha_2.2',{**G,'alpha':2.2})]:
 y,l,e=simulate(params(p),transient=5000.,duration=10000.,dt=.025,sample_dt=.1,lle=True)
 np.savez_compressed(OUT/f'diagnostic_{name}.npz',y=y,dt=.1,transient=5000.,lle=l,parameters=json.dumps(p))
 print(name,l,flush=True)
# Representative finite-window sensitivity integration checks.
inputs=np.load(OUT/'lhs_inputs.npz')['samples'];checks=[]
for i in range(0,1000,50):
 p=params(dict(zip(NAMES,inputs[i])))
 for dt in [.1,.05]:
  y,_,_=simulate(p,transient=2000.,duration=1000.,dt=dt,sample_dt=.5)
  checks.append(dict(row=i,dt=dt,mean=float(np.trapezoid(y[:,2],dx=.5)/1000)))
(OUT/'sensitivity_step_checks.json').write_text(json.dumps(checks,indent=2))
# Multiple initial states for baseline convergence.
for i,initial in enumerate([[5,1,5],[10,2,5],[35,5,40],[60,10,60]]):
 y,_,_=simulate(params(),y0=np.array(initial,dtype=float),transient=0.,duration=5000.,dt=.05,sample_dt=.5)
 np.savez_compressed(OUT/f'baseline_start_{i}.npz',y=y,dt=.5,initial=initial)
