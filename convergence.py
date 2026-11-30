from model import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json
G=dict(s0=4.1,L=20.,gamma=5.,b1=.9,Toptg2=24.)
cases={'baseline':{},'chaotic_g':G,'b1_1.1':{**G,'b1':1.1},'alpha_2.2':{**G,'alpha':2.2}}
def calc(t):
 name,dt,dur,initial=t
 y,l,e=simulate(params(cases[name]),y0=np.array(initial,dtype=float),transient=5000.,duration=dur,dt=dt,sample_dt=.5,lle=True)
 return dict(case=name,dt=dt,transient=5000,duration=dur,initial=initial,lle=float(l),mean=y.mean(0).tolist(),min=y.min(0).tolist(),max=y.max(0).tolist())
if __name__=='__main__':
 tasks=[(n,dt,d,[10,2,5]) for n in cases for dt,d in [(.05,10000.),(.025,10000.),(.025,20000.)]]
 tasks += [(n,.025,10000.,y) for n in ['chaotic_g','b1_1.1','alpha_2.2'] for y in [[5,1,10],[15,3,20]]]
 results=[]
 with ProcessPoolExecutor(2) as ex:
  for f in as_completed([ex.submit(calc,t) for t in tasks]):
   r=f.result();results.append(r);print(r,flush=True);Path('outputs/convergence.json').write_text(json.dumps(results,indent=2))
