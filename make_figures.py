"""Generate publication JPG/PDF figures from computed outputs."""
import json,csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,t as student_t
from scipy.signal import welch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from model import NAMES
OUT=Path('outputs');FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
R=json.loads((OUT/'all_results.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':13,'axes.titlesize':12,'xtick.labelsize':11,'ytick.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':400,'pdf.fonttype':42,'axes.linewidth':.7})
colors=['#146B78','#D47C22','#7852A1'];species=['P','Z','F']
def save(fig,name):
 fig.savefig(FIG/(name+'.jpg'),dpi=400,bbox_inches='tight',pil_kwargs={'quality':97})
 fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def clean(ax):
 ax.tick_params(direction='out',length=3);ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
# Explicit tabular numeric output for every curve.
for kind in ['b1','alpha','T','s','S','d','m2']:
 rows=sorted([r for r in R if r['kind']==kind],key=lambda r:r['value'])
 with (OUT/f'sweep_{kind}.csv').open('w') as f:
  w=csv.writer(f);w.writerow([kind]+[f'{a}_{b}' for a in ['min','max','mean'] for b in species]+['LLE'])
  for r in rows:w.writerow([r['value']]+r['min']+r['max']+r['mean']+[r['lle']])
# Published figure 2: PRCC plus variance-based total effects, same outcome/window.
x=np.load(OUT/'lhs_inputs.npz')['samples'];sr=sorted([r for r in R if r['kind']=='sensitivity'],key=lambda r:r['i']);y=np.array([r['mean'] for r in sr]);rx=np.apply_along_axis(rankdata,0,x);ry=rankdata(y)
pr=[];res=[];df=len(y)-x.shape[1]-1
for j,n in enumerate(NAMES):
 others=np.column_stack([np.ones(len(y)),np.delete(rx,j,axis=1)])
 xr=rx[:,j]-others@np.linalg.lstsq(others,rx[:,j],rcond=None)[0]
 yr=ry-others@np.linalg.lstsq(others,ry,rcond=None)[0]
 r=np.corrcoef(xr,yr)[0,1];p=2*student_t.sf(abs(r)*np.sqrt(df/(1-r*r)),df)
 order=np.argsort(xr);bins=np.array_split(order,10);bx=np.array([xr[b].mean() for b in bins]);by=np.array([yr[b].mean() for b in bins]);rev=int(np.sum(np.diff(by)*np.sign(r)<0))
 pr.append(dict(parameter=n,prcc=float(r),p_approx=float(p),decile_reversals=rev));res.append((xr,yr,bx,by))
(OUT/'prcc.json').write_text(json.dumps(pr,indent=2))
with (OUT/'lhs_outputs.csv').open('w') as f:
 w=csv.writer(f);w.writerow(NAMES+['mean_F_2000_3000']);w.writerows(np.column_stack([x,y]))
sob=json.loads((OUT/'sobol_indices.json').read_text());order=np.argsort([s['total'] for s in sob]);fig,axs=plt.subplots(1,2,figsize=(9,9),sharey=True,layout='constrained')
ix=np.arange(len(NAMES));vals=np.array([p['prcc'] for p in pr])[order]
axs[0].barh(ix,vals,color=np.where(vals>0,colors[0],colors[1]));axs[0].axvline(0,c='.4',lw=.8);axs[0].set(xlabel='Partial rank correlation',yticks=ix,yticklabels=np.array([r'$T$',r'$s_0$',r'$T_{\mathrm{optg1}}$',r'$\sigma_T$',r'$L$',r'$\beta$',r'$\gamma$',r'$m_{10}$',r'$A_{E1}$',r'$n_1$',r'$d_{\mathrm{Tmax}}$',r'$T_{\mathrm{maxd}}$',r'$\sigma_d$',r'$b_1$',r'$b_2$',r'$b_3$',r'$k$',r'$T_{\mathrm{optg2}}$',r'$\delta$',r'$\alpha$',r'$\phi$',r'$A$',r'$b_4$',r'$m_{20}$',r'$A_{E2}$',r'$n_2$'])[order],title='(a) Descriptive rank associations',xlim=(-1,1))
tot=np.array([s['total'] for s in sob])[order];lo=np.array([s['lower'] for s in sob])[order];hi=np.array([s['upper'] for s in sob])[order]
axs[1].barh(ix,tot,color=colors[2]);axs[1].errorbar(tot,ix,xerr=[np.maximum(tot-lo,0),np.maximum(hi-tot,0)],fmt='none',ecolor='.2',lw=.7,capsize=2);axs[1].set(xlabel='Total-order variance index',title='(b) Jansen estimates and 95% intervals');save(fig,'PRCC_F_latest_final')
# Residual diagrams are supplementary reproducibility diagnostics only.
fig,axs=plt.subplots(7,4,figsize=(13,17),layout='constrained')
for j,ax in enumerate(axs.flat):
 if j>=len(NAMES):ax.axis('off');continue
 xr,yr,bx,by=res[j];ax.scatter(xr,yr,s=1,alpha=.15,color=colors[0]);ax.plot(bx,by,c=colors[1]);ax.set_title(NAMES[j]);ax.tick_params(labelsize=7)
fig.supxlabel('Residual input rank');fig.supylabel('Residual output rank');fig.savefig(OUT/'prcc_residual_diagnostics.pdf');plt.close(fig)
# Fig3 numerical convergence from specified starts, not global theorem verification.
fig=plt.figure(figsize=(6.2,4.8),layout='constrained');ax=fig.add_subplot(projection='3d')
for i in range(4):
 data=np.load(OUT/f'baseline_start_{i}.npz');yy=data['y'];init=data['initial'];ax.plot(*yy.T,lw=.7,label=f'({init[0]}, {init[1]}, {init[2]})');ax.scatter(*yy[0],s=18)
ax.scatter(28.5831303,2.5105414,23.1348719,c='black',s=35,marker='*',label='Coexistence equilibrium');ax.set(xlabel='P',ylabel='Z',zlabel='F');ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.02,1.0),borderaxespad=0);ax.set_zlabel('');ax.text2D(.94,.62,'F',transform=ax.transAxes,fontsize=13);ax.view_init(24,-55);save(fig,'Global_stability')
# Figs4/5 reuse original filenames and panel order a,b,c,d,e,f,g.
ids=[0,1,2,5,4,3,7]
for i,fn in enumerate(ids):
 d=np.load(OUT/f'case_{i}.npz');yy=d['y'];dt=float(d['dt']);t=3000+np.arange(len(yy))*dt
 if i<2:
  tr=np.load(OUT/f'case_{i}_transient.npz');yt=tr['y'];tt=np.arange(len(yt))*float(tr['dt'])
 else:yt=yy[-5001:];tt=t[-5001:]
 fig,ax=plt.subplots(figsize=(3.1,2.6),layout='constrained')
 for j,sp in enumerate(species):ax.plot(tt,yt[:,j],lw=.8,color=colors[j],label=sp)
 ax.set(xlabel='Time (year)',ylabel='Biomass density');ax.legend(fontsize=9,ncol=3,loc='lower center',bbox_to_anchor=(0.5,1.02),handlelength=1,columnspacing=.6,frameon=False);clean(ax);save(fig,f'3TimeSeries{fn}')
 fig=plt.figure(figsize=(3.1,2.8),layout='constrained');ax=fig.add_subplot(projection='3d')
 if i<2:yp=yt
 else:yp=yy[-10001:]
 ax.plot(*yp.T,color=colors[0],lw=.55);ax.set(xlabel='P',ylabel='Z',zlabel='F');ax.tick_params(labelsize=12,pad=0);ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3));ax.zaxis.set_major_locator(MaxNLocator(3));ax.xaxis.labelpad=0;ax.yaxis.labelpad=0;ax.zaxis.labelpad=0;ax.set_zlabel('');ax.text2D(.94,.62,'F',transform=ax.transAxes,fontsize=13);ax.view_init(25,-55);save(fig,f'3Phase_Portrait{fn}')
# Figs6--10 independent envelope experiments.
for kind,suffix,label in [('T','T_mlb','T (Celsius)'),('s','ssT',r'$s$ (year$^{-1}$)'),('S','ST',r'$S$'),('d','ddT',r'$d$'),('m2','mm2T',r'$m_2$ (year$^{-1}$)')]:
 rows=sorted([r for r in R if r['kind']==kind],key=lambda r:r['value']);xx=[r['value'] for r in rows]
 for j,sp in enumerate(species):
  fig,ax=plt.subplots(figsize=(3.1,2.6),layout='constrained')
  ax.plot(xx,[r['max'][j] for r in rows],color=colors[0],lw=1.1,label='Maximum');ax.plot(xx,[r['min'][j] for r in rows],color=colors[1],lw=1.1,label='Minimum');ax.set(xlabel=label,ylabel=sp);clean(ax)
  if j==0:ax.legend(fontsize=9,loc='best',handlelength=1)
  save(fig,f'Bifurcation_{sp}_vs_{suffix}')
# Figs11/12 show maxima and LLE from exactly the same trajectories on common x axis.
for kind,name in [('b1','Bifurcation_b1_Local'),('alpha','Bifurcation_alpha_local')]:
 rows=sorted([r for r in R if r['kind']==kind],key=lambda r:r['value']);xx=np.array([r['value'] for r in rows]);fig,axs=plt.subplots(4,1,figsize=(7.1,7.7),sharex=True,layout='constrained')
 for j,ax in enumerate(axs[:3]):
  for r in rows:
   peaks=r['peaks'][j];ax.scatter(np.full(len(peaks),r['value']),peaks,s=.5,color=colors[j],rasterized=True)
  ax.set_ylabel(species[j]+' maxima');ax.yaxis.set_major_locator(MaxNLocator(4))
 ax=axs[3];ax.plot(xx,[r['lle'] for r in rows],c='black',lw=.75);ax.axhspan(-.001,.001,color='.9',label=r'$|\widehat\lambda|\leq10^{-3}$');ax.axhline(0,c='.4',lw=.6);ax.set(xlabel=r'$b_1$' if kind=='b1' else r'$\alpha$',ylabel=r'Finite-time LLE');ax.legend(fontsize=9,loc='upper right');save(fig,name)
# Figs13/14: Poincare and power spectra for chaotic and periodic examples.
for other,filename in [('b1_1.1','LLE_For_chaos_vs_b1_latest'),('alpha_2.2','LLE_For_chaos_vs_alpha')]:
 fig,axs=plt.subplots(2,2,figsize=(7.2,5.7),layout='constrained')
 for k,name in enumerate(['chaotic_g',other]):
  d=np.load(OUT/f'diagnostic_{name}.npz');yy=d['y'];dt=float(d['dt']);idx=np.where((yy[:-1,0]<12)&(yy[1:,0]>=12))[0];w=(12-yy[idx,0])/(yy[idx+1,0]-yy[idx,0]);points=yy[idx]+w[:,None]*(yy[idx+1]-yy[idx]);axs[0,k].scatter(points[:,1],points[:,2],s=7,c=colors[k]);axs[0,k].set(xlabel='Z at upward P = 12 crossing',ylabel='F at crossing',title=['(a) '+r'$b_1=0.9,\ \alpha=1$', '(b) '+(r'$b_1=1.1,\ \alpha=1$' if other=='b1_1.1' else r'$b_1=0.9,\ \alpha=2.2$')][k]);clean(axs[0,k]);axs[0,k].set(xlim=(.8,2.4),ylim=(33,43.5))
  freq,power=welch(yy[:,2],fs=1/dt,nperseg=8192);axs[1,k].semilogy(freq[1:],power[1:],color=colors[k],lw=.7);axs[1,k].set(xlim=(0,.3),xlabel='Frequency (year'+r'$^{-1}$'+')',ylabel='Fish spectral density',title=['(c) Aperiodic example','(d) Periodic example'][k]);np.savetxt(OUT/f'poincare_{name}.csv',points,delimiter=',',header='P,Z,F',comments='')
 save(fig,filename)
# Human-readable numerical digest for manuscript author.
summary={'prcc_top':sorted(pr,key=lambda p:abs(p['prcc']),reverse=True)[:8],'sobol_top':sorted(sob,key=lambda p:p['total'],reverse=True)[:8],'robustness':{'n':64,'above_0.001':sum(r['lle']>.001 for r in R if r['kind']=='robustness')}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
