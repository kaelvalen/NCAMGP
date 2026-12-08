# Regenerates figs/*.pdf from NCAMGP run data. Usage: python make_figs.py <path-to-NCAMGP-repo>
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os, sys
ROOT=(sys.argv[1] if len(sys.argv)>1 else '..').rstrip('/')+'/'  # NCAMGP repo root
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'figs')+'/'
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
 'font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':7.5,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5,
 'axes.linewidth':0.6,'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2,'ytick.major.size':2,
 'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'pdf.fonttype':42})
C={'mu1':'#1f5fbf','mu0':'#d1561f'}; L={'mu1':r'mutation ($\mu=0.05$)','mu0':r'control ($\mu=0$)'}
COL=3.5; WIDE=7.16
def runs(name='life2l'):
    out=[]
    for cond,seeds in (('mu1',range(8)),('mu0',range(4))):  # batch B: 8 mutational seeds, 4 controls
        for s in seeds:
            h=pd.read_csv(f'{ROOT}runs/{name}_{cond}_s{s}/history.csv')
            h['fis_pc']=h.fission_self*100/h.n_org.where(h.n_org>0)  # per individual per 1000 steps (track_every=10)
            out.append((cond,s,h))
    return out
R=runs()
# ---- time series (full width, 1x4)
panels=[('n_org','individuals'),('mean_area','mean body size (cells)'),('speed','speed (cells/step)'),('fis_pc','fissions / indiv. / 1000 steps')]
fig,axes=plt.subplots(1,4,figsize=(WIDE,1.55))
for ax,(col,lab) in zip(axes,panels):
    for cond in ('mu1','mu0'):
        df=pd.concat([h.set_index('t')[col].rolling(50,min_periods=1).mean() for c,s,h in R if c==cond],axis=1)
        m=df.mean(axis=1); se=df.std(axis=1)/np.sqrt(df.shape[1])
        ax.plot(df.index/1000,m,color=C[cond],lw=1.0,label=L[cond]); ax.fill_between(df.index/1000,m-se,m+se,color=C[cond],alpha=.25,lw=0)
    ax.axvline(50,color='0.4',ls='--',lw=0.6); ax.set_title(lab,pad=3); ax.set_xlabel(r'step ($\times10^3$)')
    ax.set_xlim(0,100)
axes[2].set_ylim(0,0.15); axes[3].set_ylim(0,3)
axes[0].legend(frameon=False,loc='lower right',handlelength=1.2)
fig.tight_layout(pad=0.3,w_pad=0.8); fig.savefig(OUT+'timeseries.pdf'); plt.close(fig)
# ---- snapshots 2x3
steps=(5000,50000,100000)
fig,axes=plt.subplots(2,3,figsize=(COL,2.42))
for r,cond in enumerate(('mu0','mu1')):
    for c,t in enumerate(steps):
        ax=axes[r,c]; ax.imshow(np.repeat(np.repeat(plt.imread(f'{ROOT}runs/life2l_{cond}_s0/snap_{t:06d}.png'),2,0),2,1),interpolation='none')  # >=600 dpi embedded (MIT Press), no resampling
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color('0.5')
        if r==0: ax.set_title(f'$t$ = {t//1000}k',pad=2)
        if c==0: ax.set_ylabel('control' if cond=='mu0' else 'mutation')
fig.tight_layout(pad=0.2,w_pad=0.3,h_pad=0.3); fig.savefig(OUT+'snapshots.pdf'); plt.close(fig)
# ---- Price
df=pd.read_csv(ROOT+'analysis/price_life2l.csv')
fig,ax=plt.subplots(figsize=(COL,1.55))
for col,color,lab in [('sel_u','#1f5fbf','selection between individuals'),('tr_u','#d1561f','transmission (within bodies)')]:
    curves=[]
    for s,d in df.groupby('seed'):
        cs=d.set_index('t')[col].cumsum()
        curves.append(cs)
        ax.plot(cs.index/1000,cs.values,color=color,lw=0.55,alpha=.35)
    mean_cs=pd.concat(curves,axis=1).mean(axis=1)
    ax.plot(mean_cs.index/1000,mean_cs.values,color=color,lw=1.4,label=lab)
ax.axvline(50,color='0.4',ls='--',lw=0.6); ax.set_xlabel(r'step ($\times10^3$)'); ax.set_ylabel(r'cumulative $\Delta\bar g\cdot u$')
ax.set_xlim(0,100); ax.legend(frameon=False,loc='lower right')
fig.tight_layout(pad=0.3); fig.savefig(OUT+'price.pdf'); plt.close(fig)
# ---- garden
d=pd.read_csv(ROOT+'experiments/results/y5_garden.csv')
if os.path.exists(ROOT+'experiments/results/y5_garden_A.csv'):  # batch A sources: own strata, ancestor only once
    a=pd.read_csv(ROOT+'experiments/results/y5_garden_A.csv'); a=a[a.group!='ata'].assign(gid=a.gid+1000,src=a.src+4)
    d=pd.concat([d,a],ignore_index=True)
d['fis_pc']=d.fission_self/d.n_org.where(d.n_org>0)
g=d[~d.extinct].groupby(['gid','group'])[['mean_area','speed','fis_pc','R']].mean().reset_index()
GC={'ata':('ancestor','0.3'),'evrim':('evolved','#1f5fbf'),'rastgele':('random','#d1561f')}
cols=[('mean_area','body size (cells)',True),('speed','speed (cells/step)',False),('fis_pc','fissions / indiv. / 1000 st.',False),('R',r'mean resource $R$',False)]
fig,axes=plt.subplots(1,4,figsize=(COL,1.45))
for ax,(c,lab,log) in zip(axes,cols):
    for x,(grp,(nm,col)) in enumerate(GC.items()):
        v=g[g.group==grp][c]; ax.scatter(np.full(len(v),x)+np.linspace(-.13,.13,len(v)),v,color=col,s=5,zorder=3,lw=0)
        ax.hlines(v.mean(),x-.28,x+.28,color=col,lw=1.1)
    ax.set_xticks(range(3),['anc.','evo.','rand.']); ax.set_title(lab,fontsize=6.3,pad=2); ax.set_xlim(-.5,2.5)
    if log: ax.set_yscale('log')
fig.tight_layout(pad=0.2,w_pad=0.35); fig.savefig(OUT+'garden.pdf'); plt.close(fig)
print('ok')
# ---- direct competition (journal version)
c=pd.read_csv(ROOT+'experiments/results/y6_compete.csv')
alone=pd.read_csv(ROOT+'experiments/results/y5_garden.csv').query("group=='ata'")
alone=(alone.coverage*alone['t'].map(lambda _:128*128)).values  # ancestor alone: living cells over the last 5k steps
mixes=[(1,5),(3,3),(5,1)]
fig,axes=plt.subplots(1,2,figsize=(COL,1.6))
for x,(ne,na) in enumerate(mixes):
    m=c[c.n_evo==ne]; src=m.groupby(['ref','src']).evo_share.mean()
    axes[0].scatter(np.full(len(src),x)+np.linspace(-.15,.15,len(src)),src,color='#1f5fbf',s=6,lw=0,zorder=3)
    axes[0].hlines(ne/6,x-.3,x+.3,color='0.4',ls='--',lw=0.7)
    a=m.anc_cells_end.values; axes[1].scatter(np.full(len(a),x)+np.linspace(-.25,.25,len(a)),a+1,color='#d1561f',s=4,lw=0,zorder=3)
for ax in axes: ax.set_xticks(range(3),[f'{ne}+{na}' for ne,na in mixes]); ax.set_xlabel('evolved + ancestral founders'); ax.set_xlim(-.5,2.5)
axes[0].set_ylim(0,1.05); axes[0].set_ylabel('evolved share of cells')
axes[1].set_yscale('log'); axes[1].axhspan(alone.min(),alone.max(),color='0.85',lw=0,zorder=0)
axes[1].set_ylabel('ancestral cells + 1 (end)')
fig.tight_layout(pad=0.3,w_pad=1.0); fig.savefig(OUT+'compete.pdf'); plt.close(fig)
print('ok compete')
