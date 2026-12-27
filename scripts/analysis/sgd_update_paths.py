"""Plot measured lengths of SGD updates and their effects on a fixed real probe.
Run from the repository root with an unused output path. No inference or cloud access.
"""
from pathlib import Path
import hashlib
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path('reports/20261114T001352Z-full-completion64-mixtures/generated/update-gradients-20261114')
out = Path(sys.argv[1])
files = json.loads((root / 'publication_manifest.json').read_text())['files']
def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

inputs = ['per_update.csv', 'test_trajectory.csv']
for name in inputs:
    assert checksum(root / name) == files[name]['sha256']
data, test = [pd.read_csv(root / name, float_precision='round_trip') for name in inputs]
assert data.probe_identity.nunique() == 1 and (data.learning_rate == .01).all()
labels = {'synthetic':'100% synthetic', 'mixed99':'99% synthetic', 'real':'100% real'}
red, purple, green, ink, sub = '#BD334C', '#7651B2', '#008078', '#172D45', '#435D73'
palette = dict(zip(labels, (red, purple, green)))
plt.rcParams.update({'text.color':ink, 'axes.labelcolor':ink, 'xtick.color':sub, 'ytick.color':sub,
                     'font.size':11, 'axes.spines.right':False, 'axes.spines.top':False, 'axes.edgecolor':'#A6B7C7'})
def canvas(title, subtitle):
    fig,ax = plt.subplots(figsize=(7.6,7.6))
    fig.subplots_adjust(left=.125, right=.965, top=.8, bottom=.211)
    fig.text(.044,.938,title,fontsize=15.8,weight='bold')
    fig.text(.044,.852,subtitle,fontsize=10.6,color=sub,linespacing=1.5)
    ax.grid(axis='y',color='#dee6ed',linewidth=.75)
    ax.set_axisbelow(True)
    return fig,ax

def finish(fig, filename, note):
    fig.text(.045,.044,note,fontsize=9.5,color=sub,linespacing=1.45)
    fig.savefig(out / filename,dpi=150)
    plt.close(fig)

paths, cycles = [], []
fig, ax = canvas('More movement did not mean more damage',
    'SmolLM2-135M on FineWeb-Edu  |  790 SGD steps per run, learning rate 0.01\nEach dot marks the end of one cycle. Higher loss means worse real predictions.')
for arm,label in labels.items():
    u = data[data.arm == arm].sort_values('step').copy()
    assert np.array_equal(u.step, np.arange(1,791))
    assert np.array_equal(u.cycle, np.repeat(np.arange(1,11),79))
    assert np.array_equal(u.mixed_probe_nll.values[:-1],u.no_update_probe_nll.values[1:])
    assert np.allclose(u.mixed_probe_nll-u.no_update_probe_nll, u.mixed_delta_nll, atol=1e-12,rtol=0)
    assert (u.update_l2_norm > 0).all()
    if arm == 'synthetic':
        assert (u.real_pairs == 0).all() and u.source_cosine.isna().all()
    u['path_length'] = u.update_l2_norm.cumsum()
    u['probe_nll_change_from_start'] = u.mixed_probe_nll - u.no_update_probe_nll.iloc[0]
    paths.append(u[['arm','cycle','step','path_length','update_l2_norm','mixed_delta_nll','probe_nll_change_from_start']])
    x, y = u.path_length, u.probe_nll_change_from_start
    ax.plot(np.r_[0,x],np.r_[0,y],lw=1.9,color=palette[arm])
    ax.scatter(x.iloc[78::79], y.iloc[78::79], color=palette[arm],s=37,edgecolor='white',linewidth=.75,zorder=4)
    ax.annotate(label,(x.iloc[-1],y.iloc[-1]),xytext={'real':(-4,14),'synthetic':(0,12),'mixed99':(12,-5)}[arm],
                ha='right' if arm=='real' else 'left', textcoords='offset points', weight='bold', color=palette[arm],fontsize=10.5)
    for k,batch in u.groupby('cycle'):
        v=batch.mixed_delta_nll
        assert np.isclose(v.sum(),batch.mixed_probe_nll.iloc[-1]-batch.no_update_probe_nll.iloc[0])
        cycles.append(dict(arm=arm,cycle=k,path_length=batch.update_l2_norm.sum(),
             cumulative_path_length=batch.path_length.iloc[-1],total_increases=v.clip(lower=0).sum(),
             total_decreases=v.clip(upper=0).sum(),net_probe_nll_change=v.sum(),
             worse=int((v>1e-6).sum()),better=int((v< -1e-6).sum()),unresolved=int((v.abs()<=1e-6).sum()),
             test_perplexity=test.loc[(test.arm==arm)&(test.cycle==k),'test_perplexity'].item()))
ax.set(xlim=(-.06,6.6),ylim=(-.2,5.02))
ax.set_xlabel('Cumulative length of weight updates (sum of L2 norms)',labelpad=9)
ax.set_ylabel('Change in real probe loss from start (nats/token)',labelpad=6)
out.mkdir(parents=True,exist_ok=False)
finish(fig,'weight_path.png','The horizontal axis sums each step’s length, even when a later step reverses it.\nThe vertical axis uses the same 128 held-out real examples after every step.\nThese measurements cannot recover the angles between gradients.')
summary=pd.DataFrame(cycles)
pd.concat(paths).to_csv(out/'steps.csv',index=False)
summary.to_csv(out/'cycles.csv',index=False)
v=summary[summary.arm=='synthetic']
assert v.unresolved.sum()==0
fig,ax=canvas('Synthetic updates did not all hurt real predictions',
    '100% synthetic training  |  79 updates per cycle on fresh greedy completions\nBars sum the changes on the real probe. The line shows their net effect.')
ax.bar(v.cycle,v.total_increases,color=red,width=.65,label='Worse')
ax.bar(v.cycle,v.total_decreases,color=green,width=.65,label='Better')
ax.axhline(0,color=ink,lw=.8)
ax.plot(v.cycle,v.net_probe_nll_change,color=ink,marker='o',ms=7,lw=2.2,markeredgecolor='white',label='Net change')
ax.set(xticks=v.cycle,xlim=(.35,10.65),ylim=(-.65,1.14),yticks=np.arange(-.6,1.1,.2))
ax.set_ylabel('Change in real probe loss (nats/token)')
ax.set_xlabel('Training cycle',labelpad=8)
ax.legend(ncol=3,loc='upper center',frameon=False)
finish(fig,'steps_help_hurt.png',f'{v.worse.sum()} updates raised loss and {v.better.sum()} lowered it. Every cycle ended with a net increase.\nEach update is evaluated on the same 128 real examples. The bars separate observed\nsteps by outcome. They do not represent alternative training runs.')
def hashes(directory,names):
    return {f:checksum(directory/f) for f in names}
(out/'manifest.json').write_text(json.dumps(dict(source=str(root),inputs=hashes(root,inputs),
    script=checksum(Path(__file__)),probe=data.probe_identity.iloc[0],python=sys.version, pandas=pd.__version__,
    numpy=np.__version__,matplotlib=matplotlib.__version__,
    outputs=hashes(out,['steps.csv','cycles.csv','weight_path.png','steps_help_hurt.png'])),indent=2))
print(summary.groupby('arm')[['path_length','net_probe_nll_change','worse','better','unresolved']].sum())
