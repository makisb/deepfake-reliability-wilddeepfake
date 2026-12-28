"""Generate separate vector PDF figures from the evaluation CSV files."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

parser = argparse.ArgumentParser()
parser.add_argument('--results', type=Path, default=Path('results'))
parser.add_argument('--out', type=Path, default=Path('figures'))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
def read(name):
    return pd.read_csv(args.results / (name + '.csv'))
models = ['efficientnet_b0_full', 'vit_b16_full', 'vit_b16_ln', 'clip_b16_ln', 'dinov3_b16_ln', 'simple_fusion', 'weighted_fusion']
names = ['EfficientNet-B0 (FT)', 'ViT-B/16 (FT)', 'ViT-B/16 (LN)', 'CLIP ViT-B/16 (LN)', 'DINOv3 ViT-B/16 (LN)', 'Simple Fusion', 'Weighted Fusion']
colors = ['#007D82', '#9F5264', '#2C5685', '#B17A24', '#6F659A', '#777777', '#A39A72']
styles = ['-', '--', '-', '-.', ':', '--', '-.']
marks = ['o', 's', 'D', '^', 'v', 'P', 'X']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'pdf.fonttype':42,'axes.labelsize':11.5})
y = np.arange(len(models))
summary = read('metrics_summary'); raw = summary[summary.variant=='raw'].set_index('model').loc[models]
scaled = summary[summary.variant=='scaled'].set_index('model').loc[models]
pred = read('sequence_predictions')

def save(fig, name):
    fig.savefig(args.out / (name+'.pdf'), bbox_inches='tight', pad_inches=.12)
    plt.close(fig)

def legend(ax, ncol=2):
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.17), ncol=ncol, fontsize=9, frameon=False)

def percent(ax, x=True, y=True):
    if x: ax.xaxis.set_major_formatter(PercentFormatter(1))
    if y: ax.yaxis.set_major_formatter(PercentFormatter(1))

# 5.1: separate mean ROC and PR plots, AP from seed-level scores.
grid=np.linspace(0,1,201)
for kind in ['ROC','PR']:
    fig,ax=plt.subplots(figsize=(6.1,4.4))
    for m,n,c,ls in zip(models,names,colors,styles):
        curves=[]
        for _,d in pred[pred.model==m].groupby('seed'):
            if kind=='ROC':
                f,t,_=roc_curve(d.label,d.margin); curves.append(np.interp(grid,f,t))
            else:
                p,r,_=precision_recall_curve(d.label,d.margin); r=r[::-1];p=p[::-1]; curves.append(p[np.clip(np.searchsorted(r,grid,side='left'),0,len(p)-1)])
        key='auroc_mean' if kind=='ROC' else 'ap_mean'
        ax.plot(grid,np.mean(curves,0),color=c,ls=ls,lw=1.6,label=f'{n} ({raw.loc[m,key]:.3f})')
    if kind=='ROC':
        ax.plot([0,1],[0,1],':',color='#999999',label='Random baseline');ax.set(xlabel='False positive rate',ylabel='True positive rate')
    else:
        ax.axhline(read('reference_baseline').ap.iloc[0],ls=':',color='#999999',label='Class prevalence');ax.set(xlabel='Recall',ylabel='Precision')
    ax.set(xlim=(0,1),ylim=(0,1.02));ax.grid(alpha=.15);legend(ax);save(fig,'Deepfake_'+kind)

# 5.2: confidence intervals target sequence-weighted AUC; weighting is separate.
boot=read('bootstrap_auroc');wa=read('archive_weighted_summary').set_index('model').loc[models]
fig,ax=plt.subplots(figsize=(7.1,4.3))
for mode,offset,c in [('sequence',-.13,'#777777'),('archive',.13,'#2C5685')]:
    d=boot[boot['mode']==mode].set_index('model').loc[models];v=d.mean_auroc
    ax.errorbar(v,y+offset,xerr=[v-d.ci_low,d.ci_high-v],fmt='o',ms=4,color=c,capsize=3,label=mode.capitalize()+' bootstrap')
ax.axvline(.5,ls=':',color='#999999');ax.set(xlabel='AUROC',yticks=y,yticklabels=names);ax.invert_yaxis();ax.grid(axis='x',alpha=.15);legend(ax);save(fig,'Deepfake_Bootstrap_Intervals')
fig,ax=plt.subplots(figsize=(7.1,4.3))
for i in y: ax.plot([raw.auroc_mean.iloc[i],wa.archive_weighted_auc_mean.iloc[i]],[i,i],color='#BCC4CC',zorder=0)
ax.scatter(raw.auroc_mean,y,s=45,color='#007D82',label='Sequence weighted');ax.scatter(wa.archive_weighted_auc_mean,y,s=45,marker='D',color='#B17A24',label='Archive weighted');ax.axvline(.5,ls=':',color='#999999');ax.set(xlabel='Mean AUROC',yticks=y,yticklabels=names);ax.invert_yaxis();ax.grid(axis='x',alpha=.15);legend(ax);save(fig,'Deepfake_Archive_Weighting')

# Common seed-wise differences, including negative values.
def seed_difference(values, xlabel, filename):
    fig,ax=plt.subplots(figsize=(7.1,4.1))
    for seed,off,c,mark in [(42,-.19,'#007D82','o'),(123,0,'#2C5685','s'),(2024,.19,'#B17A24','D')]:
        ax.scatter([values.loc[(m,seed)] for m in models],y+off,color=c,marker=mark,s=45,label=f'Seed {seed}')
    ax.axvline(0,color='#888888',ls='--',lw=1);ax.set(yticks=y,yticklabels=names,xlabel=xlabel,ylim=(6.55,-.55));ax.grid(axis='x',alpha=.15);legend(ax,3);save(fig,filename)

# 5.3: calibration improvement and equal-count reliability bins.
v=read('metrics_per_seed').pivot(index=['model','seed'],columns='variant',values='nll')
seed_difference(100*(v.raw-v.scaled)/v.raw,'Reduction in NLL after calibration (%)','Deepfake_NLL_Seed_Reduction')
r=read('reliability_bins');fig,axs=plt.subplots(3,3,figsize=(8.6,7.3),sharex=True,sharey=True)
for ax,m,n in zip(axs.ravel(),models,names):
    for var,c,mark,label in [('raw','#2C5685','o','Raw'),('scaled','#007D82','D','Calibrated')]:
        d=r[(r.model==m)&(r.variant==var)].groupby('bin')[['mean_confidence','accuracy']].mean();ax.plot(d.mean_confidence,d.accuracy,color=c,marker=mark,ms=3,lw=1.35,label=label)
    ax.plot([.5,1],[.5,1],'--',color='#999999',lw=.9,label='Perfect calibration');ax.set(title=n,xlim=(.49,1.015),ylim=(0,1.02),xticks=[.5,.75,1]);ax.grid(alpha=.14);ax.tick_params(labelbottom=True,labelleft=True,labelsize=9)
for ax in axs.ravel()[7:]: ax.axis('off')
h,l=axs.ravel()[0].get_legend_handles_labels();axs.ravel()[7].legend(h,l,loc='center',frameon=False);fig.supxlabel('Mean confidence');fig.supylabel('Empirical accuracy');fig.subplots_adjust(wspace=.31,hspace=.48);save(fig,'Deepfake_Reliability_Diagrams')

# 5.4: tie-inclusive test-ranked curves and validation operating points.
fig,ax=plt.subplots(figsize=(7.8,5.2))
for m,n,c,ls in zip(models,names,colors,styles):
    curves=[]
    for _,d in pred[pred.model==m].groupby('seed'):
        conf=np.abs(d.margin.to_numpy());err=(d.margin.to_numpy()>=0)!=d.label.to_numpy();N=len(d);order=np.argsort(-conf,kind='mergesort');cs=conf[order];ends=np.r_[np.flatnonzero(cs[:-1]!=cs[1:])+1,N];risk=np.cumsum(err[order])[ends-1]/ends;curves.append(np.repeat(risk,np.diff(np.r_[0,ends])))
    ax.plot(np.arange(1,N+1)/N,np.mean(curves,0),color=c,ls=ls,lw=1.65,label=f'{n} ({raw.loc[m,"aurc_mean"]:.3f})')
ax.set(xlabel='Test acceptance coverage',ylabel='Selective risk',xlim=(0,1.005));percent(ax);ax.grid(alpha=.15);legend(ax);save(fig,'Deepfake_Risk_Coverage')
val=read('selective_validation_threshold_summary');fig,ax=plt.subplots(figsize=(7.8,5.0));ax.plot([0,1],[0,1],':',color='#999999',label='Target achieved')
for m,n,c,ls,mark in zip(models,names,colors,styles,marks):
    d=val[val.model==m].sort_values('validation_target');ax.plot(d.validation_target,d.test_coverage_mean,color=c,ls=ls,marker=mark,ms=5,label=n)
ax.set(xlabel='Validation target acceptance',ylabel='Mean test acceptance coverage',xticks=[.25,.5,.75,1],xlim=(.2,1.025));percent(ax);ax.grid(alpha=.15);legend(ax);save(fig,'Deepfake_Validation_Coverage')

# 5.5: median and min-max of configuration-level means, not confidence intervals.
conf=read('conformal_summary');conf['nominal']=1-conf.alpha
for metric,filename,ylab in [('coverage_mean','Deepfake_Conformal_Coverage','Empirical label coverage'),('singleton_rate_mean','Deepfake_Conformal_Singletons','Singleton rate')]:
    fig,ax=plt.subplots(figsize=(7.1,4.7))
    if metric=='coverage_mean': ax.plot([.75,.95],[.75,.95],':',color='#666666',label='Nominal coverage')
    for method,label,c,mark in [('sequence_rank','Sequence-ranked calibration','#2C5685','o'),('archive_max_rank','Archive-max calibration','#007D82','D')]:
        d=conf[conf.method==method].groupby('nominal')[metric].agg(['min','median','max']).sort_index();x=d.index.to_numpy();ax.fill_between(x,d['min'].to_numpy(),d['max'].to_numpy(),color=c,alpha=.16,linewidth=0);ax.plot(x,d['median'],color=c,marker=mark,lw=2,label=label)
    ax.set(xlabel='Nominal coverage',ylabel=ylab,xticks=[.75,.80,.85,.90,.95],xlim=(.742,.958));percent(ax);ax.grid(alpha=.15);legend(ax);save(fig,filename)

# 5.6: paired frame-budget differences and calibrated NLL.
frames=read('frame_budget_per_seed').pivot(index=['model','seed'],columns='frames',values='auroc')
seed_difference(frames[20]-frames[1],'AUROC difference (20 frames minus 1 frame)','Deepfake_Frame_AUROC_Changes')
f=read('frame_budget_summary');fig,ax=plt.subplots(figsize=(7.6,4.8))
for m,n,c,ls,mark in zip(models,names,colors,styles,marks):
    d=f[f.model==m].sort_values('frames');ax.plot(d.frames,d.nll_mean,color=c,ls=ls,marker=mark,ms=5,label=n)
ax.axhline(read('reference_baseline').nll.iloc[0],ls=':',color='#999999',label='Constant-probability reference');ax.set(xlabel='Frames retained per sequence',ylabel='Mean calibrated NLL',xticks=[1,5,10,15,20]);ax.grid(alpha=.15);legend(ax);save(fig,'Deepfake_Frame_NLL')

# Paired archive-bootstrap NLL differences, adjusted across all 14 comparisons.
calibration_ci = read('calibration_comparison_bootstrap')
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.8), sharey=True)
for ax, method, title, color, marker in zip(
        axs, ['logistic', 'isotonic'], ['Logistic calibration', 'Isotonic regression'],
        ['#007D82', '#2C5685'], ['o', 'D']):
    d = calibration_ci[calibration_ci.method == method].set_index('model').loc[models]
    v = d.nll_difference.to_numpy()
    lo = d.bonferroni_low.to_numpy()
    hi = d.bonferroni_high.to_numpy()
    ax.hlines(y, lo, hi, color=color, lw=1.5)
    ax.vlines(lo, y-.09, y+.09, color=color, lw=1.2)
    ax.vlines(hi, y-.09, y+.09, color=color, lw=1.2)
    ax.scatter(v, y, color=color, marker=marker, s=30, zorder=3)
    ax.axvline(0, color='#888888', lw=1, ls='--', zorder=0)
    xmin, xmax = min(0, lo.min(), v.min()), max(0, hi.max(), v.max())
    pad = .07 * (xmax - xmin or 1)
    ax.set(xlim=(xmin-pad, xmax+pad), title=title, yticks=y)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.grid(axis='x', alpha=.15)
axs[0].set_yticklabels(names)
axs[0].set_ylim(len(models)-.55, -.55)
axs[1].tick_params(axis='y', left=False, labelleft=False)
fig.supxlabel('NLL difference (alternative minus temperature scaling)', fontsize=11, y=.025)
fig.subplots_adjust(left=.30, right=.985, bottom=.16, top=.88, wspace=.18)

# Export the same data and axis scales as editable TikZ for the manuscript.
def calibration_tikz(axes, data):
    lines = [
        r'\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\small]',
        r'\definecolor{calLogistic}{HTML}{007D82}',
        r'\definecolor{calIsotonic}{HTML}{2C5685}',
    ]
    for i, label in enumerate(names):
        lines.append(rf'\node[anchor=east] at (3.85,{6-i*.72:.3f}) {{{label}}};')
    for ax, method, title, color, marker, left in zip(
            axes, ['logistic', 'isotonic'], ['Logistic calibration', 'Isotonic regression'],
            ['calLogistic', 'calIsotonic'], ['circle', 'diamond'], [4.05, 10.02]):
        width, bottom, top = 5.38, 1.15, 6.40
        xmin, xmax = ax.get_xlim()
        def xpos(value):
            return left + width * (value-xmin)/(xmax-xmin)
        lines.append(rf'\node[font=\sffamily\bfseries\small] at ({left+width/2:.4f},6.72) {{{title}}};')
        for tick in ax.get_xticks():
            if xmin <= tick <= xmax:
                x = xpos(tick)
                label = f'{tick:.3g}' if abs(tick) > 1e-10 else '0'
                lines.extend([
                    rf'\draw[gray!18] ({x:.4f},{bottom}) -- ({x:.4f},{top});',
                    rf'\draw[black!75] ({x:.4f},{bottom}) -- ++(0,-.09);',
                    rf'\node[anchor=north,font=\sffamily\footnotesize] at ({x:.4f},{bottom-.1}) {{$ {label} $}};',
                ])
        zero = xpos(0)
        lines.append(rf'\draw[dashed,gray] ({zero:.4f},{bottom}) -- ({zero:.4f},{top});')
        lines.append(rf'\draw[black!75] ({left},{top}) -- ({left},{bottom}) -- ({left+width},{bottom});')
        d = data[data.method == method].set_index('model').loc[models]
        for i, row in enumerate(d.itertuples()):
            yy = 6-i*.72
            lo, hi, point = map(xpos, [row.bonferroni_low, row.bonferroni_high, row.nll_difference])
            lines.extend([
                rf'\draw[{color},line width=.85pt] ({lo:.4f},{yy:.3f}) -- ({hi:.4f},{yy:.3f});',
                rf'\draw[{color},line width=.7pt] ({lo:.4f},{yy-.10:.3f}) -- ({lo:.4f},{yy+.10:.3f});',
                rf'\draw[{color},line width=.7pt] ({hi:.4f},{yy-.10:.3f}) -- ({hi:.4f},{yy+.10:.3f});',
            ])
            if marker == 'circle':
                lines.append(rf'\fill[{color}] ({point:.4f},{yy:.3f}) circle (2.5pt);')
            else:
                lines.append(rf'\fill[{color}] ({point:.4f},{yy+.10:.3f}) -- ({point+.10:.4f},{yy:.3f}) -- ({point:.4f},{yy-.10:.3f}) -- ({point-.10:.4f},{yy:.3f}) -- cycle;')
    lines.extend([
        r'\node at (9.72,.35) {NLL difference (alternative minus temperature scaling)};',
        r'\end{tikzpicture}',
    ])
    return '\n'.join(lines) + '\n'
(args.out / 'Deepfake_Calibration_Differences.tex').write_text(
    calibration_tikz(axs, calibration_ci), encoding='utf-8')
save(fig, 'Deepfake_Calibration_Differences')
print('13 separate vector PDF figures generated.')
