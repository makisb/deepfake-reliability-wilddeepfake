"""Reanalyse archived face-sequence predictions. No network, training, or checkpoint loading."""
import argparse, hashlib, itertools, json, math, platform, zipfile
import yaml
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.special import expit, log_expit
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, confusion_matrix

P=argparse.ArgumentParser()
P.add_argument('--original',required=True,type=Path,help='Training output directory or ZIP containing metadata, splits and outputs')
P.add_argument('--dino',type=Path,help='Optional separate DINOv3 directory or ZIP containing seed directories')
P.add_argument('--verify-original',action='store_true',help='Check the four original non-DINO detector summaries, when reproducing the archived experiment')
P.add_argument('--out',type=Path,default=Path('results'))
P.add_argument('--bootstrap',type=int,default=10000)
args=P.parse_args(); out=args.out;out.mkdir(parents=True,exist_ok=True)
if args.bootstrap < 1:
    P.error('--bootstrap must be positive')
seeds=[42,123,2024]
base=['efficientnet_b0_full','vit_b16_ln','clip_b16_ln','vit_b16_full','dinov3_b16_ln']
models=base+['simple_fusion','weighted_fusion']
splits=['validation','calibration','test']
file_names={'validation':'validation_frames.csv','calibration':'calibration_frames.csv','test':'test_wilddeepfake_frames.csv'}
class InputStore:
    """Read only required files from a directory or ZIP; never extract model weights."""
    def __init__(self, path, anchor):
        self.path = path
        self.archive = None if path.is_dir() else zipfile.ZipFile(path)
        candidates = ([str(x.relative_to(path)).replace('\\', '/') for x in path.rglob(Path(anchor).name)]
                      if self.archive is None else self.archive.namelist())
        matches = [x[:-len(anchor)] for x in candidates if x.endswith(anchor)
                   and not x.startswith('__MACOSX/') and (x == anchor or x[-len(anchor)-1] == '/')]
        if len(matches) != 1:
            raise ValueError(f'Expected one {anchor} under {path}; found {matches}')
        self.prefix = matches[0]
        self.hashes = {}
    def read(self, rel):
        name = self.prefix + rel
        data = (self.path / name).read_bytes() if self.archive is None else self.archive.read(name)
        self.hashes[rel] = hashlib.sha256(data).hexdigest()
        return data
    def open(self, rel):
        from io import BytesIO
        return BytesIO(self.read(rel))

a=InputStore(args.original, 'metadata/videos_manifest.csv')
b=InputStore(args.dino, 'seed_42/validation_frames.csv') if args.dino is not None else None
manifest=pd.read_csv(a.open('metadata/videos_manifest.csv'))
assert manifest.video_id.is_unique
assert manifest.groupby('group_id').split.nunique().max()==1
manifest['stem']=manifest.group_id.str.split('__').str[-1]
assert (manifest.groupby('group_id').label.nunique()==1).all()
def save(rows,name):
    d=pd.DataFrame(rows);d.to_csv(out/(name+'.csv'),index=False);return d
partition=manifest.groupby(['split','label']).agg(sequences=('video_id','size'),archives=('group_id','nunique'),numeric_stems=('stem','nunique')).reset_index()
partition.to_csv(out/'partition_audit.csv',index=False)
# Count the preprocessed frames, including training frames, from the merged manifest.
counts_manifest=pd.read_csv(a.open('metadata/videos_manifest_with_counts.csv'))
assert counts_manifest.video_id.is_unique
assert set(counts_manifest.video_id)==set(manifest.video_id)
assert counts_manifest.accepted.all()
counts_manifest.groupby('split').n_valid_frames.sum().rename('frames').to_csv(out/'partition_frame_counts.csv')

hashes=json.load(a.open('splits/split_hashes.json'))
for path,h in hashes.items():
    f='splits/wilddeepfake/'+Path(path).name
    assert hashlib.sha256(a.read(f)).hexdigest()==h
meta={s:manifest[manifest.split==s].sort_values('video_id').reset_index(drop=True) for s in splits}
counts={s:len(meta[s]) for s in splits}
frames={}; infos=[]; envs=[]; checks=[]
for m,s in itertools.product(base,seeds):
    zz=b if m=='dinov3_b16_ln' and b is not None else a
    prefix=(f'seed_{s}/' if zz is b else f'outputs/wilddeepfake/{m}/seed_{s}/')
    assert json.load(zz.open(prefix+'split_hashes.json'))==hashes
    summary=json.load(zz.open(prefix+'summary.json')); env=json.load(zz.open(prefix+'environment.json'))
    config=yaml.safe_load(zz.read(prefix+'config.yaml'))
    infos.append({'model':m,'seed':s,**config['model'],**config['training'],**summary})
    envs.append({'model':m,'seed':s,**env})
    for sp in splits:
        d=pd.read_csv(zz.open(prefix+file_names[sp])).sort_values(['video_id','frame_index']).reset_index(drop=True)
        assert not d.duplicated(['video_id','frame_index']).any()
        assert np.isfinite(d[['logit_0','logit_1']]).all().all()
        assert d.groupby('video_id').size().eq(20).all()
        assert d.groupby('video_id').label.nunique().eq(1).all()
        assert d.video_id.drop_duplicates().tolist()==meta[sp].video_id.tolist()
        assert np.array_equal(d.label.to_numpy().reshape(-1,20)[:,0],meta[sp].label)
        keys=d[['video_id','frame_index','label']]
        if (base[0],seeds[0],sp) in frames:
            assert keys.equals(frames[(base[0],seeds[0],sp)][0])
        frames[m,s,sp]=(keys,d[['logit_0','logit_1']].to_numpy().reshape(-1,20,2))
        checks.append({'model':m,'seed':s,'split':sp,'sequences':counts[sp],'frames':len(d),'split_hashes_verified':True,'frame_alignment_verified':True})
save(infos,'training_configuration');save(envs,'training_environment');save(checks,'prediction_audit')
t=meta['test']; y=t.label.to_numpy(); N=len(y); groups=t.group_id.to_numpy(); stems=t.stem.to_numpy()
audit=[]
for exclusions in [['train'],['train','validation'],['train','validation','calibration']]:
    seen=set(manifest[manifest.split.isin(exclusions)].stem)
    for label in [0,1]:
        k=t.label.eq(label); mask=k & ~t.stem.isin(seen)
        audit.append({'excluded_partitions':'+'.join(exclusions),'label':label,'remaining_sequences':int(mask.sum()),'remaining_archives':t.loc[mask,'group_id'].nunique(),'matching_sequences':int(k.sum()-mask.sum())})
save(audit,'numeric_stem_sensitivity_audit')

def margin(z):return z[:,1]-z[:,0]
def nll(d,y,T=1):return -log_expit((2*y-1)*d/T).mean()
def fit(d,y):
    return float(np.exp(minimize_scalar(lambda lt:nll(d,y,np.exp(lt)),bounds=(-3,3),method='bounded',options={'xatol':1e-6}).x))
def ece(p,y,bins=15):
    conf=np.maximum(p,1-p); correct=((p>=.5)==y)
    order=np.argsort(conf,kind='mergesort')
    return sum(len(i)/len(y)*abs(correct[i].mean()-conf[i].mean()) for i in np.array_split(order,bins) if len(i))
def aurc(d,y):
    # All observations with equal confidence enter together; integrate the staircase via rank weights.
    c=np.abs(d); err=((d>=0)!=y).astype(float); order=np.argsort(-c,kind='mergesort')
    sorted_c=c[order]; sorted_e=err[order]; ends=np.r_[np.flatnonzero(sorted_c[:-1]!=sorted_c[1:])+1,len(c)]
    return float(np.sum(np.diff(np.r_[0,ends])*np.cumsum(sorted_e)[ends-1]/ends)/len(y))
def metrics(d,y,T):
    p=expit(d/T); pred=(d>=0).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(auroc=roc_auc_score(y,d),ap=average_precision_score(y,d),accuracy=accuracy_score(y,pred),
        balanced_accuracy=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),
        fake_f1=f1_score(y,pred),mcc=matthews_corrcoef(y,pred),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),
        nll=nll(d,y,T),brier=np.mean((p-y)**2),ece=ece(p,y),aurc=aurc(d,y))
def aggregate(k):
    idx=np.rint(np.linspace(0,19,k)).astype(int) if k>1 else np.array([9])
    z={key:margin(v[1][:,idx,:].mean(1)) for key,v in frames.items()}
    for s in seeds:
        v=meta['validation'].label.to_numpy()
        weights=np.arange(11)/10
        w=weights[np.argmin([nll(w*z['clip_b16_ln',s,'validation']+(1-w)*z['dinov3_b16_ln',s,'validation'],v) for w in weights])]
        for sp in splits:
            for name,wt in [('simple_fusion',.5),('weighted_fusion',w)]:
                z[name,s,sp]=wt*z['clip_b16_ln',s,sp]+(1-wt)*z['dinov3_b16_ln',s,sp]
        if k==20: fusion_weights.append({'seed':s,'weight_clip':w,'weight_dino':1-w})
    return z
fusion_weights=[]; z=aggregate(20);save(fusion_weights,'fusion_weights')
mr=[]; ts={}; predrows=[]; confrows=[]; selective=[]; selective_val=[]; reliability=[]; group_rows=[]
yc=meta['calibration'].label.to_numpy(); cg=meta['calibration'].group_id.to_numpy()
calibration_rows=[]; calibration_losses={}
CALIBRATION_EPS=1e-6
# Constant predictor fitted only on calibration prevalence, evaluated on test.
pc=float(yc.mean())
save([{'reference':'calibration_prevalence','prob_fake':pc,'auroc':0.5,
       'ap':float(y.mean()),'balanced_accuracy':0.5,
       'nll':float(-np.mean(y*np.log(pc)+(1-y)*np.log1p(-pc))),
       'brier':float(np.mean((pc-y)**2))}],'reference_baseline')

def probability_loss(p,y,eps=CALIBRATION_EPS):
    # Clip only for comparison NLL; retain original probabilities for other metrics.
    p=np.clip(p,eps,1-eps)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))

def compare_calibrators(m,s,cal,d,T):
    # All calibrators are fitted on the same independent calibration partition.
    lr=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,solver='lbfgs',max_iter=1000))
    lr.fit(cal[:,None],yc)
    iso=IsotonicRegression(increasing=True,out_of_bounds='clip').fit(cal,yc)
    slope=float(lr.named_steps['logisticregression'].coef_[0,0])
    predictions={'temperature':expit(d/T),
                 'logistic':lr.predict_proba(d[:,None])[:,1],
                 'isotonic':iso.predict(d)}
    for method,p in predictions.items():
        loss=probability_loss(p,y)
        calibration_losses[m,s,method]=loss
        calibration_rows.append(dict(model=m,seed=s,method=method,
            nll=loss.mean(),brier=np.mean((p-y)**2),ece=ece(p,y),
            auroc=roc_auc_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p>=.5),
            nll_clip_1e4=probability_loss(p,y,eps=1e-4).mean(),
            incorrect_extreme_count=int(np.sum(((p==0)&(y==1))|((p==1)&(y==0)))),
            logistic_standardized_slope=slope if method=='logistic' else np.nan))

def quantile(x,alpha):
    k=math.ceil((len(x)+1)*(1-alpha))
    return np.sort(x)[k-1] if k<=len(x) else np.inf
def sets_eval(inc, y, g):
    sizes=inc.sum(1); covered=inc[np.arange(len(y)),y]; single=sizes==1
    gr=pd.DataFrame({'group':g,'covered':covered}).groupby('group').covered.all()
    return {'coverage':covered.mean(),'coverage_authentic':covered[y==0].mean(),'coverage_manipulated':covered[y==1].mean(),
      'avg_set_size':sizes.mean(),'singleton_rate':single.mean(),'correct_singleton':(single&covered).mean(),'wrong_singleton':(single&~covered).mean(),'ambiguous_rate':(sizes==2).mean(),'empty_rate':(sizes==0).mean(),'singleton_accuracy':covered[single].mean() if single.any() else np.nan,'all_sequences_covered_archive_rate':gr.mean()}
for m,s in itertools.product(models,seeds):
    d=z[m,s,'test']; cal=z[m,s,'calibration']; T=fit(cal,yc); ts[m,s]=T
    compare_calibrators(m,s,cal,d,T)
    for variant,temperature in [('raw',1.),('scaled',T)]:
        mr.append({'model':m,'seed':s,'variant':variant,'temperature':temperature,**metrics(d,y,temperature)})
        p=expit(d/temperature); conf=np.maximum(p,1-p); ok=(d>=0)==y
        for bi,i in enumerate(np.array_split(np.argsort(conf,kind='mergesort'),15)):
            reliability.append({'model':m,'seed':s,'variant':variant,'bin':bi+1,'n':len(i),'mean_confidence':conf[i].mean(),'accuracy':ok[i].mean()})
    for i,r in t.iterrows():
        predrows.append({'model':m,'seed':s,'video_id':r.video_id,'group_id':r.group_id,'numeric_stem':r.stem,'label':int(y[i]),'margin':d[i],'prob_raw':expit(d[i]),'prob_scaled':expit(d[i]/T)})
    # Equal weight per archive (within each class when computing AUROC).
    w=1/t.group_id.map(t.group_id.value_counts()).to_numpy()
    group_rows.append({'model':m,'seed':s,'archive_weighted_auc':roc_auc_score(y,d,sample_weight=w),'archive_weighted_balanced_accuracy':balanced_accuracy_score(y,(d>=0),sample_weight=w)})
    order=np.argsort(-np.abs(d),kind='mergesort'); err=(d>=0)!=y
    # Tie-inclusive operating points from held-out test confidence ranks (descriptive).
    for frac in [0.25,0.5,0.75,1.0]:
        n=math.ceil(len(y)*frac); mask=np.abs(d)>=abs(d[order[n-1]])
        selective.append({'model':m,'seed':s,'target_coverage':frac,'actual_coverage':mask.mean(),'risk':err[mask].mean(),'wrong_accepted_rate':(mask&err).mean(),'n_accepted':mask.sum()})
        # Operating threshold chosen strictly on validation; test coverage is not forced.
        vd=z[m,s,'validation']; nv=math.ceil(len(vd)*frac); threshold=np.sort(np.abs(vd))[::-1][nv-1] if frac<1 else -np.inf; mask2=np.abs(d)>=threshold
        selective_val.append({'model':m,'seed':s,'validation_target':frac,'test_coverage':mask2.mean(),'test_risk':err[mask2].mean() if mask2.any() else np.nan,'wrong_accepted_rate':(mask2&err).mean(),'n_accepted':mask2.sum()})
    for alpha in [.05,.10,.15,.20,.25]:
        # Raw margin nonconformity: class 0 d, class 1 -d; increasing transform to 1-p_true
        # makes classwise ranks and sets invariant for any positive temperature.
        ca=np.column_stack([cal,-cal]); te=np.column_stack([d,-d])
        q=np.array([quantile(ca[yc==c,c],alpha) for c in [0,1]])
        inc=te<=q
        q2=np.array([quantile(expit(ca[yc==c,c]/T),alpha) for c in [0,1]])
        assert np.array_equal(inc,expit(te/T)<=q2)
        confrows.append({'method':'sequence_rank','model':m,'seed':s,'alpha':alpha,'n_cal_authentic':sum(yc==0),'n_cal_manipulated':sum(yc==1),**sets_eval(inc,y,groups)})
        qg=np.array([quantile(pd.DataFrame({'g':cg[yc==c],'s':ca[yc==c,c]}).groupby('g').s.max().to_numpy(),alpha) for c in [0,1]])
        incg=te<=qg
        confrows.append({'method':'archive_max_rank','model':m,'seed':s,'alpha':alpha,'n_cal_authentic':len(set(cg[yc==0])),'n_cal_manipulated':len(set(cg[yc==1])),**sets_eval(incg,y,groups)})
metrics_df=save(mr,'metrics_per_seed');save(predrows,'sequence_predictions');save(confrows,'conformal_per_seed');save(selective,'selective_test_rank');save(selective_val,'selective_validation_threshold');save(reliability,'reliability_bins');save(group_rows,'archive_weighted_metrics')
# Optional independent comparison with the archived four-detector summaries.
if args.verify_original:
    orig=pd.read_csv(a.open('results/metrics_video_level.csv'))
    orig=orig[orig.model.isin([m for m in base if m!='dinov3_b16_ln'])]
    assert len(orig)==24, 'Expected 4 detectors x 3 seeds x 2 calibration variants'
    for _,r in orig.iterrows():
        variant='scaled' if r.variant=='temp_scaled' else 'raw'
        actual=metrics_df[(metrics_df.model==r.model)&(metrics_df.seed==r.seed)&(metrics_df.variant==variant)].iloc[0]
        for k in ['auroc','brier','nll','ece','balanced_accuracy']:
            assert abs(actual[k]-r[k])<2e-6,(r.model,r.seed,k,actual[k],r[k])
    print('Original four-detector metrics reproduced within 2e-6.')
# Detailed sensitivity: each budget uses same available sampled frames, no inference time metrics.
budget=[]
for k in [1,5,10,15,20]:
    zz=z if k==20 else aggregate(k)
    for m,s in itertools.product(models,seeds):
        d=zz[m,s,'test']; cal=zz[m,s,'calibration']; T=fit(cal,yc)
        budget.append({'model':m,'seed':s,'frames':k,**metrics(d,y,T)})
save(budget,'frame_budget_per_seed')
# Paired stratified bootstrap; fixed training seeds, resample evaluation observations identically.
# Weighted AUC matrix calculation equivalent to explicit resampling, with tie credit.
rng=np.random.default_rng(20261226); B=args.bootstrap
pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
def weight_matrix(cluster):
    W=np.zeros((B,N),np.float64)
    for label in [0,1]:
        ix=np.flatnonzero(y==label)
        if cluster:
            g,inv=np.unique(groups[ix],return_inverse=True)
            count=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=B)
            W[:,ix]=count[:,inv]
        else:
            W[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=B)
    return W
def boot_auc(W,d):
    delta=d[pos,None]-d[neg][None,:]
    K=(delta>0).astype(float)+.5*(delta==0)
    wp=W[:,pos];wn=W[:,neg]
    return np.sum((wp@K)*wn,axis=1)/(wp.sum(1)*wn.sum(1))
boots={}; ci=[]; pair=[]
for mode in ['sequence','archive']:
    W=weight_matrix(mode=='archive')
    for m in models:
        bauc=np.mean([boot_auc(W,z[m,s,'test']) for s in seeds],axis=0);boots[mode,m]=bauc
        point=np.mean([roc_auc_score(y,z[m,s,'test']) for s in seeds]); lo,hi=np.quantile(bauc,[.025,.975])
        ci.append({'mode':mode,'model':m,'mean_auroc':point,'ci_low':lo,'ci_high':hi,'width':hi-lo,'resamples':B})
    for m1,m2 in itertools.combinations(models,2):
        diff=boots[mode,m1]-boots[mode,m2]; lo,hi=np.quantile(diff,[.025,.975]); adj=.05/(math.comb(len(models),2)*2)
        al,ah=np.quantile(diff,[adj,1-adj])
        point=np.mean([roc_auc_score(y,z[m1,s,'test'])-roc_auc_score(y,z[m2,s,'test']) for s in seeds])
        pair.append({'mode':mode,'model_a':m1,'model_b':m2,'difference':point,'ci_low':lo,'ci_high':hi,'bonferroni_low':al,'bonferroni_high':ah,'excludes_zero':lo>0 or hi<0,'adjusted_excludes_zero':al>0 or ah<0})
save(ci,'bootstrap_auroc');save(pair,'bootstrap_pairwise')
# W is the final (archive-level) paired resampling matrix. Calibration models
# remain fixed; differences use the same test observations and training seeds.
calibration_ci=[]
adj=.05/(2*len(models)*2)  # two alternatives per configuration, two tails
for m,method in itertools.product(models,['logistic','isotonic']):
    delta=np.mean([calibration_losses[m,s,method]-calibration_losses[m,s,'temperature']
                   for s in seeds],axis=0)
    boot=(W@delta)/W.sum(axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    al,ah=np.quantile(boot,[adj,1-adj])
    calibration_ci.append(dict(model=m,method=method,nll_difference=delta.mean(),
        ci_low=lo,ci_high=hi,bonferroni_low=al,bonferroni_high=ah,
        adjusted_excludes_zero=bool(al>0 or ah<0),resamples=B))
save(calibration_ci,'calibration_comparison_bootstrap')
calibration_df=save(calibration_rows,'calibration_comparison_per_seed')
def summarize(df,keys,name):
    cols=[c for c in df.select_dtypes('number').columns if c not in keys and c!='seed']
    g=df.groupby(keys,sort=False)[cols].agg(['mean','std']);g.columns=['_'.join(c) for c in g.columns];g.reset_index().to_csv(out/(name+'.csv'),index=False)
summarize(metrics_df,['model','variant'],'metrics_summary')
summarize(calibration_df,['model','method'],'calibration_comparison_summary')
summarize(pd.DataFrame(confrows),['method','model','alpha'],'conformal_summary')
summarize(pd.DataFrame(selective),['model','target_coverage'],'selective_test_rank_summary')
summarize(pd.DataFrame(selective_val),['model','validation_target'],'selective_validation_threshold_summary')
summarize(pd.DataFrame(budget),['model','frames'],'frame_budget_summary')
summarize(pd.DataFrame(group_rows),['model'],'archive_weighted_summary')
(out/'analysis_environment.json').write_text(json.dumps({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'bootstrap_seed':20261226,'bootstrap_replicates':B,'input_file_sha256':{'original':a.hashes, **({'dino':b.hashes} if b is not None else {})}},indent=2))
print('All 45 prediction files aligned; analysis complete.')

