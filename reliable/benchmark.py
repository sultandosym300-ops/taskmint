"""Independent controls/faults, separate development calibration and evaluation.

This generator never imports repair3.make_case or reuses the published 990 cases.
Healthy controls are actually converged train-only regularized linear models.
The scope is iid numeric linear tasks, not universal diagnostic validation.
"""
from dataclasses import replace
import hashlib
import json
import math

import numpy as np
from scipy.special import expit
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression,Ridge

from repair3.adapters import build
from repair3.data import Observed
from research.data import SelectionData


def make_control(task,seed,role='evaluation',fault='healthy'):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(1200,6))
    # A different generator and train/calibration/validation/test sizes from repair3.
    x[:,2]=.4*x[:,0]+np.sqrt(.84)*x[:,2]
    signal=1.4*x[:,0]-.8*x[:,1]+.5*x[:,3]
    y=signal+rng.normal(0,.45,len(x)) if task=='regression' else (rng.random(len(x))<expit(signal)).astype(int)
    train,cal,val,test=np.split(np.arange(len(x)),[600,750,1000])
    train_y=y[train].copy()
    if fault=='unreviewed_noise':
        ids=rng.choice(len(train),len(train)//4,replace=False)
        train_y[ids]=train_y[ids]+rng.normal(0,8,len(ids)) if task=='regression' else 1-train_y[ids]
    ref=Ridge(alpha=1.) if task=='regression' else LogisticRegression(C=1.,max_iter=300,random_state=seed)
    ref.fit(x[train],train_y)
    model=build('linear',task,6,0 if task=='regression' else 2,8,seed)
    model.fit_epoch(x[train],train_y)
    model.model.coef_=ref.coef_.copy();model.model.intercept_=np.atleast_1d(ref.intercept_).copy()
    metadata={}
    if fault=='optimization':
        model.model.coef_*=0;model.model.intercept_*=0
    if fault=='calibration' and task=='classification':
        model.model.coef_*=8;model.model.intercept_*=8
    if fault=='measurement_shift':x[val,0]+=2.;x[test,0]+=2.
    if fault=='preprocessing_audit':metadata={'preprocessing_audit':{'consistent':False,'train_extra_scale':[2.,1.,1.,1.,1.,1.]}}
    sha=hashlib.sha256(x.astype('<f8').tobytes()+train_y.astype('<f8').tobytes()+y[cal].astype('<f8').tobytes()).hexdigest()
    data=SelectionData(x[train],train_y,x[cal],y[cal],x[val],y[val],task,2 if task=='classification' else 0,
                       sha,tuple('x'+str(i) for i in range(6)),0.,1.,'independent-'+task)
    source=f'final:{role}:{task}:{seed}'
    observed=Observed(data,source,source,metadata)
    return observed,model,x[test].copy(),y[test].copy(),{'source_id':source,'seed':seed,'task':task,'fault':fault,
            'generator':'taskmint.final-independent/1','fingerprint':sha,'healthy_training':'train-only converged Ridge or LogisticRegression coefficients mapped to numeric adapter',
            'split_sizes':{'train':600,'calibration':150,'validation':250,'test':200}}


def binomial_interval(successes,n):
    return [float(beta.ppf(.025,successes,n-successes+1)) if successes else 0.,
            float(beta.ppf(.975,successes+1,n-successes)) if successes<n else 1.]


def minimum_healthy_controls(target_fpr=.05,confidence=.95):
    """Smallest zero-false-positive sample whose exact two-sided CI meets target."""
    if (not math.isfinite(target_fpr) or not 0 < target_fpr < 1
            or not math.isfinite(confidence) or not .5 < confidence < 1):
        raise ValueError('FPR must be in (0,1) and confidence must be in (.5,1)')
    alpha=(1-confidence)/2
    count=max(1,math.ceil(math.log(alpha)/math.log1p(-target_fpr)))
    while binomial_interval(0,count)[1] > target_fpr:
        count+=1
    while count > 1 and binomial_interval(0,count-1)[1] <= target_fpr:
        count-=1
    return count


def development_calibration(seeds=range(100,112)):
    from reliable.diagnosis import diagnose
    margins=[];cases=[]
    for task in ('regression','classification'):
        for seed in seeds:
            observed,model,_,_,manifest=make_control(task,seed,'development')
            result=diagnose(observed,model,seed)
            obs=result['observations']
            margins.append(max(0.,1-obs['train_loss']/max(obs['validation_loss'],1e-8)))
            cases.append(manifest)
    return {'version':'reliable-diagnosis/1','gap_margin':max(.15,float(np.quantile(margins,.99))+.05),
            'reference_margin':.05,'source':'Independent train-only converged linear healthy development controls',
            'development_cases':len(cases),'development_source_ids':[c['source_id'] for c in cases],
            'development_fingerprints':[c['fingerprint'] for c in cases],
            'gap_rule':'max(.15, empirical healthy 99th percentile positive relative gap + .05)',
            'evaluation_used_for_tuning':False,'scope':'iid numeric linear regression/binary classification; not certified for other adapters'}


def evaluate_diagnosis(seeds=range(10000,10024)):
    from reliable.diagnosis import diagnose,CONFIRMED
    from repair3.diagnosis import investigate
    rows=[]
    expected={'optimization':'reference_underperformance','measurement_shift':'distribution_shift',
              'calibration':'poor_calibration','preprocessing_audit':'data_leakage'}
    for task in ('regression','classification'):
        for seed in seeds:
            for fault in ('healthy','optimization','measurement_shift','preprocessing_audit','unreviewed_noise')+ (('calibration',) if task=='classification' else ()):
                observed,model,_,_,manifest=make_control(task,seed,'evaluation',fault)
                result=diagnose(observed,model,seed)
                old=investigate(observed,model,seed)
                found=[r['id'] for r in result['findings'] if r['state']==CONFIRMED]
                rows.append({**manifest,'overall_state':result['overall_state'],'confirmed_observables':found,
                             'expected_observable':expected.get(fault),'expected_detected':expected.get(fault) in found if fault in expected else None,
                             'old_suspected':[r['id'] for r in old['hypotheses'] if r['status'] in ('suspected','critical_audit')],
                             'causal_truth_claimed':False,'unreviewed_noise_label_diagnosed':next(r for r in result['findings'] if r['id']=='label_noise')['state']==CONFIRMED})
    healthy=[r for r in rows if r['fault']=='healthy'];faults=[r for r in rows if r['expected_detected'] is not None]
    fp=sum(bool(r['confirmed_observables']) for r in healthy);tp=sum(r['expected_detected'] for r in faults)
    target_fpr=.05;confidence=.95
    healthy_interval=binomial_interval(fp,len(healthy))
    predicted_findings=sum(len(r['confirmed_observables']) for r in rows)
    false_diagnoses=max(0,predicted_findings-tp)
    clean_required=minimum_healthy_controls(target_fpr,confidence)
    per_fault=[]
    for fault in expected:
        part=[r for r in faults if r['fault']==fault]
        successes=sum(r['expected_detected'] for r in part)
        per_fault.append({'fault':fault,'n':len(part),'detected':successes,'sensitivity':successes/len(part),
                          'exact_95_interval':binomial_interval(successes,len(part))})
    return {'rows':rows,'healthy':{'n':len(healthy),'false_positives':fp,'false_positive_rate':fp/len(healthy),
            'exact_95_interval':healthy_interval,
            'target_fpr':target_fpr,'confidence':confidence,'minimum_n_if_zero_false_positives':clean_required,
            'sample_size_adequate':len(healthy)>=clean_required,
            'target_met':len(healthy)>=clean_required and fp/len(healthy)<=target_fpr and healthy_interval[1]<=target_fpr,
            'old_suspected_false_positive_rate':sum(bool(r['old_suspected']) for r in healthy)/len(healthy)},
            'observable_faults':{'n':len(faults),'detected':tp,'sensitivity':tp/len(faults),'exact_95_interval':binomial_interval(tp,len(faults))},
            'case_level_metrics':{'true_positive_cases':tp,'expected_fault_cases':len(faults),
                                  'predicted_findings':predicted_findings,'unmatched_findings':false_diagnoses,
                                  'precision':tp/predicted_findings if predicted_findings else 1.,
                                  'recall':tp/len(faults),'specificity':1-fp/len(healthy),
                                  'interpretation':'A match means the one injected observable contract/fault was identified; extra findings count as unmatched. This does not establish causal diagnosis.'},
            'by_fault':per_fault,'unreviewed_noise':'No verified causal label-noise diagnosis is expected without independent reviews.',
            'limitations':['Synthetic iid numeric linear controls only','Seed-level intervals do not establish across-domain reliability',
                            'Holm controls the stated statistical family under test assumptions; explicit audits are supplied assertions',
                            'Practical margins were calibrated on development controls only; no evaluation tuning']}
