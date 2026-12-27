"""Inference on observable properties, not causal labels inferred from error scores.

Only train/calibration/validation partitions enter this module. Tests are exploratory
for repair selection; independent final proof remains the caller's responsibility.
"""
import json
from pathlib import Path
from time import monotonic, process_time

import numpy as np
from scipy.special import softmax
from scipy.stats import ks_2samp, t
from sklearn.linear_model import LogisticRegression, Ridge

from research.evaluation import individual_loss, loss

NO = "No confirmed problem"
INSUFFICIENT = "Insufficient evidence"
CONFIRMED = "Confirmed problem"
ALPHA = .05


def paired_test(delta, margin=0.):
    """One-sided paired mean test, with an explicitly stated finite-sample caveat."""
    delta = np.asarray(delta, float)
    n = len(delta)
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(n)) if n > 1 else float('inf')
    if se == 0:
        p = 0. if mean > margin else 1.
        bounds = [mean, mean]
    else:
        p = float(t.sf((mean-margin)/se, max(1,n-1)))
        radius = float(t.ppf(.975,max(1,n-1))*se)
        bounds = [mean-radius,mean+radius]
    return {'estimate':mean,'interval':bounds,'p_value':p,'n':n,'practical_margin':margin,
            'method':'one-sided paired Student mean test; approximate for iid finite-variance rows'}


def holm(tests):
    """Holm family-wise correction, including every feature-level shift test."""
    ordered = sorted(tests, key=lambda item:item['p_value'])
    previous = 0.
    for index,item in enumerate(ordered):
        previous = max(previous, min(1.,item['p_value']*(len(ordered)-index)))
        item['adjusted_p_value'] = previous


def calibration():
    path = Path(__file__).with_name('calibration.json')
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return {'version':'reliable-diagnosis/1','gap_margin':.3,'reference_margin':.05,
            'source':'conservative preregistered defaults; healthy development calibration pending',
            'evaluation_used_for_tuning':False,'development_cases':0}


def diagnose(observed, adapter, seed, curve=None):
    started,cpu = monotonic(),process_time()
    data = observed.data
    metric = 'mae' if data.task == 'regression' else 'log_loss'
    train_pred,val_pred = adapter.predict(data.x),adapter.predict(data.validation_x)
    train_errors = individual_loss(data.y,train_pred,metric)
    val_errors = individual_loss(data.validation_y,val_pred,metric)
    train_loss,val_loss = float(train_errors.mean()),float(val_errors.mean())
    enough = min(len(data.x),len(data.validation_x)) >= 30
    cal = calibration()
    tests,findings = [],[]

    def finding(name,evidence,alternatives,tests_for=None,state=None,causal='unproven',repairs=None):
        result = {'id':name,'hypothesis':name.replace('_',' '),'state':state or (NO if enough else INSUFFICIENT),
                  'evidence':evidence,'tests':tests_for or [],'alternatives':alternatives,'causal_status':causal,
                  'proposed_repairs':repairs or [],'supporting_experiments':[],'refuting_experiments':[],
                  'confidence_semantics':'A corrected test rejects an observable null; no causal posterior is reported.'}
        findings.append(result)
        tests.extend(result['tests'])
        return result

    shifts=[]
    for feature in range(data.x.shape[1]):
        value=ks_2samp(data.x[:,feature],data.validation_x[:,feature])
        shifts.append({'feature':feature,'estimate':float(value.statistic),'p_value':float(value.pvalue),
                       'practical_margin':.15,'method':'two-sided marginal KS; iid rows assumed'})
    finding('distribution_shift',['Marginal feature distributions compared across train and validation.'],
            ['Random split imbalance','Repeated or dependent rows invalidate iid uncertainty',
             'A feature shift does not identify concept shift or prove predictive harm'],shifts,repairs=['covariate_weight'])

    # Independent train-only simple reference: its superiority is observable, the cause is not.
    reference = Ridge(alpha=1.) if data.task=='regression' else LogisticRegression(max_iter=120,random_state=seed)
    fits=0
    reference_test=[]
    if enough and (data.task=='regression' or len(np.unique(data.y))==data.classes):
        reference.fit(data.x,data.y);fits+=1
        pred=reference.predict(data.validation_x) if data.task=='regression' else reference.predict_proba(data.validation_x)
        margin=cal['reference_margin']*max(val_loss,1e-8)
        reference_test=[paired_test(val_errors-individual_loss(data.validation_y,pred,metric),margin)]
    finding('reference_underperformance',['Uploaded model compared with a fixed train-only linear reference on held-out validation.'],
            ['Optimizer settings','Architecture mismatch','Insufficient training','Reference has a better inductive bias'],
            reference_test,state=None if reference_test else INSUFFICIENT,repairs=['learning_rate','capacity','fine_tune'])

    # Independent-partition mean gap: variance includes both sets; practical margin
    # absorbs the expected in-sample optimism measured on healthy dev controls.
    gap_test=[]
    if enough:
        margin=cal['gap_margin']*max(val_loss,1e-8)
        se=np.sqrt(train_errors.var(ddof=1)/len(train_errors)+val_errors.var(ddof=1)/len(val_errors))
        effect=val_loss-train_loss
        df=min(len(train_errors),len(val_errors))-1
        p=float(t.sf((effect-margin)/max(float(se),1e-12),df))
        radius=float(t.ppf(.975,df)*se)
        gap_test=[{'estimate':effect,'interval':[effect-radius,effect+radius],'p_value':p,
                   'practical_margin':margin,'method':'independent-partition mean gap with calibrated optimism margin; approximate'}]
    finding('generalization_gap',[f'Train {metric}={train_loss:.6g}; validation {metric}={val_loss:.6g}.'],
            ['Distribution shift','Training label noise','In-sample fitting bias','Overfitting is one possible cause'],gap_test,repairs=['regularize'])

    temperature_test=[];temperature=None
    if enough and data.task=='classification' and len(data.calibration_y)>=30:
        cal_prediction=adapter.predict(data.calibration_x)
        temperatures=(.2,.5,.75,1.,1.5,2.,5.)
        scaled=lambda p,temp:softmax(np.log(np.clip(p,1e-12,1))/temp,axis=1)
        temperature=min(temperatures,key=lambda temp:loss(data.calibration_y,scaled(cal_prediction,temp),'log_loss'))
        temperature_test=[paired_test(val_errors-individual_loss(data.validation_y,scaled(val_pred,temperature),'log_loss'),.02*max(val_loss,1e-8))]
    finding('poor_calibration',[f'Temperature {temperature} fitted only on calibration, then compared on validation.'],
            ['Sampling variation','Prior shift','Temperature choice addresses log loss, not all calibration errors'],
            temperature_test,state=None if temperature_test else INSUFFICIENT,repairs=['calibrate'])

    unavailable=observed.metadata.get('unavailable_at_inference',[])
    inconsistent=observed.metadata.get('preprocessing_audit',{}).get('consistent') is False
    finding('data_leakage',[{'unavailable_at_inference':unavailable,'inconsistent_preprocessing':inconsistent}],
            ['A metadata audit is supplied evidence, not independently authenticated provenance',
             'Predictive consequences still require a controlled repair'],state=CONFIRMED if unavailable or inconsistent else NO,
            causal='audit_confirmed_contract_violation' if unavailable or inconsistent else 'unproven',
            repairs=['drop_unavailable'] if unavailable else ['repair_preprocessing'] if inconsistent else [])
    reviews=observed.metadata.get('label_reviews',[])
    if reviews:
        from repair3.engine import reviewed_targets
        reviewed_targets(observed)
    finding('label_noise',[f'{len(reviews)} explicit confirmed review records; disagreement alone is not a label error.'],
            ['Rare valid rows','Missing measurements','A misspecified auxiliary model'],
            state=CONFIRMED if reviews else INSUFFICIENT,causal='review_confirmed' if reviews else 'not_identifiable',
            repairs=['confirmed_labels'] if reviews else ['robust'])
    counts=np.bincount(data.y.astype(int),minlength=data.classes).tolist() if data.task=='classification' else []
    finding('class_imbalance',[{'counts':counts,'scope':'Descriptive counts alone do not establish harmful imbalance.'}],
            ['Task priors can legitimately be unequal','Class-sensitive utility needs explicit specification'],state=INSUFFICIENT,repairs=['balance'])
    for name,alternatives,repairs in (
        ('underfitting',['Optimizer failure','Missing information','Reference inductive bias'],['capacity']),
        ('optimization',['Near optimum','Architecture limitation','Insufficient information'],['learning_rate']),
        ('overfitting',['Distribution shift','Sampling variation','Training-set optimism'],['regularize']),
        ('missing_features',['Noise','Architecture limitation','Optimization failure'],['request_measurement'])):
        finding(name,['These observations do not identify this causal mechanism.'],alternatives,
                state=INSUFFICIENT,causal='not_identifiable',repairs=repairs)
    holm(tests)
    for row in findings:
        if row['tests']:
            row['state']=(CONFIRMED if enough and any(test['adjusted_p_value']<ALPHA and test['estimate']>test['practical_margin'] for test in row['tests'])
                          else NO if enough else INSUFFICIENT)
        row['status']=row['state']
        row['evidence_score']=1. if row['state']==CONFIRMED else 0.
    overall=CONFIRMED if any(f['state']==CONFIRMED for f in findings) else NO if enough else INSUFFICIENT
    # Train-action helpers require only residual ranks, not a fitted noise detector.
    errors=np.abs(data.y-train_pred) if data.task=='regression' else 1-train_pred[np.arange(len(data.y)),data.y.astype(int)]
    return {'overall_state':overall,'findings':findings,'hypotheses':findings,'calibration':cal,
            'scope':'No confirmed problem means no rejection in these observable tests; it is not a certificate of correctness.',
            'multiplicity':{'method':'Holm','family_size':len(tests),'alpha':ALPHA},
            'observations':{'train_loss':train_loss,'validation_loss':val_loss,'class_counts':counts,
                            'learning_curve':curve or [],'oof_disagreement':errors.tolist(),
                            'residual_scope':'in-sample residual ranks; never confirmed label errors'},
            'suspect_rows':np.argsort(-errors,kind='stable')[:max(1,len(errors)//10)].tolist(),
            'costs':{'diagnostic_fits':fits,'wall_seconds':monotonic()-started,'cpu_seconds':process_time()-cpu,'gpu_seconds':0.}}
