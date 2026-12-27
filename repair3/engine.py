"""Controlled, bounded repairs. Selection receives observed inputs, never fault truth or test data."""
from copy import deepcopy
import hashlib
import json
from time import monotonic, process_time

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from repair3.adapters import from_checkpoint
from repair3.diagnosis import investigate
from repair3.memory import rank_actions
from research.evaluation import individual_loss, loss

ACTION_DEFINITIONS = (
    ('fine_tune','training','optimization',1.,.1),
    ('learning_rate','training','optimization',1.05,.2),
    ('scheduler','training','optimization',.9,.2),
    ('regularize','training','overfitting',.9,.15),
    ('robust','data','label_noise',.75,.3),
    ('oof_filter','data','label_noise',.65,.45),
    ('confirmed_labels','data','label_noise',.8,.1),
    ('balance','data','class_imbalance',.65,.3),
    ('covariate_weight','data','distribution_shift',.6,.4),
    ('capacity','model','underfitting',.65,.4),
    ('calibrate','model','poor_calibration',.6,.15),
    ('drop_unavailable','data','data_leakage',.5,.15),
    ('repair_preprocessing','data','data_leakage',.5,.15),
    ('request_measurement','information','missing_features',.1,.1),
)


def fingerprint(model):
    return hashlib.sha256(json.dumps(model.checkpoint(),sort_keys=True,allow_nan=False).encode()).hexdigest()


def reviewed_targets(observed):
    """Apply explicit review records; never infer corrected labels from disagreement or sealed truth."""
    labels=observed.data.y.copy()
    seen=set()
    for review in observed.metadata.get('label_reviews',[]):
        if (not isinstance(review,dict) or set(review)!={'index','target','status','evidence'}
                or type(review['index']) is not int or not 0<=review['index']<len(labels)
                or review['index'] in seen or review['status']!='confirmed'
                or not isinstance(review['evidence'],str) or not review['evidence'].strip()
                or not isinstance(review['target'],(float,int)) or not np.isfinite(review['target'])
                or abs(review['target'])>1e8):
            raise ValueError('Label correction requires a bounded explicit reviewed record and evidence reference')
        if observed.data.task=='classification' and review['target'] not in range(observed.data.classes):
            raise ValueError('Reviewed target must be a registered class')
        labels[review['index']]=review['target'];seen.add(review['index'])
    return labels


def candidate(model,temperature=1.,zero=None):
    return {'model':model,'temperature':float(temperature),'zero':list(zero or [])}


def predict(value,x):
    features=np.asarray(x).copy()
    if value['zero']:
        features[:,value['zero']]=0
    result=value['model'].predict(features)
    return softmax(np.log(np.clip(result,1e-12,1))/value['temperature'],axis=1) if result.ndim==2 else result


def checkpoint(value):
    return {'format':'taskmint.repair3-candidate/1','adapter':value['model'].checkpoint(),
            'temperature':value['temperature'],'zero':value['zero']}


def restore(payload):
    if not isinstance(payload,dict) or set(payload)!={'format','adapter','temperature','zero'} or payload['format']!='taskmint.repair3-candidate/1':
        raise ValueError('Expected a numeric repair candidate')
    model=from_checkpoint(payload['adapter'])
    temperature=payload['temperature']
    zero=payload['zero']
    if not isinstance(temperature,(int,float)) or not .1<=temperature<=10 or not isinstance(zero,list) or any(type(i) is not int or not 0<=i<model.input_features for i in zero):
        raise ValueError('Invalid candidate transform')
    return candidate(model,temperature,zero)


def context_for(observed,model,investigation,metric):
    data=observed.data
    return {'source_id':observed.source_id,'task':data.task,'metric':metric,'classes':data.classes,
            'family':model.family,'features':len(data.features),'rows':len(data.x),
            'signals':{h['id']:h['evidence_score'] for h in investigation['hypotheses']}}


def actions_for(observed,model,investigation,include_scheduler=False):
    signals={h['id']:h['evidence_score'] for h in investigation['hypotheses']}
    actions=[]
    for name,kind,hypothesis,base,risk in ACTION_DEFINITIONS:
        if name=='scheduler' and not include_scheduler:
            continue
        if name=='confirmed_labels' and not observed.metadata.get('label_reviews'):
            continue
        if name=='calibrate' and observed.data.task!='classification':
            continue
        if name=='drop_unavailable' and not observed.metadata.get('unavailable_at_inference'):
            continue
        if name=='repair_preprocessing' and observed.metadata.get('preprocessing_audit',{}).get('consistent',True):
            continue
        if name=='capacity' and model.family=='mlp' and model.hidden>=128:
            continue
        score=base+2*signals[hypothesis]
        if name=='request_measurement':
            score=.15  # Missing information is not identifiable from these observations alone.
        actions.append({'id':name,'action_class':kind,'hypothesis':hypothesis,'base':score,
                        'cost':2. if name=='capacity' else 1.5 if name=='covariate_weight' else 1.,'risk':risk,
                        'expected_gain_fraction':min(.3,.03+.2*signals[hypothesis]),
                        'expected_cpu_seconds':.05*(2 if name=='capacity' else 1),
                        'data_cost':'Additional independent measurement required' if name=='request_measurement' else 'No new labels acquired'})
    return actions


def validation_control(y,control,repair,metric,seed):
    rng=np.random.default_rng(seed+781)
    left,right=individual_loss(y,control,metric),individual_loss(y,repair,metric)
    samples=rng.integers(0,len(y),(300,len(y)))
    a,b=left[samples].mean(axis=1),right[samples].mean(axis=1)
    gains=np.sqrt(a)-np.sqrt(b) if metric=='rmse' else a-b
    bounds=np.quantile(gains,[.025,.975]).tolist()
    return {'control_loss':loss(y,control,metric),'repair_loss':loss(y,repair,metric),
            'gain':loss(y,control,metric)-loss(y,repair,metric),'interval':bounds,
            'status':'supports_validation_benefit' if bounds[0]>0 else 'refutes_validation_benefit' if bounds[1]<0 else 'inconclusive',
            'causal_scope':'Controlled model/data intervention on this validation split; does not prove a unique underlying cause. Adaptive exploratory comparisons.'}


def train_action(baseline,observed,investigation,action,epochs,metric,wall_deadline,cpu_deadline,seed,emit):
    started,cpu=monotonic(),process_time()
    data=observed.data
    model=baseline.clone()
    params={'lr':.003,'decay':.0001,'batch':64,'robust':False}
    x,y=data.x.copy(),data.y.copy()
    weights=np.ones(len(y));zero=[];mapping=None;extra_fits=0
    name=action['id']
    if name=='confirmed_labels':y=reviewed_targets(observed)
    if name=='learning_rate':params['lr']=.015
    if name=='regularize':params['decay']=.02
    if name=='robust':
        params['robust']=True
        disagreement=np.asarray(investigation['observations']['oof_disagreement'])
        weights=np.clip(1/(1+disagreement/max(float(np.median(disagreement)),1e-8)),.1,1)
    if name=='oof_filter':
        discarded=set(investigation['suspect_rows'][:max(1,len(y)//10)])
        keep=np.array([i for i in range(len(y)) if i not in discarded])
        if data.task!='classification' or len(np.unique(y[keep]))==data.classes:
            weights[list(discarded)]=0
    if name=='balance':
        groups=y if data.task=='classification' else (x[:,0]>np.median(x[:,0]))
        _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
        weights=np.clip(len(y)/(len(counts)*counts[inverse]),.25,4)
    if name=='covariate_weight' and monotonic()<wall_deadline and process_time()<cpu_deadline:
        domain=LogisticRegression(max_iter=100,random_state=seed).fit(np.vstack([x,data.validation_x]),np.r_[np.zeros(len(x)),np.ones(len(data.validation_x))])
        probability=domain.predict_proba(x)[:,1]
        weights=np.clip(probability/np.maximum(1-probability,1e-6)*len(x)/len(data.validation_x),.25,4)
        extra_fits=1
    if name=='capacity':model,mapping=model.capacity_change()
    if name=='drop_unavailable':
        zero=list(observed.metadata['unavailable_at_inference']);x[:,zero]=0
    if name=='repair_preprocessing':
        scale=observed.metadata['preprocessing_audit']['train_extra_scale']
        x=x/np.asarray(scale)
    model.configure(params)
    current=candidate(model,zero=zero)
    best=deepcopy(current);best_loss=loss(data.validation_y,predict(best,data.validation_x),metric)
    best_epoch,completed=0,0
    if name!='request_measurement':
        for epoch in range(1,epochs+1):
            if monotonic()>=wall_deadline or process_time()>=cpu_deadline:break
            if name=='scheduler':
                rate=params['lr']/(1+(epoch-1)/4)
                if model.family=='linear':model.model.eta0=rate
                else:
                    model.model.learning_rate_init=rate
                    if hasattr(model.model,'_optimizer'):
                        model.model._optimizer.learning_rate_init=rate
            model.fit_epoch(x,y,weights)
            value=loss(data.validation_y,predict(current,data.validation_x),metric)
            completed=epoch
            emit({'type':'repair_epoch','action':name,'epoch':epoch,'validation_loss':value})
            if value<best_loss-1e-10:
                best,best_loss,best_epoch=deepcopy(current),value,epoch
            if epoch-best_epoch>=6:break
    if name=='calibrate' and monotonic()<wall_deadline and process_time()<cpu_deadline:
        temperatures=(.2,.5,.75,1.,1.5,2.,5.)
        fitted=min(temperatures,key=lambda temp:loss(data.calibration_y,predict({**best,'temperature':temp},data.calibration_x),'log_loss'))
        value=loss(data.validation_y,predict({**best,'temperature':fitted},data.validation_x),metric)
        if value<best_loss:best['temperature'],best_loss=fitted,value
    return best,{'validation_loss':best_loss,'epochs':completed,'best_epoch':best_epoch,
                 'samples_seen':completed*int(np.count_nonzero(weights)),'cpu_seconds':process_time()-cpu,
                 'wall_seconds':monotonic()-started,'training_runs':int(completed>0),'extra_fits':extra_fits,
                 'parameters':best['model'].parameter_count(),'capacity_mapping':mapping,
                 'settings':params,'schedule':'inverse_time' if name=='scheduler' else 'constant',
                 'information_request':name=='request_measurement'}


def select(method,baseline,observed,config,memory,seed,curve,emit,specialist_issue=None):
    started,cpu=monotonic(),process_time()
    wall_deadline,cpu_deadline=started+config['seconds'],cpu+config['seconds']
    data=observed.data
    metric=config.get('metric','auto')
    metric=('mae' if data.task=='regression' else 'log_loss') if metric=='auto' else metric
    investigation=investigate(observed,baseline,seed,curve)
    baseline_value=candidate(baseline.clone())
    baseline_loss=loss(data.validation_y,predict(baseline_value,data.validation_x),metric)
    best,best_loss,selected=baseline_value,baseline_loss,'original'
    context=context_for(observed,baseline,investigation,metric)
    actions=actions_for(observed,baseline,investigation,include_scheduler=config.get('include_scheduler',False))
    history=[];trials=[];decisions=[];control_prediction=None;study=None
    if method=='optuna':
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=1))
    if method=='taskmint2' and baseline.family=='mlp':
        from research.engine import select as legacy_select
        remaining=max(.05,min(wall_deadline-monotonic(),cpu_deadline-process_time()))
        if remaining>.05:
            legacy=legacy_select('taskmint_cold',baseline.model,data,metric,{**config,'seconds':remaining},[],seed,emit)
            copied=baseline.clone();copied.model=legacy['model']
            best=candidate(copied,legacy['temperature']);best_loss=legacy['validation_loss']
            selected='legacy2:'+str(legacy['selected_params'])
            for t in legacy['trials']:
                trials.append({**t,'action':'legacy2','training_runs':1})
    else:
        count=0 if method=='original' else 1 if method=='finetune' else config['trials']
        for index in range(count):
            if monotonic()>=wall_deadline or process_time()>=cpu_deadline:break
            prior=memory if method=='repair3_full' else []
            ranked=rank_actions(actions,context,prior,history)
            used={t['action'] for t in trials}
            remaining=[a for a in ranked if a['id'] not in used]
            if not remaining:break
            asked=None
            if index==0:
                chosen=next(a for a in ranked if a['id']=='fine_tune')
            elif method=='data_centric':
                wanted='robust' if data.task=='regression' else 'oof_filter' if index==1 else 'balance'
                chosen=next(a for a in ranked if a['id']==wanted)
            elif method=='taskmint2':
                # Explicit port of the fixed 2.0 training priorities; not claimed as the old MLP implementation.
                wanted='regularize' if index==1 else 'learning_rate'
                chosen=next(a for a in ranked if a['id']==wanted)
            elif method=='specialist':
                wanted={'label_noise':'robust','class_imbalance':'balance','overfitting':'regularize','underfitting':'capacity',
                        'distribution_shift':'covariate_weight','missing_features':'request_measurement','optimization':'learning_rate',
                        'poor_calibration':'calibrate','data_leakage':'drop_unavailable','preprocessing':'repair_preprocessing'}.get(specialist_issue,'learning_rate')
                chosen=next((a for a in remaining if a['id']==wanted),remaining[0])
            elif study is not None:
                asked=study.ask()
                pick=asked.suggest_categorical('repair_action',[a['id'] for a in actions if a['id']!='request_measurement'])
                chosen=next(a for a in ranked if a['id']==pick)
            else:chosen=remaining[0]
            epochs=config['epochs']*config['trials'] if method=='finetune' else config['epochs']
            emit({'type':'repair_trial_started','trial':index+1,'action':chosen['id'],'hypothesis':chosen['hypothesis']})
            value,stats=train_action(baseline,observed,investigation,chosen,epochs,metric,wall_deadline,cpu_deadline,seed,emit)
            prediction=predict(value,data.validation_x)
            if control_prediction is None:
                control_prediction=prediction.copy()
                comparison={'status':'precommitted_control','control_loss':stats['validation_loss']}
            else:comparison=validation_control(data.validation_y,control_prediction,prediction,metric,seed)
            gain=baseline_loss-stats['validation_loss']
            trial={'number':index+1,'action':chosen['id'],'hypothesis':chosen['hypothesis'],
                   'initial_checkpoint_sha256':fingerprint(baseline),'validation_gain':gain,
                   'validation_gain_fraction':gain/max(abs(baseline_loss),1e-8),
                   'control_comparison':comparison,**stats}
            trials.append(trial)
            history.append({'action':chosen['id'],'validation_gain_fraction':trial['validation_gain_fraction'],'cpu_seconds':stats['cpu_seconds']})
            if asked is not None:study.tell(asked,stats['validation_loss'])
            decisions.append({'trial':index+1,'action':chosen['id'],'action_class':chosen['action_class'],
                              'hypothesis':chosen['hypothesis'],'reason':'Precommitted control' if index==0 else 'Bounded evidence, compatible history and reward/cost ranking' if method.startswith('repair3') else 'Predeclared baseline policy',
                              'expected_gain_fraction':chosen['expected_gain_fraction'],'expected_cpu_seconds':chosen['expected_cpu_seconds'],
                              'risk':chosen['risk'],'alternatives':[{'id':a['id'],'score':a['score']} for a in ranked],
                              'memory_influences':chosen['memory_influences'] if method=='repair3_full' else [],
                              'observed_validation_gain':gain,'control_comparison':comparison,'data_cost':chosen['data_cost']})
            if index>0:
                finding=next(h for h in investigation['hypotheses'] if h['id']==chosen['hypothesis'])
                key='supporting_experiments' if comparison['status']=='supports_validation_benefit' else 'refuting_experiments' if comparison['status']=='refutes_validation_benefit' else None
                if key:finding[key].append({'trial':index+1,'action':chosen['id'],**comparison})
            emit({'type':'repair_trial_completed','trial':index+1,'action':chosen['id'],'validation_loss':stats['validation_loss'],'cpu_seconds':stats['cpu_seconds']})
            if stats['validation_loss']<best_loss:
                best,best_loss,selected=value,stats['validation_loss'],chosen['id']
    costs={'cpu_seconds':process_time()-cpu,'wall_seconds':monotonic()-started,'gpu_seconds':0.,
           'training_runs':sum(t.get('training_runs',1) for t in trials),'epochs':sum(t['epochs'] for t in trials),
           'samples_seen':sum(t.get('samples_seen',0) for t in trials),'diagnostic_fits':investigation['costs']['diagnostic_fits']+sum(t.get('extra_fits',0) for t in trials),
           'trial_cap':config['trials'],'epoch_cap':config['trials']*config['epochs'],'cpu_cap_seconds':config['seconds'],'wall_cap_seconds':config['seconds'],
           'budget_exhausted':monotonic()>=wall_deadline or process_time()>=cpu_deadline,'diagnosis_search_selection_included':True}
    return {'candidate':best,'validation_loss':best_loss,'selected_action':selected,'trials':trials,'decision_log':decisions,
            'investigation':investigation,'context':context,'costs':costs,
            'legacy_policy':'actual_research2_cold' if method=='taskmint2' and baseline.family=='mlp' else 'ported_fixed_training_policy' if method=='taskmint2' else None}
