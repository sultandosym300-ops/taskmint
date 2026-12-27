"""Adaptive family utility with reproducible work-based decisions and bounded fits.

Every trial starts from the original checkpoint. Family updates transfer current
observed rewards to *untried* related interventions. Timing is recorded, never
used as a ranking feature. This is an explicit online rule, not learned meta-AI.
"""
from time import monotonic,process_time
import hashlib
import json

import numpy as np

from repair3.engine import ACTION_DEFINITIONS,candidate,predict,train_action,fingerprint,validation_control,checkpoint
from research.evaluation import loss, individual_loss
from reliable.diagnosis import diagnose,CONFIRMED
from reliable.memory import advise


def validation_groups(y, before, after, metric, groups, max_regression):
    """Observed validation slice veto; this is not a causal guarantee."""
    a, b = individual_loss(y, before, metric), individual_loss(y, after, metric)
    rows = []
    for group in np.unique(groups):
        mask = np.asarray(groups) == group
        delta = float(b[mask].mean() - a[mask].mean())
        rows.append({'group': str(group), 'rows': int(mask.sum()), 'loss_delta': delta,
                     'regression': bool(delta > max_regression)})
    return {'accepted': not any(r['regression'] for r in rows), 'groups': rows,
            'scope': 'observed_validation_slices_only'}


def rank_actions(actions,history,priors):
    result=[]
    for action in actions:
        family=[r for r in history if r['action_class']==action['action_class']]
        # Shrink toward zero; deterministic work units replace volatile CPU cost.
        update=sum(float(np.clip(r['validation_gain_fraction'],-1,1))/max(float(r.get('work_units',1)),1) for r in family)/(1+len(family))
        uncertainty=.04/np.sqrt(1+len(family))
        score=action['base']+.8*update+uncertainty+priors.get(action['id'],0)-.08*action['cost']-.15*action['risk']
        result.append({**action,'score':float(score),'family_update':float(update),
                       'memory_prior':priors.get(action['id'],0),'exploration_bonus':float(uncertainty)})
    return sorted(result,key=lambda a:(-a['score'],a['id']))


def validate(config,task):
    result={'metric':'auto','seed':17,'seconds':10.,'trials':4,'epochs':6,'max_risk':.45,
            'allowed_interventions':[a[0] for a in ACTION_DEFINITIONS],
            'max_regression':.05,'memory_enabled':False,'advisory_actions':[],**config}
    metrics=('mae','rmse') if task=='regression' else ('log_loss','error_rate')
    if result['metric']=='auto':result['metric']=metrics[0]
    if result['metric'] not in metrics:raise ValueError('Metric does not match task')
    for key,low,high in (('seed',0,2**31-2),('trials',0,20),('epochs',1,100)):
        if type(result[key]) is not int or not low<=result[key]<=high:raise ValueError('Invalid '+key)
    for key,low,high in (('seconds',.01,180),('max_risk',0,1),('max_regression',0,1)):
        value=result[key]
        if type(value) not in (float,int) or not np.isfinite(value) or not low<=value<=high:raise ValueError('Invalid '+key)
    allowed=result['allowed_interventions'];known={a[0] for a in ACTION_DEFINITIONS}
    if not isinstance(allowed,list) or any(not isinstance(a,str) or a not in known for a in allowed):raise ValueError('Unknown allowed intervention')
    advisory=result['advisory_actions']
    if not isinstance(advisory,list) or any(not isinstance(a,str) or a not in known for a in advisory):raise ValueError('Unknown advisory intervention')
    if type(result['memory_enabled']) is not bool:raise ValueError('memory_enabled must be boolean')
    return result


def available_actions(observed,baseline,investigation,config):
    confirmed={f['id'] for f in investigation['findings'] if f['state']==CONFIRMED}
    result=[]
    mapping={'optimization':'reference_underperformance','underfitting':'reference_underperformance','overfitting':'generalization_gap'}
    for name,kind,hypothesis,base,risk in ACTION_DEFINITIONS:
        if name not in config['allowed_interventions'] or risk>config['max_risk']:continue
        if name=='confirmed_labels' and not observed.metadata.get('label_reviews'):continue
        if name=='calibrate' and observed.data.task!='classification':continue
        if name=='balance' and observed.data.task!='classification':continue
        if name=='drop_unavailable' and not observed.metadata.get('unavailable_at_inference'):continue
        if name=='repair_preprocessing' and observed.metadata.get('preprocessing_audit',{}).get('consistent') is not False:continue
        if name=='capacity' and baseline.family=='mlp' and baseline.hidden>=128:continue
        evidence=mapping.get(hypothesis,hypothesis) in confirmed
        # Unconfirmed causes can motivate exploratory interventions without becoming diagnoses.
        result.append({'id':name,'action_class':kind,'hypothesis':hypothesis,'risk':risk,
                       'base':.22+(.12 if evidence else 0),
                       'cost':2. if name=='capacity' else 1.5 if name=='covariate_weight' else 1.,
                       'evidence_scope':'confirmed observable motivates exploration' if evidence else 'unconfirmed exploratory hypothesis'})
    return result


def improve(observed,baselineAdapter,config,memory=None,emit=lambda event:None):
    started,cpu=monotonic(),process_time()
    config=validate(config,observed.data.task)
    wall_deadline,cpu_deadline=started+config['seconds'],cpu+config['seconds']
    seed,metric=config['seed'],config['metric'];data=observed.data
    emit({'type':'diagnosis_started'})
    investigation=diagnose(observed,baselineAdapter,seed)
    emit({'type':'diagnosis_completed','overall_state':investigation['overall_state']})
    original=candidate(baselineAdapter.clone())
    before=predict(original,data.validation_x)
    original_loss=loss(data.validation_y,before,metric)
    best,best_loss,selected=original,original_loss,'original'
    context={'source_id':observed.source_id,'task':data.task,'metric':metric,'classes':data.classes,
             'family':baselineAdapter.family,'features':len(data.features),'rows':len(data.x),
             'feature_keys':observed.metadata.get('feature_keys',[]),
             'signals':{f['id']:f['evidence_score'] for f in investigation['findings']}}
    memory_advice=advise(context,memory or []) if config['memory_enabled'] else {'priors':{},'influences':[],'rejected':[],'abstained':True,'reason':'disabled_by_default'}
    memory_advice['enabled']=config['memory_enabled']
    actions=available_actions(observed,baselineAdapter,investigation,config)
    advisory={'requested':config['advisory_actions'],'applied':[], 'causal_authority':False,'proof_authority':False,
              'scope':'Optional capped .04 ordering prior only; model suggestions cannot authorize interventions.'}
    for action in actions:
        if action['id'] in config['advisory_actions']:
            action['base']+=.04
            advisory['applied'].append({'action':action['id'],'prior':.04})
    trials=[];decisions=[];history=[];control=None;control_candidate=None;trial_candidates={}
    initial_sha=fingerprint(baselineAdapter)
    for index in range(config['trials']):
        if monotonic()>=wall_deadline or process_time()>=cpu_deadline:break
        used={r['action'] for r in trials}
        ranked=rank_actions([a for a in actions if a['id'] not in used],history,memory_advice['priors'])
        if not ranked:break
        # A fine-tune control is precommitted when permitted by the user's action mask.
        chosen=next((a for a in ranked if a['id']=='fine_tune'),ranked[0]) if index==0 else ranked[0]
        if chosen['id']=='request_measurement':
            emit({'type':'information_request','reason':'Unavailable information is not identifiable; collect independent measurements.'})
        emit({'type':'repair_trial_started','trial':index+1,'action':chosen['id'],'action_class':chosen['action_class']})
        value,stats=train_action(baselineAdapter,observed,investigation,chosen,config['epochs'],metric,wall_deadline,cpu_deadline,seed,emit)
        after=predict(value,data.validation_x)
        group_guard = validation_groups(data.validation_y,before,after,metric,
                                        data.validation_y if data.task=='classification' else data.validation_x[:,0]>np.median(data.x[:,0]),
                                        config['max_regression'])
        comparison=validation_control(data.validation_y,control,after,metric,seed) if control is not None else {'status':'precommitted_control' if chosen['id']=='fine_tune' else 'no_permitted_finetune_control'}
        trial_candidates[chosen['id']]=value
        if chosen['id']=='fine_tune':
            control=after.copy();control_candidate=value
        gain=original_loss-stats['validation_loss'];fraction=gain/max(abs(original_loss),1e-8)
        work=max(1.,stats['epochs']*chosen['cost'])
        candidate_sha=hashlib.sha256(json.dumps(checkpoint(value),sort_keys=True,allow_nan=False).encode()).hexdigest()
        trial={'number':index+1,'action':chosen['id'],'action_class':chosen['action_class'],'hypothesis':chosen['hypothesis'],
               'initial_checkpoint_sha256':initial_sha,'candidate_checkpoint_sha256':candidate_sha,
               'validation_gain':gain,'validation_gain_fraction':fraction,
               'work_units':work,'control_comparison':comparison,'group_guard':group_guard,**stats}
        trials.append(trial)
        history.append({'action':chosen['id'],'action_class':chosen['action_class'],'validation_gain_fraction':fraction,'work_units':work})
        decisions.append({'trial':index+1,'action':chosen['id'],'action_class':chosen['action_class'],
                          'reason':'Precommitted fine-tune control' if index==0 and chosen['id']=='fine_tune' else 'Current outcomes update untried intervention-family utility; deterministic work-based ranking',
                          'hypothesis':chosen['hypothesis'],'risk':chosen['risk'],'alternatives':ranked,
                          'memory_influences':[r for r in memory_advice['influences'] if r['action']==chosen['id']],
                          'observed_validation_gain':gain,'control_comparison':comparison})
        if stats['validation_loss']<best_loss and group_guard['accepted']:
            best,best_loss,selected=value,stats['validation_loss'],chosen['id']
        emit({'type':'repair_trial_completed','trial':index+1,'action':chosen['id'],'validation_loss':stats['validation_loss'],
              'cpu_seconds':stats['cpu_seconds'],'work_units':work})
    costs={'wall_seconds':monotonic()-started,'cpu_seconds':process_time()-cpu,'gpu_seconds':0.,
           'training_runs':sum(t['training_runs'] for t in trials),'epochs':sum(t['epochs'] for t in trials),
           'samples_seen':sum(t['samples_seen'] for t in trials),'diagnostic_fits':investigation['costs']['diagnostic_fits']+sum(t['extra_fits'] for t in trials),
           'work_units':sum(t['work_units'] for t in trials),'trial_cap':config['trials'],
           'epoch_cap':config['trials']*config['epochs'],'wall_cap_seconds':config['seconds'],'cpu_cap_seconds':config['seconds'],
           'budget_exhausted':monotonic()>=wall_deadline or process_time()>=cpu_deadline,'diagnosis_search_selection_included':True,
           'budget_granularity':'Cooperative checks before fits/epochs; caller process supervisor must enforce hard wall deadline.'}
    selected_sha=hashlib.sha256(json.dumps(checkpoint(best),sort_keys=True,allow_nan=False).encode()).hexdigest()
    lineage={'format':'taskmint.repair-lineage/1','baseline_adapter_sha256':initial_sha,
             'candidate_checkpoint_sha256':selected_sha,'trial_count':len(trials)}
    return {'candidate':best,'lineage':lineage,'_control_candidate':control_candidate,'_trial_candidates':trial_candidates,
            'validation_loss':best_loss,'selected_action':selected,'investigation':investigation,
            'context':context,'decision_log':decisions,'trials':trials,'costs':costs,'memory':memory_advice,'advisory':advisory,
            'algorithm':'Online family-utility rule with uncertainty bonus; not a trained meta-model.',
            'selection_scope':'Exploratory validation selection only. Freeze once, then use independent proof; preserve original if proof fails.'}
