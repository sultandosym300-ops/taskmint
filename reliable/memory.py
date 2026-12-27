"""Opt-in priors from independently controlled, source-separated donor outcomes."""
import math
import numpy as np

PROTOCOL='taskmint.reliable-memory/1'


def advise(context, memory):
    accepted=[];rejected=[];negative=set();by_action={}
    for row in memory:
        reason=None
        if not isinstance(row,dict):
            rejected.append({'reason':'invalid_record'});continue
        action=row.get('action')
        identity={'source_id':row.get('source_id'),'action':action}
        if not row.get('source_id') or row.get('source_id')==context.get('source_id'):
            reason='same_or_missing_source'
        elif any(row.get(k)!=context.get(k) for k in ('task','metric','classes','family')):
            reason='incompatible_task_metric_classes_or_family'
        elif row.get('protocol')!=PROTOCOL:
            reason='no_independent_control_protocol'
        elif set(row.get('source_feature_keys',row.get('evidence_feature_keys',[]))).intersection(context.get('feature_keys',[])):
            reason='memory_evidence_overlaps_target_source'
        else:
            try:
                gain=float(row.get('validation_gain_fraction',0))
                interval=row.get('control_comparison',{}).get('interval',[])
                distance=sum(abs(math.log(max(float(row.get(k,0)),1)/max(float(context.get(k,0)),1))) for k in ('rows','features'))
                if not np.isfinite(gain) or not np.isfinite(distance):reason='nonfinite_evidence'
                elif gain<0 or row.get('group_regressions'):
                    negative.add(action);reason='negative_transfer'
                elif gain==0:
                    reason='no_observed_transfer_gain'
                elif (len(interval)!=2 or not np.isfinite(interval).all() or interval[0]<=0
                      or interval[1]<interval[0] or row.get('control_comparison',{}).get('status')!='supports_validation_benefit'):
                    reason='independent_control_uncertainty_not_positive'
                elif row.get('group_check_performed') is not True or row.get('group_regressions')!=[]:
                    reason='group_regression_check_missing'
                elif distance>1.4:reason='dataset_characteristics_too_distant'
                else:
                    by_action.setdefault(action,{})[row['source_id']]={**identity,'gain':gain,'similarity':1/(1+distance)}
            except (TypeError,ValueError,OverflowError):reason='invalid_evidence'
        if reason:rejected.append({**identity,'reason':reason})
    priors={}
    for action,sources in by_action.items():
        if action in negative:
            rejected.append({'action':action,'reason':'negative_transfer_veto'});continue
        if len(sources)<3:
            rejected.append({'action':action,'reason':'fewer_than_three_independent_sources','sources':len(sources)});continue
        evidence=list(sources.values())
        prior=min(.12,float(np.mean([r['similarity']*min(r['gain'],.5) for r in evidence]))*.3)
        priors[action]=prior
        accepted.extend([{**row,'prior_contribution':prior/len(evidence)} for row in evidence])
    return {'priors':priors,'influences':accepted,'rejected':rejected,'abstained':not bool(priors),
            'policy':'Exact task/metric/classes/family; positive independent control interval; checked groups; three sources; negative-transfer veto; capped .12 prior.',
            'scientific_status':'Cautious heuristic prior; population transfer benefit is unproven.'}
