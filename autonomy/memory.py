"""Once-only post-freeze donor evidence; never a current selection criterion."""
import hashlib
import numpy as np
from scipy.stats import t
from repair3.engine import predict
from research.evaluation import individual_loss
from reliable.memory import PROTOCOL


def collect(selection,bank,config):
    control=selection.get('_control_candidate')
    trials=selection.get('_trial_candidates',{})
    if control is None or not len(bank['y']):return []
    actions=sorted(action for action in trials if action!='fine_tune')
    before=individual_loss(bank['y'],predict(control,bank['x']),config['metric'])
    _,inverse=np.unique(bank['x'],axis=0,return_inverse=True)
    n=int(inverse.max()+1)
    counts=np.bincount(inverse)
    base=np.bincount(inverse,weights=before)/counts
    records=[]
    for action in actions:
        after=individual_loss(bank['y'],predict(trials[action],bank['x']),config['metric'])
        candidate=np.bincount(inverse,weights=after)/counts
        delta=base-candidate
        # Bonferroni family control over every retained trial on this one bank.
        se=float(delta.std(ddof=1)/np.sqrt(n)) if n>1 else 0.
        radius=float(t.ppf(1-.005/max(len(actions),1),max(n-1,1))*se)
        estimate=float(delta.mean());interval=[estimate-radius,estimate+radius]
        groups=[];harms=[];enough=n>=30
        guards=[('group:'+str(group),bank['groups']==group) for group in np.unique(bank['groups'])]
        if selection['context']['task']=='classification':
            guards += [('class:'+str(label),bank['y']==label) for label in range(selection['context']['classes'])]
        for group,mask in guards:
            clusters=len(np.unique(inverse[mask]));enough=enough and clusters>=12
            if not mask.any():
                groups.append({'group':str(group),'clusters':0,'gain':None,'regression':False})
                continue
            gain=float(before[mask].mean()-after[mask].mean())
            harmful=bool(gain < -config['max_regression']*max(float(before[mask].mean()),1e-8))
            if harmful:harms.append(str(group))
            groups.append({'group':str(group),'clusters':clusters,'gain':gain,'regression':harmful})
        supported=enough and interval[0]>0 and not harms
        stat=next(row for row in selection['trials'] if row['action']==action)
        context={k:v for k,v in selection['context'].items() if k not in ('signals','feature_keys')}
        records.append({**context,'protocol':PROTOCOL,'action':action,
            'validation_gain_fraction':float(estimate/max(float(base.mean()),1e-8)),
            'control_comparison':{'estimate':estimate,'interval':interval,'status':'supports_validation_benefit' if supported else 'inconclusive',
                'control':'fine_tune','method':'feature-cluster paired Student interval; Bonferroni over retained trials',
                'family_confidence':.99,'comparisons':len(actions),'clusters':n},
            'group_check_performed':bool(enough),'group_regressions':harms,'group_evidence':groups,
            'negative_consequences':harms,'harm_observed':bool(estimate<0 or harms),
            'evidence_partition':'reserved_memory_control_validation','independent_evidence_rows':len(bank['y']),
            'evidence_feature_keys':sorted(set(bank['keys'])),
            'source_feature_keys':selection['context'].get('feature_keys',[]),
            'bank_sha256':hashlib.sha256(''.join(sorted(set(bank['keys']))).encode()).hexdigest(),
            'costs':{k:stat[k] for k in ('work_units','epochs','samples_seen','training_runs') if k in stat},
            'seed':config['seed'],'candidate_frozen_before_memory':True,'used_for_current_selection':False,
            'scope':'Independent reserved validation evidence conditional on owner-supplied original training provenance; never final test'})
    return records
