"""Actual donor experiments; no invented favorable history or target-test reuse."""
from time import monotonic,process_time

import numpy as np
from scipy.special import expit
from scipy.stats import t

from reliable.benchmark import make_control
from reliable.diagnosis import diagnose,paired_test
from reliable.memory import PROTOCOL
from reliable.search import improve
from repair3.engine import train_action,predict,select
from research.evaluation import individual_loss,loss,interval


def independent_memory_holdout(task,seed):
    rng=np.random.default_rng(seed+700000)
    x=rng.normal(size=(500,6));x[:,2]=.4*x[:,0]+np.sqrt(.84)*x[:,2]
    signal=1.4*x[:,0]-.8*x[:,1]+.5*x[:,3]
    y=signal+rng.normal(0,.45,len(x)) if task=='regression' else (rng.random(len(x))<expit(signal)).astype(int)
    return x,y


def donor_records():
    rows=[];costs=[]
    for task in ('regression','classification'):
        metric='mae' if task=='regression' else 'log_loss'
        for seed in range(3000,3004):
            observed,model,_,_,manifest=make_control(task,seed,'donor','optimization')
            investigation=diagnose(observed,model,seed)
            candidates={}
            for action in ('fine_tune','learning_rate'):
                candidate,stats=train_action(model,observed,investigation,{'id':action},4,metric,
                                             monotonic()+10,process_time()+10,seed,lambda event:None)
                candidates[action]=candidate
                costs.append({'source_id':observed.source_id,'action':action,**stats})
            # Reserved donor evidence partition is generated independently AFTER
            # both candidates freeze. It is not target test data or selection data.
            x,y=independent_memory_holdout(task,seed)
            control=predict(candidates['fine_tune'],x);repair=predict(candidates['learning_rate'],x)
            base=individual_loss(y,control,metric);after=individual_loss(y,repair,metric)
            test=paired_test(base-after)
            se=float((base-after).std(ddof=1)/np.sqrt(len(y)))
            radius=float(t.ppf(.995,len(y)-1)*se)
            test['interval']=[test['estimate']-radius,test['estimate']+radius]
            test['status']='supports_validation_benefit' if test['interval'][0]>0 else 'inconclusive'
            groups=x[:,0]>0;regressions=[]
            for group in (False,True):
                mask=groups==group
                if after[mask].mean()>base[mask].mean()*1.05:regressions.append(str(group))
            rows.append({'protocol':PROTOCOL,'source_id':observed.source_id,'case_id':observed.name,
                         'task':task,'metric':metric,'classes':observed.data.classes,'family':model.family,
                         'features':6,'rows':len(observed.data.x),'action':'learning_rate',
                         'validation_gain_fraction':float((base.mean()-after.mean())/max(base.mean(),1e-8)),
                         'control_comparison':test,'group_check_performed':True,'group_regressions':regressions,
                         'evidence_partition':'independently generated reserved donor transfer-validation; never target test',
                         'independent_evidence_rows':len(y),'seed':seed,
                         'negative_consequences':regressions,'generator':manifest['generator']})
    return rows,costs


def run_memory_benchmark():
    donors,donor_costs=donor_records()
    rows=[]
    for task in ('regression','classification'):
        metric='mae' if task=='regression' else 'log_loss'
        for seed in range(20000,20006):
            observed,model,test_x,test_y,manifest=make_control(task,seed,'memory_target','optimization')
            config={'metric':metric,'seed':seed,'seconds':10.,'trials':3,'epochs':4,'max_risk':.45,
                    'allowed_interventions':['fine_tune','learning_rate','regularize','capacity'],
                    'max_regression':.05,'memory_enabled':False}
            frozen={}
            for method in ('cold','gated_memory','standard_finetune','optuna'):
                if method=='optuna':
                    # Same work ceilings, actual TPE in the existing preserved baseline.
                    selection=select('optuna',model,observed,config,[],seed,None,lambda event:None)
                else:
                    settings={**config,'memory_enabled':method=='gated_memory'}
                    if method=='standard_finetune':settings.update(trials=1,epochs=12,allowed_interventions=['fine_tune'])
                    selection=improve(observed,model,settings,donors,lambda event:None)
                frozen[method]=selection
            # All selections are frozen before a single final target-test stage.
            for method,selection in frozen.items():
                rows.append({'source_id':observed.source_id,'seed':seed,'task':task,'method':method,'metric':metric,
                             'test_loss':loss(test_y,predict(selection['candidate'],test_x),metric),
                             'validation_loss':selection['validation_loss'],'selected_action':selection['selected_action'],
                             'actions':[trial['action'] for trial in selection['trials']],
                             'costs':selection['costs'],'memory':selection.get('memory',{'enabled':False}),
                             'selection_frozen_before_test':True})
    comparisons=[]
    for task in ('regression','classification'):
        subset=[r for r in rows if r['task']==task]
        for reference in ('cold','standard_finetune','optuna'):
            gains=[];wins=losses=ties=0
            for warm in [r for r in subset if r['method']=='gated_memory']:
                other=next(r for r in subset if r['method']==reference and r['seed']==warm['seed'])
                gain=other['test_loss']-warm['test_loss'];gains.append(gain)
                wins+=gain>1e-12;losses+=gain < -1e-12;ties+=abs(gain)<=1e-12
            comparisons.append({'task':task,'reference':reference,'gain_positive_favors_gated_memory':interval(gains),
                                'wins':wins,'losses':losses,'ties':ties})
    warm=[r for r in rows if r['method']=='gated_memory']
    return {'donor_records':donors,'donor_costs':donor_costs,'rows':rows,'comparisons':comparisons,
            'summary':{'target_tasks':len(warm),'donors':len(donors),
                       'targets_with_memory_influence':sum(not r['memory']['abstained'] for r in warm),
                       'memory_advantage_proven':False,'default_enabled':False,
                       'conclusion':'Population transfer benefit remains unproven. Current measured effects and abstentions are reported without tuning target evaluation.'},
            'equal_budget':'Targets share 3 trials x 4 epochs; standard finetune uses 1 x 12. All arms share wall/CPU caps, cloned checkpoints and fixed splits. Donor acquisition cost reported separately.',
            'limitations':['Only online learning-rate donors for intentionally zeroed linear models',
                           'Donor and target seeds and sources differ, but generator families match',
                           'TPE baseline historical action domain differs and its diagnosis overhead is included',
                           'This small experiment cannot establish general memory advantage']}
