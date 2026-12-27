import numpy as np
import pytest
from dataclasses import replace
from repair3.adapters import build
from repair3.data import Observed
from research.data import SelectionData


def fixture(seed=17):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(900,4)); y=2*x[:,0]-.7*x[:,1]+rng.normal(0,.3,900)
    data=SelectionData(x[:400],y[:400],x[400:500],y[400:500],x[500:700],y[500:700],
                       'regression',0,'fixture',('a','b','c','d'),0.,1.,'independent')
    observed=Observed(data,'source-'+str(seed),'fixture',{})
    model=build('linear','regression',4,0,8,seed)
    for _ in range(160):model.fit_epoch(data.x,data.y)
    return observed,model


def test_clean_converged_control_abstains_and_shift_is_detected_without_causal_claim():
    from reliable.diagnosis import diagnose
    observed,model=fixture()
    clean=diagnose(observed,model,17)
    assert clean['overall_state']=='No confirmed problem'
    shifted=replace(observed,data=replace(observed.data,validation_x=observed.data.validation_x+2))
    result=diagnose(shifted,model,17)
    finding=next(f for f in result['findings'] if f['id']=='distribution_shift')
    assert finding['state']=='Confirmed problem'
    assert finding['causal_status']=='unproven'
    assert all(f['state'] in {'No confirmed problem','Insufficient evidence','Confirmed problem'} for f in result['findings'])
    assert result['calibration']['evaluation_used_for_tuning'] is False
    missing=next(f for f in result['findings'] if f['id']=='missing_features')
    assert missing['state']=='Insufficient evidence' and missing['causal_status']=='not_identifiable'


def test_untrained_predictor_fails_against_independent_reference_and_small_sample_abstains():
    from reliable.diagnosis import diagnose
    observed,model=fixture()
    model.model.coef_[:]=0;model.model.intercept_[:]=0
    result=diagnose(observed,model,3)
    assert next(f for f in result['findings'] if f['id']=='reference_underperformance')['state']=='Confirmed problem'
    tiny=replace(observed,data=replace(observed.data,validation_x=observed.data.validation_x[:8],validation_y=observed.data.validation_y[:8]))
    assert diagnose(tiny,model,3)['overall_state']=='Insufficient evidence'


def test_family_outcome_changes_next_untried_action_and_cpu_does_not():
    from reliable.search import rank_actions
    actions=[{'id':'lr','action_class':'training','base':.2,'risk':.1,'cost':1},
             {'id':'capacity','action_class':'model','base':.2,'risk':.1,'cost':1}]
    good=[{'action':'fine_tune','action_class':'training','validation_gain_fraction':.5,'work_units':1,'cpu_seconds':.1}]
    bad=[{**good[0],'validation_gain_fraction':-.5}]
    assert rank_actions(actions,good,{})[0]['id']=='lr'
    assert rank_actions(actions,bad,{})[0]['id']=='capacity'
    assert rank_actions(actions,good,{})==rank_actions(actions,[{**good[0],'cpu_seconds':999}],{})


def test_memory_requires_independent_control_evidence_and_blocks_negative_transfer():
    from reliable.memory import advise
    context={'source_id':'target','task':'regression','metric':'mae','classes':0,'family':'linear','rows':400,'features':4}
    raw={**context,'source_id':'donor','action':'capacity','validation_gain_fraction':.4}
    assert advise(context,[raw])['priors']=={}
    proven={**raw,'control_comparison':{'interval':[.1,.3],'status':'supports_validation_benefit'},
            'group_check_performed':True,'group_regressions':[],'protocol':'taskmint.reliable-memory/1'}
    rows=[{**proven,'source_id':'donor'+str(i)} for i in range(3)]
    assert 0<advise(context,rows)['priors']['capacity']<=.12
    assert advise(context,[*rows,{**proven,'source_id':'negative','validation_gain_fraction':-.1}])['priors']=={}
    assert advise(context,[{**r,'family':'mlp'} for r in rows])['priors']=={}


def test_real_search_is_bounded_reproducible_and_does_not_mutate_baseline():
    from reliable.search import improve
    from repair3.engine import fingerprint
    observed,model=fixture()
    before=fingerprint(model)
    config={'metric':'mae','seed':17,'seconds':10,'trials':3,'epochs':2,'max_risk':.3,
            'allowed_interventions':['fine_tune','learning_rate','regularize'],'max_regression':.05}
    a=improve(observed,model,config);b=improve(observed,model,config)
    assert fingerprint(model)==before
    assert a['selected_action']==b['selected_action']
    assert [d['alternatives'] for d in a['decision_log']]==[d['alternatives'] for d in b['decision_log']]
    assert a['costs']['epochs']<=6 and len(a['trials'])<=3
    assert a['memory']['enabled'] is False
    with pytest.raises(ValueError):improve(observed,model,{**config,'allowed_interventions':['shell_exec']})


def test_advisory_actions_cannot_escape_user_action_mask_or_become_truth():
    from reliable.search import improve
    observed,model=fixture()
    config={'trials':1,'epochs':1,'seconds':10,'allowed_interventions':['fine_tune'],
            'advisory_actions':['capacity'],'max_risk':.1}
    result=improve(observed,model,config)
    assert [trial['action'] for trial in result['trials']]==['fine_tune']
    assert result['advisory']['causal_authority'] is False
    with pytest.raises(ValueError):improve(observed,model,{**config,'advisory_actions':['shell_exec']})


def test_validation_group_guard_rejects_a_mean_gain_that_harms_a_group():
    from reliable.search import validation_groups
    # Candidate gains .4 on majority but worsens the minority by .5.
    y=np.zeros(100);before=np.ones(100);after=np.r_[np.full(80,.6),np.full(20,1.5)]
    groups=np.r_[np.zeros(80),np.ones(20)]
    report=validation_groups(y,before,after,'mae',groups,.05)
    assert not report['accepted']
    assert any(row['regression'] for row in report['groups'])


def test_unsafe_or_empty_memory_evidence_cannot_influence_search():
    from reliable.memory import advise
    context={'source_id':'target','task':'regression','metric':'mae','classes':0,'family':'linear','rows':400,'features':4}
    record={**context,'source_id':'donor','action':'capacity','validation_gain_fraction':float('nan'),
            'protocol':'taskmint.reliable-memory/1','control_comparison':{'interval':[1,2]},
            'group_check_performed':True,'group_regressions':[]}
    result=advise(context,[record,{'source_id':'target'},None])
    assert not result['priors'] and result['abstained']


def test_healthy_control_count_meets_two_sided_exact_fpr_precision_target():
    from reliable.benchmark import binomial_interval, minimum_healthy_controls

    count = minimum_healthy_controls(target_fpr=.05, confidence=.95)

    assert count == 72
    assert binomial_interval(0, count)[1] <= .05
    assert binomial_interval(0, count - 1)[1] > .05


def test_healthy_control_count_rejects_invalid_precision_requests():
    from reliable.benchmark import minimum_healthy_controls

    with pytest.raises(ValueError):
        minimum_healthy_controls(target_fpr=0, confidence=.95)
    with pytest.raises(ValueError):
        minimum_healthy_controls(target_fpr=.05, confidence=.5)
