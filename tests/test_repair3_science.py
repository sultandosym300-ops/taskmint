import numpy as np
import pytest

from repair3.adapters import build
from repair3.data import make_case
from repair3.engine import candidate,checkpoint,predict,restore


def test_numeric_adapter_has_shared_evaluation_contract():
    x=np.random.default_rng(9).normal(size=(80,3));y=2*x[:,0]
    for family in ('mlp','linear'):
        model=build(family,'regression',3,0,8,9).fit_epoch(x,y)
        result=model.evaluate(x,y,'mae')
        assert result['primary_loss']>=0 and 'r2' in result['metrics']


def test_candidate_checkpoint_restores_transform_without_python_objects():
    x=np.random.default_rng(9).normal(size=(80,3));y=(x[:,0]>0).astype(int)
    model=build('linear','classification',3,2,8,9).fit_epoch(x,y)
    value=candidate(model,.75,[1])
    assert np.allclose(predict(value,x),predict(restore(checkpoint(value)),x),atol=1e-10)
    with pytest.raises(ValueError):restore({'pickle':'unsafe'})


def test_leakage_recipe_has_no_post_outcome_feature_on_validation_or_test():
    case=make_case('data_leakage','classification',9)
    data=case.observed.data
    # A declared unavailable feature cannot be supplied with validation labels either.
    index=case.observed.metadata['unavailable_at_inference'][0]
    assert np.unique(data.validation_x[:,index]).size==1
    assert np.unique(case.test_x[:,index]).size==1


def test_known_noise_fraction_and_no_false_confident_clean_cause():
    from repair3.diagnosis import investigate
    corrupted=make_case('label_noise','regression',9)
    assert corrupted.truth['injected_fraction']==pytest.approx(.1)
    case=make_case('clean','classification',9)
    data=case.observed.data
    model=build('linear',data.task,len(data.features),data.classes,8,9).fit_epoch(data.x,data.y)
    finding=investigate(case.observed,model,9)
    assert all(h['causal_status']=='unproven' for h in finding['hypotheses'])
    assert all(h['evidence_score']<.9 for h in finding['hypotheses'])


def test_only_explicit_review_records_can_correct_labels():
    from repair3.engine import reviewed_targets
    from dataclasses import replace
    case=make_case('label_noise','classification',9)
    observed=case.observed
    assert np.array_equal(reviewed_targets(observed),observed.data.y)
    record={'index':0,'target':int(1-observed.data.y[0]),'status':'confirmed','evidence':'independent reviewer record 17'}
    reviewed=replace(observed,metadata={**observed.metadata,'label_reviews':[record]})
    assert reviewed_targets(reviewed)[0]==record['target']
    invalid=replace(observed,metadata={**observed.metadata,'label_reviews':[{**record,'evidence':''}]})
    with pytest.raises(ValueError):reviewed_targets(invalid)


def test_clean_controls_report_false_alarms_instead_of_impossible_class_accuracy():
    from repair3.runner import diagnostic_scores
    rows=[{'truth':{'issue':'clean'},'seed':1,'suspected':['underfitting'],'top_hypothesis':'underfitting','high_confidence_false_diagnoses':0},
          {'truth':{'issue':'clean'},'seed':2,'suspected':[],'top_hypothesis':'optimization','high_confidence_false_diagnoses':0}]
    score=diagnostic_scores(rows)['by_issue'][0]
    assert score['top1_accuracy'] is None and score['suspected_recall'] is None
    assert score['false_positive_rate']==.5 and score['abstention_rate']==.5


def test_optional_scheduler_is_real_and_excluded_from_published_default_domain():
    from repair3.engine import actions_for,train_action
    from repair3.runner import initialize
    from repair3.diagnosis import investigate
    from time import monotonic,process_time
    case=make_case('clean','regression',41)
    baseline,curve=initialize(case,'linear',8,41)
    investigation=investigate(case.observed,baseline,41,curve)
    ordinary=actions_for(case.observed,baseline,investigation)
    extended=actions_for(case.observed,baseline,investigation,include_scheduler=True)
    assert 'scheduler' not in [a['id'] for a in ordinary]
    scheduled=next(a for a in extended if a['id']=='scheduler')
    fixed=next(a for a in ordinary if a['id']=='fine_tune')
    a,stats=train_action(baseline,case.observed,investigation,scheduled,4,'mae',monotonic()+10,process_time()+10,41,lambda e:None)
    b,_=train_action(baseline,case.observed,investigation,fixed,4,'mae',monotonic()+10,process_time()+10,41,lambda e:None)
    assert stats['schedule']=='inverse_time'
    assert not np.array_equal(predict(a,case.test_x),predict(b,case.test_x))
