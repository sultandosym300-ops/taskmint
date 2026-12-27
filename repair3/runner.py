"""TaskMint 3.0 protocol entry point and bounded study configuration."""
METHODS = ("original", "finetune", "optuna", "data_centric", "taskmint2", "repair3_cold", "repair3_full", "specialist")
ISSUES = ("label_noise", "class_imbalance", "overfitting", "underfitting", "distribution_shift",
          "missing_features", "optimization", "poor_calibration", "data_leakage", "preprocessing", "clean")


def estimate_case_count(config):
    suite = config.get("suite", "both")
    tasks = config.get("controlled_tasks", ["regression", "classification"])
    issues = config.get("issues", list(ISSUES[:7]))
    controlled = sum(1 for issue in issues for task in tasks
                     if issue not in ("class_imbalance", "poor_calibration") or task == "classification")
    return len(config.get("seeds", [17])) * len(config.get("families", ["mlp", "linear"])) * (
        (controlled if suite in ("controlled", "both") else 0)
        + (len(config.get("datasets", ["diabetes", "breast_cancer", "wine"])) if suite in ("natural", "both") else 0))


def validate(config):
    from backend.repair_studies import RepairConfig
    result=RepairConfig.model_validate(config).model_dump()
    if result['metric']!='auto':
        tasks=set(result['controlled_tasks']) if result['suite'] in ('controlled','both') else set()
        if result['suite'] in ('natural','both'):
            tasks.update('regression' if d=='diabetes' else 'classification' for d in result['datasets'])
        for task in tasks:
            if result['metric'] not in (('mae','rmse') if task=='regression' else ('log_loss','error_rate')):
                raise ValueError('Primary metric does not match all requested task types; use auto')
    return result


from copy import deepcopy
import hashlib
import json
import platform
from time import monotonic,process_time
from uuid import uuid4

import numpy as np
from threadpoolctl import threadpool_limits

from repair3.adapters import build
from repair3.data import make_case,natural_case,opaque
from repair3.engine import select,predict,candidate,checkpoint,fingerprint
from research.evaluation import diagnose,interval,loss,paired_proof


def initialize(case,family,hidden,seed):
    data=case.observed.data
    model=build(family,data.task,len(data.features),data.classes,case.initial_spec.get('hidden') or hidden,seed,data.target_mean,data.target_scale)
    model.configure({'lr':case.initial_spec['lr']})
    curve=[]
    metric='mae' if data.task=='regression' else 'log_loss'
    for _ in range(case.initial_spec['epochs']):
        model.fit_epoch(data.x,data.y)
        curve.append(loss(data.y,model.predict(data.x),metric))
    temperature=case.initial_spec.get('temperature',1.)
    if temperature!=1 and data.task=='classification':
        if family=='mlp':
            model.model.coefs_[-1]/=temperature;model.model.intercepts_[-1]/=temperature
        else:
            model.model.coef_/=temperature;model.model.intercept_/=temperature
    return model,curve


def cases(config):
    for seed in config['seeds']:
        if config['suite'] in ('controlled','both'):
            for issue in config['issues']:
                for task in config['controlled_tasks']:
                    if issue in ('class_imbalance','poor_calibration') and task!='classification':continue
                    yield make_case(issue,task,seed),seed
        if config['suite'] in ('natural','both'):
            for dataset in config['datasets']:
                yield natural_case(dataset,seed),seed


def memory_records(selection,case_id):
    context=selection['context']
    records=[]
    for trial in selection['trials']:
        gain=trial.get('validation_gain',0)
        relative=gain/max(abs(selection['investigation']['observations']['validation_loss']),1e-8)
        records.append({**context,'protocol':'repair3','case_id':case_id,'action':trial['action'],
                        'validation_gain_fraction':relative,'validation_gain':gain,
                        'cpu_seconds':trial['cpu_seconds'],'wall_seconds':trial['wall_seconds'],
                        'uncertainty':trial.get('control_comparison',{'status':'legacy_no_isolated_control'}),
                        'settings':trial.get('settings',trial.get('params',{})),
                        'outcome':'improved_validation' if gain>0 else 'no_validation_benefit',
                        'failure_reason':None if gain>0 else 'This intervention did not improve baseline validation; a unique cause is not established.'})
    return records


def summarize(rows):
    result=[]
    for dataset,family in sorted({(r['dataset'],r['family']) for r in rows}):
        part=[r for r in rows if r['dataset']==dataset and r['family']==family]
        for method in sorted({r['method'] for r in part}):
            selected=[r for r in part if r['method']==method]
            contrasts={}
            for reference in ('original','finetune','optuna','data_centric','taskmint2','repair3_cold','specialist'):
                if reference==method:continue
                pairs=[(r,next((b for b in part if b['seed']==r['seed'] and b['method']==reference),None)) for r in selected]
                differences=[b['test_loss']-r['test_loss'] for r,b in pairs if b is not None]
                if not differences:continue
                estimate=interval(differences)
                estimate['conclusion']='exploratory_interval_favors_method' if estimate['low'] is not None and estimate['low']>0 else 'exploratory_interval_favors_reference' if estimate['high'] is not None and estimate['high']<0 else 'no_clear_advantage'
                estimate['positive_means']='method_has_lower_test_loss'
                contrasts[reference]=estimate
            result.append({'dataset':dataset,'family':family,'method':method,'metric':selected[0]['metric'],
                           'test_loss':interval([r['test_loss'] for r in selected]),
                           'cpu_seconds':interval([r['costs']['cpu_seconds'] for r in selected]),'contrasts':contrasts})
    return result


def diagnostic_scores(evaluations):
    scored=[e for e in evaluations if e['truth']['issue'] is not None]
    by_issue=[]
    for issue in sorted({e['truth']['issue'] for e in scored}):
        group=[e for e in scored if e['truth']['issue']==issue]
        expected='data_leakage' if issue=='preprocessing' else 'missing_features' if issue=='missing_features' else issue
        matches=sum(expected in e['suspected'] for e in group)
        top=sum(e['top_hypothesis']==expected for e in group)
        clean=issue=='clean'
        seeds=sorted({e['seed'] for e in group})
        per_seed=[np.mean([bool(e['suspected']) if clean else expected in e['suspected'] for e in group if e['seed']==seed]) for seed in seeds]
        alarms=sum(bool(e['suspected']) for e in group)/len(group)
        by_issue.append({'injected_issue':issue,'cases':len(group),'suspected_recall':None if clean else matches/len(group),
                         'top1_accuracy':None if clean else top/len(group),
                         'false_positive_rate':alarms if clean else None,'abstention_rate':1-alarms if clean else None,
                         'seed_interval':interval(per_seed),'high_confidence_false_diagnoses':sum(e['high_confidence_false_diagnoses'] for e in group)})
    return {'cases':len(scored),'by_issue':by_issue,'evaluations':evaluations,
            'scope':'Detection of an injected recipe, not proof it is the sole realized failure. Clean controls may still contain ordinary estimation error. Natural causes are unknown.',
            'score_threshold':.5,'high_confidence_threshold':.9}


def run_study(config,memory=None,emit=lambda event:None):
    config=validate(config)
    started,cpu=monotonic(),process_time()
    rows=[];investigations=[];memories=[];donors=[];donor_costs=[];manifests=[];evaluations=[]
    incoming=deepcopy(memory or [])
    with threadpool_limits(limits=1):
        if config['memory_warmup'] and 'repair3_full' in config['methods']:
            for family in config['families']:
                for task in ('regression','classification'):
                    for variant,issue in enumerate(('label_noise','underfitting')):
                        seed=9001+variant*151+(0 if task=='regression' else 997)
                        source=make_case(issue,task,seed,role='donor',source_variant=variant)
                        warm_started,warm_cpu=monotonic(),process_time()
                        baseline,curve=initialize(source,family,config['hidden'],seed)
                        emit({'type':'donor_started','family':family,'task':task,'source_id':source.observed.source_id,'test_access':False})
                        selection=select('repair3_cold',baseline,source.observed,config,[],seed,curve,lambda e:emit({**e,'phase':'donor'}))
                        source_id='donor-'+opaque(source.observed.name+family)[:16]
                        donors.extend(memory_records(selection,source_id))
                        donor_costs.append({'source_id':source.observed.source_id,'family':family,'task':task,
                                            'cpu_seconds':process_time()-warm_cpu,'wall_seconds':monotonic()-warm_started,
                                            'test_evaluations':0,'training_runs':selection['costs']['training_runs'],'epochs':selection['costs']['epochs']})
        frozen_memory=incoming+donors
        for case,seed in cases(config):
            for family in config['families']:
                setup_started,setup_cpu=monotonic(),process_time()
                baseline,curve=initialize(case,family,config['hidden'],seed)
                baseline_sha=fingerprint(baseline)
                case_id=opaque(case.observed.name+family+str(seed))[:24]
                metric=('mae' if case.observed.data.task=='regression' else 'log_loss') if config['metric']=='auto' else config['metric']
                # Named recipes are declassified only in output after all arm choices are frozen.
                label=(f"controlled/{case.truth['issue']}/{case.observed.data.task}" if case.truth['issue'] else case.observed.name)
                common={'cpu_seconds':process_time()-setup_cpu,'wall_seconds':monotonic()-setup_started,
                        'initial_training_epochs':case.initial_spec['epochs'],'initial_parameters':baseline.parameter_count()}
                selections=[]
                methods=config['methods'];rotation=seed%len(methods)
                for method in methods[rotation:]+methods[:rotation]:
                    emit({'type':'arm_started','case_id':case_id,'family':family,'seed':seed,'method':method})
                    selection=select(method,baseline,case.observed,config,frozen_memory,seed,curve,
                                     lambda e,m=method:emit({**e,'case_id':case_id,'method':m}),
                                     specialist_issue=case.truth['issue'] if method=='specialist' else None)
                    selections.append((method,selection))
                    memories.extend(memory_records(selection,case_id))
                emit({'type':'selection_frozen','case_id':case_id,'methods':[m for m,_ in selections],'test_access_before_freeze':False})
                full=next((s for m,s in selections if m=='repair3_full'),selections[0][1])
                finding=deepcopy(full['investigation'])
                finding.update({'case_id':case_id,'dataset':label,'seed':seed,'family':family,'task':case.observed.data.task})
                investigations.append(finding)
                expected=case.truth['issue']
                mapped='data_leakage' if expected=='preprocessing' else expected
                suspected=[h['id'] for h in finding['hypotheses'] if h['evidence_score']>=.5]
                high_false=sum(h['evidence_score']>=.9 and h['id']!=mapped for h in finding['hypotheses'])
                evaluations.append({'case_id':case_id,'dataset':label,'family':family,'seed':seed,'truth':case.truth,
                                    'suspected':suspected,'top_hypothesis':max(finding['hypotheses'],key=lambda h:h['evidence_score'])['id'],
                                    'high_confidence_false_diagnoses':high_false})
                manifests.append({'case_id':case_id,**case.manifest,'family':family,'truth':case.truth,'initial_spec':case.initial_spec})
                data=case.observed.data
                original_prediction=baseline.predict(case.test_x)
                groups=np.where(case.test_x[:,0]>np.median(data.x[:,0]),'feature_0_high','feature_0_low')
                for method,selection in selections:
                    proof_started,proof_cpu=monotonic(),process_time()
                    output=predict(selection['candidate'],case.test_x)
                    proof=paired_proof(case.test_y,original_prediction,output,metric,groups,seed,max(len(methods)-1,1))
                    row={'dataset':label,'seed':seed,'family':family,'task':data.task,'method':method,'metric':metric,
                         'investigation_id':case_id,'initial_checkpoint_sha256':baseline_sha,'initial_spec':case.initial_spec,
                         'common_setup_costs':common,'validation_loss':selection['validation_loss'],'test_loss':loss(case.test_y,output,metric),
                         'selected_action':selection['selected_action'],'decision_log':selection['decision_log'],'trials':selection['trials'],
                         'costs':selection['costs'],'legacy_policy':selection['legacy_policy'],'proof':proof,
                         'test_metrics':diagnose(case.test_y,output,data.task),'checkpoint':checkpoint(selection['candidate']),
                         'checkpoint_input_preprocessing':case.manifest['preprocessing'],
                         'proof_costs':{'cpu_seconds':process_time()-proof_cpu,'wall_seconds':monotonic()-proof_started},
                         'specialist_information':'Injected defect type supplied, no oracle labels or features' if method=='specialist' else None}
                    rows.append(row)
                    emit({'type':'arm_evaluated','case_id':case_id,'method':method,'validation_loss':row['validation_loss'],
                          'test_loss':row['test_loss'],'costs':row['costs']})
    import sklearn,optuna
    return {'id':uuid4().hex,'protocol':'taskmint.repair-scientist/3.0','config':config,'rows':rows,
            'investigations':investigations,'decision_logs':[{'case_id':r['investigation_id'],'method':r['method'],**d} for r in rows for d in r['decision_log']],
            'memory_influences':[{'target_case_id':r['investigation_id'],'method':r['method'],'trial':d['trial'],**m} for r in rows for d in r['decision_log'] for m in d['memory_influences']],
            'controlled_diagnostic_scores':diagnostic_scores(evaluations),'comparisons':summarize(rows),
            'memory_cases':donors+memories,'donor_costs':donor_costs,'dataset_manifests':manifests,
            'total_costs':{'cpu_seconds':process_time()-cpu,'wall_seconds':monotonic()-started,'gpu_seconds':0},
            'environment':{'numpy':np.__version__,'sklearn':sklearn.__version__,'optuna':optuna.__version__,
                           'platform':platform.platform(),'device':'cpu','threads':1,'families':['sklearn MLP ReLU Adam','sklearn SGD linear']},
            'limitations':[
                'Exploratory mechanism study, not proof of universal AI repair or causal identification.',
                'Evidence scores are heuristic, not calibrated probabilities. Known injected recipes need not be the only realized failure.',
                'Natural-data causes are not labeled. Their hypotheses cannot be scored against an invented ground truth.',
                'Missing features and concept/label shift are not uniquely identifiable from these observations. No missing feature or clean label oracle is used.',
                'Filtering OOF disagreement may remove valid hard examples. Review recommendations are not automatic label corrections.',
                'Validation is reused for diagnosis, selection and early stopping. Paired validation controls remain exploratory.',
                'All arms start with identical original weights. Capacity interventions preserve the initial prediction but change parameter counts and computational work.',
                'Equal trial, epoch and CPU/wall ceilings are not equal realized compute; atomic library calls may overshoot caps.',
                'Diagnostics, OOF fits, search and calibration are charged per arm. Shared initialization, proof and donor history are separately recorded.',
                'Generated independent donor sources are related synthetic tasks, not evidence of universal transfer. Correlated source/action histories are deduplicated.',
                'TASKMINT 2.0 arm calls the existing MLP selection code; linear models use a clearly labeled port of fixed training priorities.',
                'The default study has seven arms. Optional specialist receives the known injected defect type as an explicitly advantaged positive-control baseline.',
                'Controlled seeds generate fresh samples. Natural-data resplits overlap, and their seed intervals are conditional, not independent dataset replications.',
                'No GPU execution was used or inferred from available hardware. Existing 2.0 optional CUDA code remains separate.',
            ]}
