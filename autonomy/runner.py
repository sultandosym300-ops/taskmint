"""Real bounded selection; final test never enters search or memory."""
import hashlib
import json
from time import monotonic, process_time

import numpy as np

from autonomy.proof import verify
from autonomy.tabular import prepare, package_for
from repair3.engine import candidate, predict, fingerprint, checkpoint


def frozen_package(value, meta):
    """Fold candidate transforms into numeric weights for a standalone reloadable download."""
    model = value['model'].clone()
    zero = set(value['zero'])
    if model.family == 'mlp':
        model.model.coefs_[0][list(zero)] = 0
        if model.task == 'classification':
            model.model.coefs_[-1] /= value['temperature']
            model.model.intercepts_[-1] /= value['temperature']
    else:
        columns = list(zero) + [model.input_features+i for i, pair in enumerate(model.feature_map) if zero.intersection(pair)]
        model.model.coef_[..., columns] = 0
        if model.task == 'classification':
            model.model.coef_ /= value['temperature']
            model.model.intercept_ /= value['temperature']
    return package_for(model, meta)


def run_uploaded(payload, raw, config, memory=None, emit=lambda event:None):
    from reliable.search import improve
    started, cpu = monotonic(), process_time()
    baseline, meta, observed, test, manifest, bank = prepare(payload, raw, config['seed'],include_memory=True)
    emit({'type':'inspect','stage':'diagnose','parameters':baseline.parameter_count(), 'rows':manifest['rows']})
    original_hash = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    baseline_adapter_hash = fingerprint(baseline)
    remaining = max(.01, config['seconds']-(monotonic()-started))
    # Search receives a private copy. The baseline retained for proof and rollback
    # cannot be changed by a faulty or adversarial strategy implementation.
    selection = improve(observed, baseline.clone(), {**config, 'seconds':remaining}, memory, emit)
    selected = selection['candidate']
    trial_parent_hashes = [trial.get('initial_checkpoint_sha256') for trial in selection.get('trials', [])]
    candidate_lineage = selection.get('lineage')
    selected_checkpoint_hash = hashlib.sha256(json.dumps(checkpoint(selected),sort_keys=True,allow_nan=False).encode()).hexdigest()
    if (not isinstance(candidate_lineage,dict)
            or candidate_lineage.get('format') != 'taskmint.repair-lineage/1'
            or candidate_lineage.get('baseline_adapter_sha256') != baseline_adapter_hash
            or candidate_lineage.get('candidate_checkpoint_sha256') != selected_checkpoint_hash
            or any(parent != baseline_adapter_hash for parent in trial_parent_hashes)
            or any(not isinstance(trial.get('candidate_checkpoint_sha256'),str) or len(trial['candidate_checkpoint_sha256']) != 64 for trial in selection.get('trials', []))):
        raise ValueError('Candidate lineage does not match the immutable uploaded baseline or checkpoint')
    candidate_parent_hash = baseline_adapter_hash
    if fingerprint(baseline) != baseline_adapter_hash:
        raise ValueError('Uploaded baseline changed during candidate selection')
    serialized = frozen_package(selected, meta)
    frozen_hash = hashlib.sha256(json.dumps(serialized,sort_keys=True,allow_nan=False).encode()).hexdigest()
    emit({'type':'freeze','stage':'verify','sha256':frozen_hash,'message':'Candidate frozen before sealed evaluation'})
    from autonomy.memory import collect
    memory_cases=collect(selection,bank,config)
    emit({'type':'memory_evidence','cases':len(memory_cases),'partition':'reserved_memory_control_validation',
          'current_selection_affected':False})
    before, after = predict(candidate(baseline), test['x']), predict(selected, test['x'])
    if fingerprint(baseline) != baseline_adapter_hash:
        raise ValueError('Uploaded baseline changed before independent verification')
    proof = verify(test['y'], before, after, test['x'], test['groups'], config['metric'], config['seed'], config['max_regression'])
    if fingerprint(baseline) != baseline_adapter_hash:
        raise ValueError('Uploaded baseline changed during independent verification')
    emit({'type':'proof','stage':'complete','accepted':proof['accepted'],'gain':proof['baseline']-proof['candidate']})
    report_selection = {k:v for k,v in selection.items() if k != 'candidate' and not k.startswith('_')}
    result = {'protocol':'autonomy','domain':'tabular', 'diagnosis':selection.get('investigation',{}),
              'selection':report_selection, 'proof':proof, 'manifest':manifest,
              'lineage':{'format':'taskmint.repair-lineage/1','baseline_payload_sha256':original_hash,
                         'baseline_adapter_sha256':baseline_adapter_hash,
                         'candidate_parent_sha256':candidate_parent_hash,
                         'candidate_artifact_sha256':frozen_hash,
                         'strategy_trial_parent_sha256':trial_parent_hashes,
                         'selection_checkpoint_sha256':selected_checkpoint_hash,
                         'candidate_frozen_before_independent_test':True,
                         'selected_version':'candidate' if proof['accepted'] else 'original'},
              'original':{'sha256':original_hash,'preserved':True},
              'selected':{'version':'candidate' if proof['accepted'] else 'original','sha256':frozen_hash if proof['accepted'] else original_hash},
              'costs':{'wall_seconds':monotonic()-started,'cpu_seconds':process_time()-cpu},
              'memory_cases':memory_cases,
              'memory_collection':{'rows':len(bank['y']),'cases':len(memory_cases),
                  'status':'independent_control_evaluated' if selection.get('_control_candidate') is not None else 'no_permitted_fine_tune_control',
                  'used_for_current_selection':False,'final_test_accessed':False},
              'limitations':['Conditional held-out evidence, not universal improvement proof.',
                 'Original model training provenance is supplied by the owner and cannot be reconstructed.',
                 'Group guard is an observed tolerance check, not a guarantee on future deployment distributions.',
                 'Final test results never enter Repair Memory.']}
    return result, serialized
