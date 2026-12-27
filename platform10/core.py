"""Deterministic, executable planning. Free text never becomes executable code."""
import re


CATALOG = {
    'world': {'engine': 'World', 'task': 'virtual_control', 'input': 'simulated robot sensors', 'output': 'virtual ground-navigation actions', 'source': 'procedural MuJoCo simulated warehouse/maze; not real-world control'},
    'digits': {'engine': 'Vision', 'task': 'classification', 'input': '8x8 handwritten digit images', 'output': 'digit 0-9', 'source': 'sklearn packaged real Digits'},
    'sms': {'engine': 'Language', 'task': 'classification', 'input': 'SMS text', 'output': 'spam/ham', 'source': 'UCI SMS Spam Collection; local pretrained BERT-tiny'},
    'wine': {'engine': 'Signal', 'task': 'classification', 'input': '13 numeric wine chemistry features', 'output': 'wine cultivar', 'source': 'sklearn packaged UCI Wine (CC BY 4.0)'},
    'csv_classification': {'engine': 'Signal', 'task': 'classification', 'input': 'owner labeled numeric CSV', 'output': 'class label', 'source': 'owner supplied CSV with rights attestation'},
    'csv_regression': {'engine': 'Signal', 'task': 'regression', 'input': 'owner numeric CSV', 'output': 'numeric target', 'source': 'owner supplied CSV with rights attestation'},
    'timeseries': {'engine': 'Signal', 'task': 'regression', 'input': 'owner chronological numeric CSV', 'output': 'one next value from 8 past observations', 'source': 'owner supplied CSV with rights attestation'},
    'audio': {'engine': 'Signal', 'task': 'classification', 'input': 'owner labeled PCM WAV recordings', 'output': 'recording class', 'source': 'owner supplied WAV with rights attestation'},
}


def plan_request(request, dataset=None, seed=17, seconds=20, **kwargs):
    if not isinstance(request, str) or not 3 <= len(request.strip()) <= 2000:
        raise ValueError('Describe a task in 3 to 2000 characters')
    if not isinstance(seed, int) or not 0 <= seed <= 1000000 or not 1 <= float(seconds) <= 180:
        raise ValueError('Seed or local CPU budget is outside supported bounds')
    if kwargs.get('csv_text') and kwargs.get('audio_records'):
        raise ValueError('Choose one supplied data modality')
    if dataset is None:
        dataset = 'csv' if kwargs.get('csv_text') else 'audio' if kwargs.get('audio_records') else None
    if kwargs.get('csv_text') and dataset != 'csv' or kwargs.get('audio_records') and dataset != 'audio':
        raise ValueError('Supplied data does not match the selected dataset source')
    text = request.casefold()
    blocked = ('medical', 'diagnos', 'медицин', 'диагноз', 'weapon', 'оруж', 'real world', 'реальном мир', 'дрон', 'drone', 'os.system', 'execute python')
    kind, local_advice = None, None
    if not any(word in text for word in blocked):
        if any(word in text for word in ('warehouse','maze','склад','лабиринт')) and any(word in text for word in ('virtual','simulat','виртуаль','симуля')):
            kind = 'world'
        elif any(word in text for word in ('robot','робот')):
            kind = None
        elif any(word in text for word in ('spoken digit', 'spoken-digit', 'произнесенн')):
            kind = 'audio'
        elif any(word in text for word in ('digits', 'handwritten', 'цифр', 'рукопис')):
            kind = 'digits'
        elif any(word in text for word in ('sms', 'spam', 'смс', 'спам')):
            kind = 'sms'
        elif any(word in text for word in ('wine', 'вина', 'виноград', 'вино')):
            kind = 'wine'
        elif any(word in text for word in ('audio', 'sound', 'wav', 'аудио', 'зву')):
            kind = 'audio'
        elif any(word in text for word in ('forecast', 'time series', 'timeseries', 'прогноз', 'временн', 'электроэнерг')):
            kind = 'timeseries'
        elif any(word in text for word in ('regress', 'регресс')):
            kind = 'csv_regression'
        elif any(word in text for word in ('tabular', 'csv', 'таблич')) and any(word in text for word in ('class', 'классиф')):
            kind = 'csv_classification'
    if kind is None and kwargs.get('use_local_planner') and not any(word in text for word in blocked):
        from .local_planner import suggest_adapter, validate_proposal, SAFETY_TERMS
        local_advice = suggest_adapter(request) if not any(word in text for word in SAFETY_TERMS) else {'status':'abstained','reason':'safety_or_unsupported_domain_guard'}
        kind = validate_proposal(request,local_advice.get('adapter'),{'dataset':dataset,**kwargs})
        local_advice['authority'] = 'advisory_validated_catalog_only'
        local_advice['accepted_by_guards'] = kind is not None
    if kind is None:
        return {'version': '10.0', 'status': 'unsupported', 'request': request,
                'reason': 'No executable safe adapter matches this request. General vision, medical decisions and real-world control are not supported here.',
                'supported_catalog': list(CATALOG), 'executable': False,
                'local_planner':local_advice or {'status':'not_used','reason':'disabled_or_safety_guard'}}
    if dataset == 'csv' and kind == 'wine':
        kind = 'csv_regression' if any(word in text for word in ('regress','регресс')) else 'csv_classification'
    if dataset == 'spoken_digits' and kind != 'audio' or dataset == 'csv' and kind in ('digits','sms','audio') or dataset == 'audio' and kind != 'audio' or dataset == 'wine' and kind != 'wine':
        raise ValueError('Dataset selection does not match the requested task')
    builtin_audio = kind == 'audio' and dataset != 'audio' and (dataset == 'spoken_digits' or 'spoken digit' in text or 'произнесенн' in text)
    builtin_series = kind == 'timeseries' and dataset != 'csv' and ('co2' in text or 'carbon dioxide' in text)
    needs = kind not in ('wine','digits','sms','world') and not builtin_audio and not builtin_series and not (kwargs.get('csv_text') or kwargs.get('audio_records'))
    entry = CATALOG[kind]
    if builtin_audio:
        entry = entry | {'source':'Pinned Free Spoken Digit Dataset CC BY-SA 4.0; small public download cached locally', 'output':'spoken digit 0 or 1, one recorded speaker'}
    if builtin_series:
        entry = entry | {'source':'NOAA GML public scientific monthly CO2 data, citation requested', 'input':'Mauna Loa monthly CO2 1990-2019; 8 lag features', 'output':'next monthly CO2 observation'}
    return {'version': '10.0', 'status': 'needs_data' if needs else 'ready', 'executable': not needs, 'builtin_audio': builtin_audio, 'builtin_series': builtin_series,
            'local_planner':local_advice or {'status':'not_needed','reason':'deterministic_catalog_match'},
            'request': request, 'adapter': kind, **entry, 'seed': seed, 'seconds': float(seconds),
            'knowledge': ['source provenance and license', 'label definition', 'validation split and leakage prevention', 'signal features' if kind == 'audio' else 'numeric feature schema'],
            'architectures': ['Gaussian PPO actor-critic'] if kind == 'world' else (['small CPU CNN'] if kind == 'digits' else ['pretrained BERT-tiny and linear head'] if kind == 'sms' else ['dummy baseline', 'standardized logistic regression C=0.1,1,10']) if entry['task'] == 'classification' else ['mean/persistence baseline', 'standardized ridge alpha=0.1,1,10'],
            'metric': 'episode_return' if kind == 'world' else 'log_loss' if entry['task'] == 'classification' else 'mae',
            'environment': 'MuJoCo physical simulation only' if kind == 'world' else 'bounded local CPU supervised learning; no 3D environment required',
            'stop_criteria': ['three predefined candidates or CPU/wall budget', 'user cancellation at stage boundaries'],
            'risks': ['Small holdout estimates have uncertainty', 'No production or safety certification', 'Owner data requires truthful labels and legal rights', 'No automatic labels are invented'],
            'planner': 'deterministic catalog; optional LLM advice cannot change executable operations'}


def run_task(config, emit=lambda event: None):
    from .data import prepare
    from .training import train
    from .exporting import bundle
    plan = plan_request(**{key: value for key, value in config.items() if key != 'protocol'})
    if not plan['executable']:
        raise ValueError(plan.get('reason', 'Supply labeled owner data before training'))
    emit({'type': 'plan_validated', 'plan': plan})
    if plan['adapter'] == 'world':
        from worlds10.training import run_task as run_world
        result = run_world(config, emit)
        result['core_plan'] = plan
        return result
    if plan['adapter'] in ('digits','sms'):
        domain = 'vision' if plan['adapter'] == 'digits' else 'transformer'
        if domain == 'vision':
            from domains.vision import run_experiment
        else:
            from domains.transformer import run_experiment
        result = run_experiment(config, emit)
        from domains.export import standalone_bundle
        for blob in result['artifact_blobs']:
            blob['payload'] = standalone_bundle(domain, blob['payload'], {key:value for key,value in result.items() if key != 'artifact_blobs'})
            blob['format'], blob['filename'] = 'zip', f'taskmint-{domain}-{blob["role"]}.zip'
        result.update({'plan':plan, 'version':'10.0', 'metrics':{'baseline':result['baseline'], 'candidate':result['candidate']},
                       'limitations':plan['risks'] + ['This pretrained/CNN adapter does not support candidate checkpoint resume in Core']})
        return result
    data = prepare(plan, config, emit)
    emit({'type': 'dataset_prepared', 'dataset': data['manifest']})
    result, baseline, candidate = train(plan, data, config, emit)
    result.update({'version': '10.0', 'plan': plan, 'dataset': data['manifest'],
                   'example_input': data['X'][data['splits']['test'][:1]].tolist(),
                   'limitations': plan['risks'], 'memory_cases': [],
                   'knowledge': {'source': data['manifest']['source'], 'status': 'used_verified_packaged_or_owner_data',
                                 'online_search': 'not_required_for_this_adapter'}})
    result['artifact_blobs'] = [
        {'role': role, 'filename': f'taskmint-{role}.zip', 'format': 'zip', 'payload': bundle(state, result)}
        for role, state in (('original', baseline), ('candidate', candidate))]
    emit({'type': 'export_ready', 'selected': 'candidate' if result['proof']['accepted'] else 'original'})
    return result
