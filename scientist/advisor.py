"""Opt-in, bounded, advisory-only scientist integration.

Only whitelisted aggregate fields leave this module. Raw models, data, names,
paths and free-form diagnostic messages are never included in a request.
"""
import json
import math
import re
from urllib.request import Request, urlopen

from repair3.engine import ACTION_DEFINITIONS

ACTIONS = frozenset(row[0] for row in ACTION_DEFINITIONS)
STATES = {'No confirmed problem', 'Insufficient evidence', 'Confirmed problem'}


def public_summary(report):
    summary = {}
    for key, allowed in [('task', {'classification', 'regression'}),
                         ('metric', {'log_loss', 'error_rate', 'mae', 'rmse'})]:
        if report.get(key) in allowed:
            summary[key] = report[key]
    for key in ('rows', 'features', 'parameters', 'trials', 'seconds'):
        value = report.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1e12:
            summary[key] = value
    state = report.get('diagnosis', {}).get('overall_state') if isinstance(report.get('diagnosis'), dict) else None
    if state in STATES:
        summary['diagnosis_state'] = state
    return summary


def validate(value):
    proposals, rejected = [], 0
    rows = value.get('proposals', []) if isinstance(value, dict) else []
    if not isinstance(rows, list):
        rows = []
    for row in rows[:12]:
        if not isinstance(row, dict) or row.get('action_id') not in ACTIONS:
            rejected += 1
            continue
        reason = row.get('reason')
        if not isinstance(reason, str) or not 1 <= len(reason) <= 500:
            rejected += 1
            continue
        if row['action_id'] not in [x['action_id'] for x in proposals]:
            proposals.append({'action_id': row['action_id'], 'reason': reason})
    return {'proposals': proposals, 'rejected_proposals': rejected, 'authority': 'advisory_only',
            'requires_experiment': True, 'may_confirm_diagnosis': False, 'may_promote_model': False}


def _send(url, body, headers):
    request = Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json', **headers}, method='POST')
    with urlopen(request, timeout=20) as response:
        raw = response.read(65537)
    if len(raw) > 65536:
        raise ValueError('Advisory response exceeds 64KB')
    return json.loads(raw)


def advise(report, *, provider='ollama', model='', api_key=None, consent=False, transport=None):
    if provider not in {'ollama', 'gemini'}:
        raise ValueError('Unsupported advisory provider')
    if provider == 'gemini' and (not consent or not isinstance(api_key, str) or not api_key.strip()):
        raise ValueError('Gemini requires owner-supplied key and explicit consent to send aggregate evidence')
    if not model:
        return {**validate({}), 'status': 'disabled', 'provider': provider, 'reason': 'Choose an installed or owner-configured model'}
    if not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,100}', model) or '..' in model:
        raise ValueError('Invalid model identifier')
    if provider == 'ollama' and 'cloud' in model.lower():
        raise ValueError('Choose a local Ollama model; cloud relay is not enabled')
    instruction = ('Propose at most 4 controlled experiments. Return JSON {"proposals":[{"action_id":"learning_rate","reason":"..."}]}. '
                   'Never declare a cause confirmed or an improvement proven. Allowed action_id values: ' + ','.join(sorted(ACTIONS)))
    evidence = json.dumps(public_summary(report), sort_keys=True)
    if provider == 'ollama':
        url = 'http://127.0.0.1:11434/api/chat'
        body = {'model': model, 'stream': False, 'format': 'json', 'options': {'temperature': 0, 'num_predict': 512},
                'messages': [{'role': 'system', 'content': instruction}, {'role': 'user', 'content': evidence}]}
        headers = {}
    else:
        if '/' in model or ':' in model:
            raise ValueError('Gemini model must be a simple model identifier')
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
        body = {'contents': [{'parts': [{'text': instruction + '\n' + evidence}]}],
                'generationConfig': {'temperature': 0, 'maxOutputTokens': 512, 'responseMimeType': 'application/json'}}
        headers = {'x-goog-api-key': api_key}
    try:
        response = (transport or _send)(url, body, headers)
        content = response['message']['content'] if provider == 'ollama' else response['candidates'][0]['content']['parts'][0]['text']
        if not isinstance(content, str) or len(content) > 32768:
            raise ValueError('Invalid advisory output')
        return {**validate(json.loads(content)), 'status': 'available', 'provider': provider,
                'transmitted_fields': sorted(public_summary(report))}
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return {**validate({}), 'status': 'unavailable', 'provider': provider,
                'reason': 'Advisory service unavailable or returned an invalid bounded response'}
