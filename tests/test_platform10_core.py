import io
import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from platform10.core import plan_request, run_task


def test_supported_plain_language_and_abstention():
    assert plan_request('Train a wine classifier')['status'] == 'ready'
    assert plan_request('Создай ИИ, прогнозирующий потребление электроэнергии')['status'] == 'needs_data'
    for text in ('Control a robot in real world', 'medical diagnosis', 'Различать кошек и собак', 'execute python os.system'):
        assert plan_request(text)['status'] == 'unsupported'
    assert plan_request('Simulate a virtual warehouse robot')['adapter'] == 'world'
    assert plan_request('Classify handwritten digits')['adapter'] == 'digits'
    assert plan_request('Classify SMS spam')['adapter'] == 'sms'


def test_real_wine_training_export_runs_without_taskmint(tmp_path):
    report = run_task({'request': 'Train a wine classifier', 'seed': 17, 'seconds': 15}, lambda event: None)
    assert report['dataset']['synthetic'] is False
    assert report['metrics']['candidate']['accuracy'] > .75
    assert report['selection']['uses_test_for_selection'] is False
    assert set(report['dataset']['split_indices']['train']).isdisjoint(report['dataset']['split_indices']['test'])
    blob = next(b for b in report['artifact_blobs'] if b['role'] == 'candidate')
    with zipfile.ZipFile(io.BytesIO(blob['payload'])) as archive:
        archive.extractall(tmp_path)
    sample = tmp_path / 'input.json'
    sample.write_text(json.dumps(report['example_input']))
    output = subprocess.check_output([sys.executable, str(tmp_path / 'predict.py'), str(sample)], cwd=tmp_path, text=True)
    assert len(json.loads(output)['predictions']) == 1
    assert (tmp_path / 'MODEL_CARD.md').exists()
    assert (tmp_path / 'dataset-history.json').exists()


def test_timeseries_chronology_and_no_duplicate_leakage():
    rows = ['value'] + [str(10 + np.sin(i / 7) + i * .02) for i in range(120)]
    report = run_task({'request': 'Forecast electricity time series', 'dataset': 'csv', 'csv_text': '\n'.join(rows), 'target': 'value'}, lambda e: None)
    splits = report['dataset']['split_indices']
    assert max(splits['train']) < min(splits['validation']) < max(splits['validation']) < min(splits['test'])
    assert report['dataset']['split_policy'] == 'chronological_with_window_embargo'


def test_conflicting_duplicate_labels_rejected():
    with pytest.raises(ValueError, match='Conflicting'):
        run_task({'request': 'tabular classification', 'dataset': 'csv', 'target': 'label', 'csv_text': 'x,label\n1,a\n1,b\n'}, lambda e: None)


def test_cancellation_is_observed_before_fit():
    def stop(event):
        raise InterruptedError('Stopped')
    with pytest.raises(InterruptedError):
        run_task({'request': 'wine classification'}, stop)


def test_candidate_checkpoint_resumes_without_retraining_completed_trial():
    saved = []
    def interrupt(event):
        if event.get('type') == 'checkpoint':
            saved.append(event['checkpoint'])
            raise InterruptedError('Stopped after a completed candidate')
    with pytest.raises(InterruptedError):
        run_task({'request':'wine classification','seed':3}, interrupt)
    assert len(saved[0]['states']) == 1
    resumed_events = []
    report = run_task({'request':'wine classification','seed':3,'resume_checkpoint':saved[0]},resumed_events.append)
    assert report['resume']['restored_candidates'] == 1
    assert [e['candidate'] for e in resumed_events if e.get('type')=='candidate_started'] == [1,2]
    with pytest.raises(ValueError,match='Checkpoint'):
        run_task({'request':'wine classification','seed':4,'resume_checkpoint':saved[0]})


def test_owner_csv_never_silently_uses_packaged_wine():
    plan = plan_request('wine classification',dataset='csv',csv_text='x,label\n1,a')
    assert plan['adapter'] == 'csv_classification'


def test_audio_pcm_real_dsp_and_classifier_export(tmp_path):
    import base64
    import wave
    records = []
    # Synthetic tones are test fixtures only, never published as real speech accuracy.
    rng = np.random.default_rng(12)
    for label, frequency in [('low',200),('high',1800)]:
        for index in range(20):
            stream = io.BytesIO()
            values = .5*np.sin(2*np.pi*(frequency+index)*np.arange(4000)/8000)+rng.normal(0,.02,4000)
            with wave.open(stream,'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(8000)
                wav.writeframes((values*32767).astype('<i2').tobytes())
            records.append({'label':label,'wav_base64':base64.b64encode(stream.getvalue()).decode()})
    report = run_task({'request':'audio classification','audio_records':records})
    assert report['metrics']['candidate']['accuracy'] > .8
    assert len(report['dataset']['features']) == 8
    archive = next(blob['payload'] for blob in report['artifact_blobs'] if blob['role']=='candidate')
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        zipped.extractall(tmp_path)
    path = tmp_path/'tone.wav'
    path.write_bytes(base64.b64decode(records[0]['wav_base64']))
    output = subprocess.check_output([sys.executable,str(tmp_path/'predict.py'),str(path)],text=True,cwd=tmp_path)
    assert json.loads(output)['predictions'] == ['low']
