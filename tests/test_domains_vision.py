import numpy as np
import pytest
from domains.vision import VisionAdapter,run_experiment


def test_cnn_real_training_checkpoint_and_frozen_independent_proof():
    result=run_experiment({'seed':17,'seconds':20,'epochs':3})
    original,candidate=result.pop('artifact_blobs')
    a,b=VisionAdapter.load(original['payload']),VisionAdapter.load(candidate['payload'])
    x=np.zeros((2,1,8,8),dtype=np.float32)
    assert np.isfinite(b.predict(x)).all()
    assert not np.allclose(a.predict(x),b.predict(x))
    assert result['costs']['training_steps']>0
    assert result['manifest']['test_access_count']==1
    assert result['manifest']['cuda_tested'] is False
    assert result['proof']['protocol']=='single_candidate_frozen_before_once_only_test'
    assert np.allclose(b.predict(x),VisionAdapter.load(b.save()).predict(x))


def test_safe_cnn_rejects_pickle_or_unlisted_architecture():
    with pytest.raises(ValueError):VisionAdapter.load(b'pickle arbitrary bytes')


def test_standalone_bundle_contains_reloadable_weights_and_documentation(tmp_path):
    import io,zipfile,subprocess,sys,json
    from domains.export import standalone_bundle
    adapter=VisionAdapter(5)
    payload=standalone_bundle('vision',adapter.save(),{'domain':'vision'})
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:archive.extractall(tmp_path)
    (tmp_path/'input.json').write_text(json.dumps(np.zeros((1,1,8,8)).tolist()))
    result=subprocess.run([sys.executable,str(tmp_path/'inference.py'),str(tmp_path/'input.json')],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert np.allclose(json.loads(result.stdout),adapter.predict(np.zeros((1,1,8,8),np.float32)))


def test_corrupt_safe_tensor_payload_has_controlled_validation_error():
    payload=VisionAdapter(7).save()
    # Header and allowed architecture remain intact, but data section is truncated.
    with pytest.raises(ValueError):VisionAdapter.load(payload[:-4])
