import io
import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from domains.transformer import TransformerAdapter, dependencies


def adapter_fixture(seed=17):
    torch, Config, Model, _, _, _ = dependencies()
    torch.manual_seed(seed)
    config = Config(vocab_size=30522, hidden_size=128, num_hidden_layers=2,
                    num_attention_heads=2, intermediate_size=512,
                    max_position_embeddings=512, num_labels=2)
    special = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
    words = ['call', 'now', 'for', 'a', 'free', 'prize', 'see', 'you', 'lunch', 'tomorrow']
    vocab = '\n'.join(special + words + [f'token{i}' for i in range(30522-len(special)-len(words))])
    adapter = TransformerAdapter(Model(config), vocab, 'head_only')
    adapter.configure('lora')
    return adapter


def test_transformer_checkpoint_roundtrip_preserves_predictions_without_model_cache():
    model = adapter_fixture()
    texts = ['Call now for a free prize', 'See you for lunch tomorrow']

    prediction = model.predict(texts)
    restored = TransformerAdapter.load(model.save())

    assert model.method == 'lora'
    assert np.allclose(prediction, restored.predict(texts), atol=1e-7)
    assert np.isfinite(prediction).all()
    assert model.inspect()['trainable_parameters'] < model.inspect()['parameters']
    with pytest.raises(ValueError):
        TransformerAdapter.load(b'pickle malicious')


def test_transformer_standalone_bundle_runs_without_taskmint_service_or_model_download(tmp_path):
    from domains.export import standalone_bundle

    model = adapter_fixture(29)
    payload = standalone_bundle('transformer', model.save(), {'fixture': 'randomized-local-checkpoint'})
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(tmp_path)
    (tmp_path/'input.json').write_text(json.dumps(['Free prize call', 'Lunch tomorrow']), encoding='utf-8')

    result = subprocess.run([sys.executable, str(tmp_path/'inference.py'), str(tmp_path/'input.json')],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    probabilities = np.asarray(json.loads(result.stdout))

    assert probabilities.shape == (2, 2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1)
