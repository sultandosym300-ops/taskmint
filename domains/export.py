"""Standalone deep-model bundles: safe numeric weights and local inference code."""
import io
import json
from pathlib import Path
import zipfile


def standalone_bundle(domain,payload,report):
    if domain not in ('vision','transformer'):
        raise ValueError('Unknown standalone domain')
    root=Path(__file__).resolve().parent
    script='''import json,sys\nfrom pathlib import Path\nimport numpy as np\nfrom domains.DOMAIN import ADAPTER\nroot=Path(__file__).resolve().parent\nmodel=ADAPTER.load((root/'model.safetensors').read_bytes())\nvalues=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\nprint(json.dumps(model.predict(INPUT).tolist()))\n'''.replace('DOMAIN',domain).replace('ADAPTER','VisionAdapter' if domain=='vision' else 'TransformerAdapter').replace('INPUT','np.asarray(values,dtype=np.float32)' if domain=='vision' else 'values')
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('model.safetensors',payload)
        if domain=='transformer':
            archive.writestr('LICENSE-APACHE-2.0.txt',(root/'LICENSE-APACHE-2.0.txt').read_bytes())
            archive.writestr('MODEL-NOTICE.txt','Base model: Google bert_uncased_L-2_H-128_A-2; Apache-2.0. Upstream immutable revision30b0a37ccaaa32f332884b96992754e246e48c5f. TaskMint supplies the trained classification/LoRA modifications. Source and measurements are retained in report.json.\n')
        archive.writestr('inference.py',script)
        for name in ('__init__.py','base.py','vision.py','transformer.py'):
            archive.writestr('domains/'+name,(root/name).read_bytes())
        archive.writestr('requirements.txt','numpy==2.4.6\nscipy==1.17.1\nscikit-learn==1.9.1\ntorch==2.14.0\nsafetensors==0.8.0\n'+('transformers==5.23.0\npeft==0.21.3\n' if domain=='transformer' else ''))
        archive.writestr('report.json',json.dumps(report,indent=2,allow_nan=False))
        archive.writestr('README.md','# TaskMint standalone model\n\nInstall Python 3.11+, run `pip install -r requirements.txt`, then `python inference.py input.json`. No TaskMint service or paid API is required.\n\nInput: '+('JSON array of normalized N x 1 x 8 x 8 grayscale images (pixel / 16).' if domain=='vision' else 'JSON array of SMS text strings; output columns are ham, spam.')+'\n\nCPU tested. These weights and report describe a bounded demonstration, not general image/text intelligence. Held-out metrics and source provenance are in report.json.\n')
    return buffer.getvalue()
