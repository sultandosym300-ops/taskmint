"""Optional Torch adapter is exercised with the existing global CPU Torch runtime."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_torch_adapter_trains_and_copy_preserves_exact_checkpoint():
    script = '''
from copy import deepcopy
import numpy as np
from research.torch_engine import TorchMLP, ensure_cuda
try:
 import torch
except ImportError:
 try: ensure_cuda()
 except RuntimeError as exc: assert 'CUDA' in str(exc)
 else: raise AssertionError('Missing runtime must be reported')
 print('Optional Torch absent: availability guard checked; training requires the optional runtime')
 raise SystemExit(0)
model=TorchMLP(3,8,2,'classification',7,device='cpu')
rng=np.random.default_rng(3)
x=rng.normal(size=(80,3)); y=(x[:,0]>.1).astype(int)
before=model.predict_proba(x)
for _ in range(20): model.partial_fit(x,y,classes=np.arange(2))
after=model.predict_proba(x)
assert -np.log(after[np.arange(80),y]).mean() < -np.log(before[np.arange(80),y]).mean()
copy=deepcopy(model)
assert all(np.array_equal(a,b) for a,b in zip(model.coefs_,copy.coefs_))
copy.set_params(learning_rate_init=.015,alpha=.02,batch_size=32,random_state=np.random.RandomState(8))
del copy._optimizer
copy.partial_fit(x,y)
assert any(not np.array_equal(a,b) for a,b in zip(model.coefs_,copy.coefs_))
reg=TorchMLP(3,8,0,'regression',7,device='cpu')
reg.partial_fit(x,x[:,0])
assert reg.predict(x).shape == (80,) and not hasattr(reg,'classes_')
import torch
if not torch.cuda.is_available():
 try: ensure_cuda()
 except RuntimeError as exc: assert 'CUDA' in str(exc)
 else: raise AssertionError('CUDA unavailable must fail')
print('Torch CPU training/copy/reset and unavailable-CUDA checks passed')
'''
    command = ["py", "-3.11"] if shutil.which("py") else [sys.executable]
    result = subprocess.run([*command, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
