"""Record actual local service availability without contacting a cloud provider."""
import json
from pathlib import Path
from urllib.request import urlopen

result = {'provider': 'ollama', 'service_available': False, 'paired_benchmark_completed': False,
          'advantage_established': False, 'external_provider_contacted': False}
try:
    with urlopen('http://127.0.0.1:11434/api/tags', timeout=2) as response:
        value = json.loads(response.read(65536))
    result['service_available'] = True
    result['installed_models'] = [row.get('name') for row in value.get('models', [])]
    result['reason'] = 'Availability recorded; model-specific experiment not run by this probe'
except (OSError, ValueError):
    result['reason'] = 'No local Ollama service available; no external key or owner consent supplied'
out = Path(__file__).resolve().parents[1] / 'examples/final-scientist'
out.mkdir(parents=True, exist_ok=True)
(out / 'availability.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result))
