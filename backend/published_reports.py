"""Load immutable published JSON, preferring a byte-preserving gzip copy."""
import gzip
import hashlib
import json
from pathlib import Path
import re

MAX_PUBLISHED_JSON_BYTES = 64 * 1024 * 1024


def has_published_json(path):
    path = Path(path)
    return Path(str(path) + '.gz').is_file() or path.is_file()


def load_json(path):
    path = Path(path)
    compressed = Path(str(path) + '.gz')
    source = compressed if compressed.is_file() else path
    try:
        opener = gzip.open if source == compressed else open
        with opener(source, 'rb') as stream:
            payload = stream.read(MAX_PUBLISHED_JSON_BYTES + 1)
        if len(payload) > MAX_PUBLISHED_JSON_BYTES:
            raise ValueError('Published JSON artifact exceeds the uncompressed size limit')
        checksum = Path(str(path) + '.sha256')
        if checksum.is_file():
            expected = checksum.read_text(encoding='ascii').strip()
            if not re.fullmatch(r'[a-f0-9]{64}', expected):
                raise ValueError('Published JSON checksum metadata is invalid')
            actual = hashlib.sha256(payload).hexdigest()
            if actual != expected:
                raise ValueError('Published JSON artifact checksum mismatch')
        result = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError('Published JSON artifact is invalid') from exc
    except ValueError:
        raise
    except (OSError, EOFError, UnicodeDecodeError) as exc:
        raise ValueError('Published JSON artifact is invalid') from exc
    if not isinstance(result, dict):
        raise ValueError('Published JSON artifact must contain an object')
    return result
