import gzip
import hashlib
import json
from pathlib import Path

import pytest


def test_load_json_prefers_gzip_without_changing_report_bytes(tmp_path):
    from backend.published_reports import load_json

    original = b'{"rows":[1,2],"evidence":"published"}\n'
    report = tmp_path / 'report.json'
    report.write_bytes(b'{"stale":true}')
    (tmp_path / 'report.json.gz').write_bytes(gzip.compress(original, mtime=0))

    assert load_json(report) == json.loads(original)


def test_load_json_uses_legacy_json_when_gzip_is_absent(tmp_path):
    from backend.published_reports import load_json

    report = tmp_path / 'report.json'
    report.write_text('{"legacy":true}', encoding='utf-8')

    assert load_json(report) == {'legacy': True}


def test_corrupt_gzip_does_not_fall_back_to_uncompressed_copy(tmp_path):
    from backend.published_reports import load_json

    report = tmp_path / 'report.json'
    report.write_text('{"stale":true}', encoding='utf-8')
    (tmp_path / 'report.json.gz').write_bytes(b'not a gzip report')

    with pytest.raises(ValueError, match='Published JSON artifact is invalid'):
        load_json(report)


def test_valid_gzip_with_invalid_json_has_a_controlled_validation_error(tmp_path):
    from backend.published_reports import load_json

    report = tmp_path / 'report.json'
    (tmp_path / 'report.json.gz').write_bytes(gzip.compress(b'{broken', mtime=0))

    with pytest.raises(ValueError, match='Published JSON artifact is invalid'):
        load_json(report)


def test_compressed_report_checksum_is_verified_after_decompression(tmp_path):
    from backend.published_reports import load_json

    report = tmp_path / 'report.json'
    original = b'{"published":true}'
    compressed = tmp_path / 'report.json.gz'
    compressed.write_bytes(gzip.compress(original, mtime=0))
    (tmp_path / 'report.json.sha256').write_text(hashlib.sha256(original).hexdigest(), encoding='ascii')
    assert load_json(report) == {'published': True}

    changed = b'{"published":false}'
    compressed.write_bytes(gzip.compress(changed, mtime=0))
    with pytest.raises(ValueError, match='Published JSON artifact checksum mismatch'):
        load_json(report)


@pytest.mark.parametrize('relative', [
    'examples/repair-scientist/report.json',
    'examples/research-benchmark/report.json',
])
def test_shipped_reference_report_matches_its_original_byte_checksum(relative):
    from backend.published_reports import load_json

    root = Path(__file__).resolve().parents[1]
    path = root / relative

    assert isinstance(load_json(path), dict)


def test_published_json_exists_when_only_compressed_copy_is_shipped(tmp_path):
    from backend.published_reports import has_published_json

    report = tmp_path / 'report.json'
    (tmp_path / 'report.json.gz').write_bytes(gzip.compress(b'{"ok":true}', mtime=0))

    assert has_published_json(report)
    assert not has_published_json(tmp_path / 'missing.json')
