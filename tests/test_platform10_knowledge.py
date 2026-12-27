import json

import pytest

from platform10.knowledge import KnowledgeEngine, bounded_fetch


def test_no_arbitrary_url_fetch():
    for url in ('http://127.0.0.1/a', 'https://example.com/', 'https://commons.wikimedia.org@127.0.0.1/a', 'file:///etc/passwd'):
        with pytest.raises(ValueError):
            bounded_fetch(url)


def test_search_caches_hashes_and_preserves_license_uncertainty(tmp_path):
    calls = []
    def fetch(url):
        calls.append(url)
        return json.dumps([{'id': 'owner/data', 'tags': ['task_categories:text-classification']}]).encode()
    engine = KnowledgeEngine(tmp_path, fetch=fetch)
    first = engine.search('huggingface', 'sms')
    second = engine.search('huggingface', 'sms')
    assert len(calls) == 1
    assert first['items'][0]['training_eligible'] is False
    assert first['items'][0]['license_status'] == 'review_required'
    assert second['cached'] is True
    assert len(first['response_sha256']) == 64


def test_licensed_commons_provenance_and_dedup(tmp_path):
    raw = {'query': {'pages': {'1': {'title': 'File:Cat.jpg', 'imageinfo': [{'url': 'https://upload.wikimedia.org/wikipedia/commons/a/aa/Cat.jpg', 'descriptionurl': 'https://commons.wikimedia.org/wiki/File:Cat.jpg', 'extmetadata': {'LicenseShortName': {'value': 'CC BY-SA 4.0'}, 'Artist': {'value': 'Photo author'}}}]}}}}
    engine = KnowledgeEngine(tmp_path, fetch=lambda url: json.dumps(raw).encode())
    result = engine.search('commons', 'cat')
    item = result['items'][0]
    assert item['training_eligible'] is True
    assert item['license'] == 'CC BY-SA 4.0'
    assert item['attribution'] == 'Photo author'
    assert result['status'] == 'retrieved_metadata_requires_task_label_review'


def test_binary_acquisition_reuses_cached_bytes_and_does_not_mark_labels_ready(tmp_path):
    raw = {'query': {'pages': {'1': {'title': 'File:Cat.jpg', 'imageinfo': [{'url': 'https://upload.wikimedia.org/wikipedia/commons/a/aa/Cat.jpg', 'descriptionurl': 'https://commons.wikimedia.org/wiki/File:Cat.jpg', 'extmetadata': {'LicenseShortName': {'value': 'CC BY-SA 4.0'}}}]}}}}
    calls = []
    def fetch(url):
        calls.append(url)
        return b'image fixture' if url.startswith('https://upload.wikimedia.org/') else json.dumps(raw).encode()
    engine = KnowledgeEngine(tmp_path,fetch=fetch)
    item = engine.search('commons','cat')['items'][0]
    first, second = engine.acquire(item['id']), engine.acquire(item['id'])
    assert len(calls) == 2
    assert first['training_ingested'] is False
    assert second['cached'] is True
    assert second['sha256'] == first['sha256']


def test_failed_source_requests_still_consume_rate_budget(tmp_path):
    def unavailable(url):
        raise OSError('offline')
    engine = KnowledgeEngine(tmp_path,fetch=unavailable)
    for i in range(12):
        assert engine.search('huggingface',f'query{i}')['status'] == 'unavailable'
    with pytest.raises(ValueError,match='request limit'):
        engine.search('huggingface','again')
