import hashlib
import json
import multiprocessing
import os
import time

import pytest


def _crash_publish_after_manifest(root, ready):
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(root)
    replace = store._atomic_replace

    def replace_then_pause(stage, temporary, final):
        replace(stage, temporary, final)
        if stage == "manifest":
            ready.set()
            # The parent terminates this process at the exact post-replace,
            # pre-confirmation window. The timeout only prevents a hung test.
            time.sleep(30)

    store._atomic_replace = replace_then_pause
    store.publish("model-after-commit", b"new verified candidate",
                  {"lineage": {"parent_sha256": "c" * 64}})


def test_publication_is_content_addressed_and_idempotent(tmp_path):
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(tmp_path)
    payload = b"verified candidate bytes"
    metadata = {"run": "run-1", "lineage": {"parent_sha256": "a" * 64}}
    first = store.publish("model-1", payload, metadata)
    second = store.publish("model-1", payload, metadata)

    assert first == second
    assert store.read("model-1") == (payload, metadata)


def test_conflicting_republication_does_not_replace_last_confirmed_artifact(tmp_path):
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(tmp_path)
    first = b"confirmed model"
    store.publish("model-1", first, {"lineage": {"parent_sha256": "b" * 64}})
    with pytest.raises(ValueError, match="already published"):
        store.publish("model-1", b"different model", {"lineage": {"parent_sha256": "c" * 64}})
    assert store.read("model-1")[0] == first


def test_partial_temporary_write_preserves_previous_manifest_and_recovery_is_idempotent(tmp_path):
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(tmp_path)
    prior = b"prior confirmed model"
    store.publish("model-1", prior, {"lineage": {"parent_sha256": "d" * 64}})

    def interrupt_after_partial_write(temp_path, payload):
        temp_path.write_bytes(payload[:5])
        raise OSError("injected interruption after partial filesystem write")

    store._write_temp = interrupt_after_partial_write
    with pytest.raises(OSError, match="partial filesystem write"):
        store.publish("model-2", b"unconfirmed candidate", {"lineage": {"parent_sha256": "e" * 64}})
    assert store.read("model-1")[0] == prior

    store._write_temp = None
    report = store.recover()
    assert report["incomplete"] == 0
    assert len(report["isolated"]) == 1
    assert store.read("model-1")[0] == prior
    again = store.recover()
    assert again["incomplete"] == report["incomplete"]
    assert again["isolated"] == []
    assert again["remaining_temporary_files"] == []


def test_partial_artifact_object_write_is_quarantined_without_publication(tmp_path):
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(tmp_path)
    prior = b"already published"
    store.publish("model-1", prior, {"lineage": {"parent_sha256": "9" * 64}})

    def fail_during_object_write(temp_path, payload):
        if temp_path.parent.name == "objects":
            temp_path.write_bytes(payload[:max(1, len(payload) // 2)])
            raise OSError("injected process stop during artifact write")
        AtomicArtifactStore._write_file(store, temp_path, payload)

    store._write_temp = fail_during_object_write
    with pytest.raises(OSError, match="process stop"):
        store.publish("model-2", b"candidate that must remain unpublished", {"lineage": {"parent_sha256": "8" * 64}})
    assert not (tmp_path / "manifests" / "model-2.json").exists()
    assert store.read("model-1")[0] == prior
    inventory = store.check()
    assert inventory["incomplete"] == ["model-2.pending.json"]
    assert len(inventory["temporary_files"]) == 1
    recovery = store.recover()
    assert recovery["incomplete"] == 1
    assert recovery["remaining_temporary_files"] == []
    assert len(list((tmp_path / "quarantine").glob("*.orphan"))) == 1
    assert store.read("model-1")[0] == prior


def test_atomic_replace_partial_checkpoint_write_keeps_previous_file(tmp_path):
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(tmp_path)
    checkpoint = tmp_path / "checkpoint.json"
    prior = b'{"checkpoint":1}'
    store.atomic_write(checkpoint, prior, stage="checkpoint")

    def stop_mid_write(temp_path, payload):
        temp_path.write_bytes(payload[:4])
        raise OSError("injected process stop during checkpoint write")

    store._write_temp = stop_mid_write
    with pytest.raises(OSError, match="checkpoint write"):
        store.atomic_write(checkpoint, b'{"checkpoint":2}', stage="checkpoint")
    assert checkpoint.read_bytes() == prior
    report = store.check()
    assert len(report["temporary_files"]) == 1
    recovered = store.recover()
    assert recovered["remaining_temporary_files"] == []
    assert checkpoint.read_bytes() == prior


def test_corrupt_object_is_detected_without_replacing_manifest(tmp_path):
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(tmp_path)
    payload = b"intact candidate"
    info = store.publish("model-1", payload, {"lineage": {"parent_sha256": "f" * 64}})
    object_path = tmp_path / info["object"]
    object_path.write_bytes(b"corrupted after publication")
    with pytest.raises(ValueError, match="hash mismatch"):
        store.read("model-1")
    report = store.check()
    assert report["corrupt"] == ["model-1"]
    assert report["temporary_files"] == []


def test_failed_manifest_rename_keeps_last_published_version(tmp_path):
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(tmp_path)
    prior = b"confirmed version"
    store.publish("model-1", prior, {"lineage": {"parent_sha256": "1" * 64}})

    def fail_before_manifest_replace(stage, temporary, final):
        if stage == "manifest":
            raise OSError("injected atomic rename failure")

    store._before_replace = fail_before_manifest_replace
    with pytest.raises(OSError, match="atomic rename failure"):
        store.publish("model-2", b"new candidate", {"lineage": {"parent_sha256": "2" * 64}})
    assert not (tmp_path / "manifests" / "model-2.json").exists()
    assert store.read("model-1")[0] == prior
    report = store.check()
    assert len(report["orphans"]) == 1


def test_missing_manifest_object_and_metadata_mismatch_are_reported(tmp_path):
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(tmp_path)
    payload = b"some model"
    info = store.publish("model-1", payload, {"lineage": {"parent_sha256": "3" * 64}})
    object_path = tmp_path / info["object"]
    object_path.unlink()
    report = store.check()
    assert report["missing"] == ["model-1"]
    assert report["corrupt"] == []

    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(payload)
    manifest_path = tmp_path / "manifests" / "model-1.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["metadata"]["lineage"]["parent_sha256"] = "4" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="metadata integrity"):
        store.read("model-1")


def test_process_crash_after_manifest_replace_recovers_pending_journal_idempotently(tmp_path):
    """Exercise the real process boundary after publication pointer replace."""
    from storage.atomic import AtomicArtifactStore

    store = AtomicArtifactStore(tmp_path)
    baseline = b"last confirmed baseline"
    store.publish("baseline", baseline, {"lineage": {"parent_sha256": "d" * 64}})

    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    child = context.Process(target=_crash_publish_after_manifest, args=(str(tmp_path), ready))
    child.start()
    try:
        assert ready.wait(20), "publisher never reached the post-manifest boundary"
        child.terminate()
        child.join(10)
        assert not child.is_alive()
    finally:
        if child.is_alive():
            child.kill()
            child.join(10)

    restarted = AtomicArtifactStore(tmp_path)
    before = restarted.check()
    assert "model-after-commit" in before["published"]
    assert "model-after-commit.pending.json" in before["incomplete"]
    assert restarted.read("baseline")[0] == baseline
    assert restarted.read("model-after-commit")[0] == b"new verified candidate"

    recovered = restarted.recover()
    assert recovered["incomplete"] == 0
    assert recovered["recovered_journals"] == ["model-after-commit.pending.json"]
    assert restarted.read("baseline")[0] == baseline
    assert restarted.read("model-after-commit")[0] == b"new verified candidate"

    again = restarted.recover()
    assert again["recovered_journals"] == []
    assert again["incomplete"] == 0
