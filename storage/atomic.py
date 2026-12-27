"""Content-addressed artifact publication for a local filesystem.

The artifact blob is immutable and named by its SHA-256 digest. A small JSON
manifest is the sole publication pointer and is atomically replaced only after
the blob has been written, fsynced, reread and verified. This protects the
previous manifest from ordinary process failures. Directory fsync is best
effort because filesystem and platform durability guarantees differ.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any


_KEY = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SHA = re.compile(r"^[a-f0-9]{64}$")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class AtomicArtifactStore:
    """Small local store with immutable content objects and atomic manifests.

    ``root`` must be a private application-owned directory. This class does
    not create OS-level quotas or authenticate a user-provided lineage claim.
    Callers must verify candidate lineage before ``publish``.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.objects = self.root / "objects"
        self.manifests = self.root / "manifests"
        self.journal = self.root / "journal"
        self.quarantine = self.root / "quarantine"
        for directory in (self.objects, self.manifests, self.journal, self.quarantine):
            directory.mkdir(parents=True, exist_ok=True)
        # Internal failpoint used by real-filesystem fault-injection tests.
        self._before_replace = None
        self._write_temp = None

    def _manifest_path(self, key: str) -> Path:
        self._validate_key(key)
        return self.manifests / f"{key}.json"

    @staticmethod
    def _validate_key(key: str) -> None:
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            raise ValueError("Artifact identifier is invalid")

    def _write_file(self, path: Path, data: bytes) -> None:
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

    def _write_temp_file(self, path: Path, data: bytes) -> None:
        if self._write_temp is not None:
            self._write_temp(path, data)
        else:
            self._write_file(path, data)

    @staticmethod
    def _fsync_directory(directory: Path) -> bool:
        """Return whether directory metadata fsync was supported and completed."""
        flags = getattr(os, "O_DIRECTORY", 0) | os.O_RDONLY
        try:
            descriptor = os.open(directory, flags)
        except OSError:
            return False
        try:
            os.fsync(descriptor)
            return True
        except OSError:
            return False
        finally:
            os.close(descriptor)

    def _atomic_replace(self, stage: str, temporary: Path, final: Path) -> None:
        if self._before_replace is not None:
            self._before_replace(stage, temporary, final)
        os.replace(temporary, final)
        self._fsync_directory(final.parent)

    def _atomic_json(self, final: Path, value: dict, stage: str) -> None:
        payload = _canonical(value)
        descriptor, name = tempfile.mkstemp(prefix=f".{final.name}.", suffix=".tmp", dir=final.parent)
        os.close(descriptor)
        temporary = Path(name)
        try:
            # mkstemp already created the file, so use the explicit temp writer
            # for injected partial-write failures and normal fsynced output.
            temporary.unlink()
            self._write_temp_file(temporary, payload)
            if temporary.read_bytes() != payload:
                raise ValueError(f"Temporary {stage} content verification failed")
            self._atomic_replace(stage, temporary, final)
        except Exception:
            # Keep a failed temporary file for check()/recover() to report and
            # isolate. Never change the currently published manifest on failure.
            raise

    def atomic_write(self, destination: str | Path, payload: bytes, stage: str = "artifact") -> dict:
        """Atomically replace one file inside this private store root.

        The old destination remains intact until a fully written and reread
        temporary file is atomically renamed. Failed temp files remain for
        later read-only inventory and quarantine by ``recover``.
        """
        target = Path(destination).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("Atomic destination must be inside the private store root") from exc
        if not isinstance(payload, bytes):
            raise ValueError("Atomic payload must be bytes")
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        os.close(descriptor)
        temporary = Path(name)
        temporary.unlink()
        self._write_temp_file(temporary, payload)
        if temporary.read_bytes() != payload:
            raise ValueError("Temporary artifact content verification failed")
        digest = _sha(payload)
        if _sha(temporary.read_bytes()) != digest:
            raise ValueError("Temporary artifact hash mismatch")
        self._atomic_replace(stage, temporary, target)
        saved = target.read_bytes()
        if _sha(saved) != digest:
            raise ValueError("Published artifact hash mismatch after atomic replacement")
        return {"path": str(target), "sha256": digest, "bytes": len(saved),
                "directory_fsync": self._fsync_directory(target.parent)}

    def _read_manifest(self, key: str) -> dict:
        path = self._manifest_path(key)
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Artifact manifest is missing or corrupt") from exc
        required = {"format", "key", "object", "sha256", "metadata", "metadata_sha256", "lineage_sha256"}
        if not isinstance(manifest, dict) or set(manifest) != required:
            raise ValueError("Artifact manifest is incomplete")
        if manifest["format"] != "taskmint.atomic-artifact/1" or manifest["key"] != key:
            raise ValueError("Artifact manifest identity mismatch")
        if not isinstance(manifest["sha256"], str) or not _SHA.fullmatch(manifest["sha256"]):
            raise ValueError("Artifact manifest hash is invalid")
        if manifest["object"] != f"objects/{manifest['sha256']}.blob":
            raise ValueError("Artifact object reference mismatch")
        if not isinstance(manifest["metadata"], dict):
            raise ValueError("Artifact metadata is invalid")
        if _sha(_canonical(manifest["metadata"])) != manifest["metadata_sha256"]:
            raise ValueError("Artifact metadata integrity check failed")
        lineage = manifest["metadata"].get("lineage")
        if not isinstance(lineage, dict) or _sha(_canonical(lineage)) != manifest["lineage_sha256"]:
            raise ValueError("Artifact lineage integrity check failed")
        return manifest

    def publish(self, key: str, payload: bytes, metadata: dict) -> dict:
        """Verify and publish bytes without replacing an existing key.

        Exact replay returns the existing manifest. A different payload or
        metadata under an existing identifier is rejected.
        """
        self._validate_key(key)
        if not isinstance(payload, bytes) or not isinstance(metadata, dict):
            raise ValueError("Artifact payload and metadata have invalid types")
        lineage = metadata.get("lineage")
        if not isinstance(lineage, dict) or not isinstance(lineage.get("parent_sha256"), str) or not _SHA.fullmatch(lineage["parent_sha256"]):
            raise ValueError("Artifact lineage is missing a valid baseline hash")
        digest = _sha(payload)
        metadata_bytes = _canonical(metadata)
        manifest = {"format": "taskmint.atomic-artifact/1", "key": key,
                    "object": f"objects/{digest}.blob", "sha256": digest,
                    "metadata": metadata, "metadata_sha256": _sha(metadata_bytes),
                    "lineage_sha256": _sha(_canonical(lineage))}
        manifest_path = self._manifest_path(key)
        if manifest_path.exists():
            current = self._read_manifest(key)
            if current == manifest:
                return current
            raise ValueError("Artifact identifier is already published with different content")

        journal_path = self.journal / f"{key}.pending.json"
        if journal_path.exists():
            raise ValueError("Artifact publication is pending recovery")
        self._atomic_json(journal_path, {"format": "taskmint.artifact-journal/1", "manifest": manifest}, "journal")

        object_path = self.root / manifest["object"]
        if not object_path.exists():
            descriptor, name = tempfile.mkstemp(prefix=f".{digest}.", suffix=".tmp", dir=self.objects)
            os.close(descriptor)
            temporary = Path(name)
            temporary.unlink()
            try:
                self._write_temp_file(temporary, payload)
                if _sha(temporary.read_bytes()) != digest:
                    raise ValueError("Temporary artifact hash mismatch")
                self._atomic_replace("artifact", temporary, object_path)
            except Exception:
                raise
        if _sha(object_path.read_bytes()) != digest:
            raise ValueError("Stored artifact hash mismatch")
        self._atomic_json(manifest_path, manifest, "manifest")
        # Confirm persistence through the same validation path callers use.
        self.read(key)
        journal_path.unlink(missing_ok=True)
        self._fsync_directory(self.journal)
        return manifest

    def read(self, key: str) -> tuple[bytes, dict]:
        manifest = self._read_manifest(key)
        object_path = self.root / manifest["object"]
        try:
            payload = object_path.read_bytes()
        except OSError as exc:
            raise ValueError("Published artifact is missing") from exc
        if _sha(payload) != manifest["sha256"]:
            raise ValueError("Published artifact hash mismatch")
        return payload, manifest["metadata"]

    def check(self) -> dict:
        """Read-only integrity inventory; does not repair or delete anything."""
        report = {"published": [], "missing": [], "corrupt": [], "orphans": [],
                  "incomplete": [], "broken_references": []}
        referenced = set()
        for path in sorted(self.manifests.glob("*.json")):
            key = path.stem
            try:
                manifest = self._read_manifest(key)
                referenced.add(manifest["object"])
                self.read(key)
                report["published"].append(key)
            except ValueError as exc:
                message = str(exc)
                if "missing" in message.lower():
                    report["missing"].append(key)
                elif "reference" in message.lower():
                    report["broken_references"].append(key)
                else:
                    report["corrupt"].append(key)
        for path in sorted(self.objects.glob("*.blob")):
            rel = path.relative_to(self.root).as_posix()
            if rel not in referenced:
                report["orphans"].append(rel)
        report["incomplete"] = sorted(p.name for p in self.journal.glob("*.pending.json"))
        report["temporary_files"] = sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*.tmp"))
        return report

    def recover(self) -> dict:
        """Idempotently isolate abandoned temporary files; never publish by inference."""
        before = self.check()
        isolated = []
        for name in before["temporary_files"]:
            source = self.root / name
            if not source.exists():
                continue
            target = self.quarantine / f"{source.name}.{_sha(source.read_bytes())[:16]}.orphan"
            if target.exists():
                # A repeated recovery is a no-op for already isolated content.
                continue
            os.replace(source, target)
            self._fsync_directory(self.quarantine)
            isolated.append(target.name)

        # A process can die after the manifest replace (publication is visible)
        # but before it removes the pending journal. Resolve only journals whose
        # canonical manifest exactly matches the durable, fully verified object.
        # A journal without a matching publication is intentionally retained: a
        # recovery pass must never infer approval and publish it on its own.
        recovered_journals = []
        for journal_path in sorted(self.journal.glob("*.pending.json")):
            key = journal_path.name[:-len(".pending.json")]
            try:
                pending = json.loads(journal_path.read_text(encoding="utf-8"))
                if (not isinstance(pending, dict)
                        or set(pending) != {"format", "manifest"}
                        or pending["format"] != "taskmint.artifact-journal/1"
                        or not isinstance(pending["manifest"], dict)
                        or pending["manifest"].get("key") != key):
                    continue
                current = self._read_manifest(key)
                if current != pending["manifest"]:
                    continue
                self.read(key)
                journal_path.unlink()
                self._fsync_directory(self.journal)
                recovered_journals.append(journal_path.name)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                # Preserve malformed or unverifiable journals for inspection.
                continue
        after = self.check()
        return {"incomplete": len(after["incomplete"]), "recovered_journals": sorted(recovered_journals),
                "isolated": sorted(isolated),
                "remaining_temporary_files": after["temporary_files"], "inventory": after}
