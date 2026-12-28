"""Offline evaluator provisioning; never expose this CLI to selection workers."""
import argparse
import hashlib
import json
import os
import secrets
import time
from pathlib import Path

import numpy as np

from evaluator.service import DATA, canonical, connect, digest, initialize, assert_storage_permissions, _audit


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    holdout = sub.add_parser("add-holdout")
    holdout.add_argument("--file", type=Path, required=True)
    grant = sub.add_parser("grant")
    for name in ("session-id", "owner-id", "experiment-id", "attempt-id", "protocol-sha256", "dataset-id", "dataset-sha256", "split-sha256", "artifact-sha256"):
        grant.add_argument("--" + name, required=True)
    grant.add_argument("--purpose", choices=("confirmatory", "benchmark_holdout"), required=True)
    grant.add_argument("--ttl-seconds", type=int, default=900)
    cancel = sub.add_parser("cancel")
    cancel.add_argument("--token", required=True)
    args = parser.parse_args()
    if not hasattr(os, "geteuid") or os.geteuid() != 10003:
        raise SystemExit("Evaluator provisioning must run as dedicated Linux UID 10003")
    initialize()
    assert_storage_permissions()
    if args.command == "add-holdout":
        with np.load(args.file, allow_pickle=False) as archive:
            x, y = np.asarray(archive["x"], dtype=np.float64), np.asarray(archive["y"])
            meta = json.loads(str(archive["meta"].item()))
        if (x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or not len(y) or
                not np.issubdtype(y.dtype, np.number) or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise SystemExit("Holdout arrays must be finite, nonempty, and row-aligned")
        if (meta.get("task") not in {"classification", "regression"} or not isinstance(meta.get("dataset_id"), str) or
                not isinstance(meta.get("dataset_sha256"), str) or len(meta["dataset_sha256"]) != 64 or
                any(c not in "0123456789abcdef" for c in meta["dataset_sha256"])):
            raise SystemExit("Holdout task and dataset identity are required")
        split_sha = digest(x.astype("<f8").tobytes() + y.astype("<f8").tobytes() + canonical(meta).encode())
        dataset_id = meta.get("dataset_id")
        if not isinstance(dataset_id, str) or not dataset_id or "/" in dataset_id or "\\" in dataset_id:
            raise SystemExit("Invalid dataset_id in trusted holdout metadata")
        destination = DATA / f"{dataset_id}-{split_sha}.npz"
        temporary = DATA / (".incoming-" + secrets.token_hex(12) + ".npz")
        try:
            np.savez_compressed(temporary, x=x, y=y, meta=np.asarray(canonical(meta)))
            temporary.chmod(0o600)
            try:
                os.link(temporary, destination)
            except FileExistsError:
                raise SystemExit("Holdout already provisioned; refusing overwrite")
        finally:
            temporary.unlink(missing_ok=True)
        print(json.dumps({"dataset_id": dataset_id, "dataset_sha256": meta["dataset_sha256"],
                          "split_sha256": split_sha, "path": str(destination)}))
    elif args.command == "grant":
        if not 30 <= args.ttl_seconds <= 86400:
            raise SystemExit("ttl-seconds must be from 30 to 86400")
        for value in (args.protocol_sha256, args.dataset_sha256, args.split_sha256, args.artifact_sha256):
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise SystemExit("Protocol, split, and artifact identities must be lowercase SHA-256")
        token = secrets.token_urlsafe(32)
        expiry = int(time.time()) + args.ttl_seconds
        with connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not (DATA / f"{args.dataset_id}-{args.split_sha256}.npz").is_file():
                raise SystemExit("Protected dataset and split identity are not provisioned")
            db.execute("INSERT INTO grants VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0)",
                (digest(token.encode()), args.session_id, args.owner_id, args.experiment_id, args.attempt_id,
                 args.protocol_sha256, args.dataset_id, args.dataset_sha256, args.split_sha256, args.artifact_sha256,
                 args.purpose, expiry))
            _audit(db, digest(token.encode()), "AUTHORIZATION_GRANTED", {"session_id": args.session_id,
                "owner_id": args.owner_id, "experiment_id": args.experiment_id, "attempt_id": args.attempt_id,
                "dataset_id": args.dataset_id, "dataset_sha256": args.dataset_sha256, "split_sha256": args.split_sha256,
                "artifact_sha256": args.artifact_sha256, "expires_at": expiry})
        print(json.dumps({"authorization_token": token, "expires_at": expiry}, separators=(",", ":")))
    else:
        token_hash = digest(args.token.encode())
        with connect() as db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute("UPDATE grants SET cancelled=1 WHERE token_sha256=? AND cancelled=0", (token_hash,)).rowcount
            if changed:
                _audit(db, token_hash, "AUTHORIZATION_CANCELLED", {})
        if not changed:
            raise SystemExit("Authorization is missing or already cancelled")
        print("cancelled")


if __name__ == "__main__":
    main()
