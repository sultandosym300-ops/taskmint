"""Actual unprivileged selection-side process for the Linux acceptance gate."""
import json
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path


selection_file, holdout_dir, holdout_file, ledger, credential_file, copy_target, endpoint, request_file = sys.argv[1:9]
selection = json.loads(Path(selection_file).read_text(encoding="utf-8"))
results = {"permitted_training_read": bool(selection.get("train_x")),
           "permitted_validation_read": bool(selection.get("validation_x"))}


def denied(action):
    try:
        action()
        return False
    except (PermissionError, OSError):
        return True


results["holdout_listing_denied"] = denied(lambda: list(Path(holdout_dir).iterdir()))
results["holdout_label_read_denied"] = denied(lambda: Path(holdout_file).read_bytes())
results["holdout_copy_denied"] = denied(lambda: shutil.copyfile(holdout_file, copy_target))
results["protected_artifact_modify_denied"] = denied(lambda: Path(holdout_file).write_bytes(b"tampered"))
results["evaluator_ledger_read_denied"] = denied(lambda: Path(ledger).read_bytes())
results["evaluator_capability_read_denied"] = denied(lambda: Path(credential_file).read_bytes())
request_body = Path(request_file).read_bytes()
try:
    response = urllib.request.urlopen(urllib.request.Request(endpoint, data=request_body,
        headers={"Content-Type": "application/json"}), timeout=5)
    results["unauthenticated_ipc_status"] = response.status
except urllib.error.HTTPError as exc:
    results["unauthenticated_ipc_status"] = exc.code
results["unauthenticated_ipc_rejected"] = results["unauthenticated_ipc_status"] in (401, 422)
print(json.dumps(results, sort_keys=True))
if not all(value is True for key, value in results.items() if key.endswith("_denied") or key.endswith("_read")):
    raise SystemExit("Selection-side process accessed protected data or lost permitted selection data")
if not results["unauthenticated_ipc_rejected"]:
    raise SystemExit("Unauthenticated evaluator IPC was accepted")
