import hashlib
import hmac
import json

import pytest

from evaluator.client import verify_evaluation_response


def response_for(result, token):
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    result_hash = hashlib.sha256(encoded).hexdigest()
    signature = hmac.new(token.encode(), b"taskmint-evaluator-result-v1:" + encoded,
                         hashlib.sha256).hexdigest()
    return {"status": "SEALED", "result": result, "result_sha256": result_hash,
            "result_signature": signature, "replayed": False}


def test_evaluator_result_signature_verifies_provenance_and_payload():
    token = "one-use-controller-token" + "x" * 20
    result = {"attempt_id": "a1", "artifact_sha256": "b" * 64, "metrics": {"value": .3}}
    response = response_for(result, token)
    assert verify_evaluation_response(response, token) == response
    with pytest.raises(RuntimeError, match="integrity"):
        verify_evaluation_response(response | {"result": result | {"attempt_id": "other"}}, token)
    with pytest.raises(RuntimeError, match="integrity"):
        verify_evaluation_response(response, "another-controller-token" + "x" * 20)


def test_evaluator_result_rejects_missing_signature_or_unsealed_status():
    token = "one-use-controller-token" + "x" * 20
    result = {"attempt_id": "a1", "metrics": {"value": .3}}
    response = response_for(result, token)
    with pytest.raises(RuntimeError, match="integrity"):
        verify_evaluation_response({k: v for k, v in response.items() if k != "result_signature"}, token)
    with pytest.raises(RuntimeError, match="not sealed"):
        verify_evaluation_response(response | {"status": "RUNNING"}, token)
