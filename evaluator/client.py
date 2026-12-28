"""Controller-side HTTP client; accepts only scoped one-use capabilities."""
import hashlib
import hmac
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def verify_evaluation_response(response, authorization_token):
    """Verify a sealed aggregate result against the controller-held grant."""
    if not isinstance(response, dict) or response.get("status") != "SEALED":
        raise RuntimeError("Evaluator result is not sealed")
    result = response.get("result")
    result_hash = response.get("result_sha256")
    signature = response.get("result_signature")
    if not isinstance(result, dict) or not isinstance(result_hash, str) or not isinstance(signature, str):
        raise RuntimeError("Evaluator result integrity proof is missing")
    try:
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Evaluator result integrity verification failed") from exc
    actual_hash = hashlib.sha256(encoded).hexdigest()
    expected_signature = hmac.new(authorization_token.encode(),
                                  b"taskmint-evaluator-result-v1:" + encoded,
                                  hashlib.sha256).hexdigest()
    if not hmac.compare_digest(result_hash, actual_hash) or not hmac.compare_digest(signature, expected_signature):
        raise RuntimeError("Evaluator result integrity verification failed")
    return response


class EvaluatorClient:
    def __init__(self, base_url="http://127.0.0.1:8781", timeout=15):
        if not base_url.startswith("http://127.0.0.1:") and not base_url.startswith("https://"):
            raise ValueError("Evaluator IPC must use loopback HTTP or HTTPS")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def create_grant(self, request, controller_token):
        """Ask the evaluator to mint one narrowly scoped grant as controller.

        Pass the controller credential only at this call site. The client does
        not retain it, and benchmark worker environments must not receive it.
        """
        if not isinstance(controller_token, str) or len(controller_token) < 32:
            raise ValueError("A configured controller credential is required")
        payload = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + controller_token}
        try:
            with urlopen(Request(self.base_url + "/v1/admin/grants", payload, headers), timeout=self.timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            raise RuntimeError(f"Evaluator grant request was rejected ({exc.code})") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Independent evaluator is unavailable") from exc

    def provision_holdout(self, request, controller_token):
        """Transfer holdout arrays directly to evaluator-owned storage.

        Call only from trusted preparation/controller code. This method does
        not retain the controller credential or cache the submitted arrays.
        """
        if not isinstance(controller_token, str) or len(controller_token) < 32:
            raise ValueError("A configured controller credential is required")
        payload = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + controller_token}
        try:
            with urlopen(Request(self.base_url + "/v1/admin/holdouts", payload, headers), timeout=self.timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            raise RuntimeError(f"Evaluator holdout provisioning was rejected ({exc.code})") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Independent evaluator is unavailable") from exc

    def evaluate(self, request):
        payload = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + request["authorization_token"]}
        try:
            with urlopen(Request(self.base_url + "/v1/evaluate", payload, headers), timeout=self.timeout) as response:
                return verify_evaluation_response(json.loads(response.read()), request["authorization_token"])
        except HTTPError as exc:
            raise RuntimeError(f"Evaluator rejected request ({exc.code})") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Independent evaluator is unavailable") from exc

    def result(self, attempt_id, token):
        req = Request(self.base_url + "/v1/evaluations/status/" + attempt_id,
                      headers={"Authorization": "Bearer " + token})
        try:
            with urlopen(req, timeout=self.timeout) as response:
                return verify_evaluation_response(json.loads(response.read()), token)
        except HTTPError as exc:
            raise RuntimeError(f"Evaluator rejected result request ({exc.code})") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Independent evaluator is unavailable") from exc
