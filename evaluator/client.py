"""Controller-side HTTP client; accepts only scoped one-use capabilities."""
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class EvaluatorClient:
    def __init__(self, base_url="http://127.0.0.1:8781", timeout=15):
        if not base_url.startswith("http://127.0.0.1:") and not base_url.startswith("https://"):
            raise ValueError("Evaluator IPC must use loopback HTTP or HTTPS")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def evaluate(self, request):
        payload = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + request["authorization_token"]}
        try:
            with urlopen(Request(self.base_url + "/v1/evaluate", payload, headers), timeout=self.timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            raise RuntimeError(f"Evaluator rejected request ({exc.code})") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Independent evaluator is unavailable") from exc

    def result(self, attempt_id, token):
        req = Request(self.base_url + "/v1/evaluations/status/" + attempt_id,
                      headers={"Authorization": "Bearer " + token})
        try:
            with urlopen(req, timeout=self.timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            raise RuntimeError(f"Evaluator rejected result request ({exc.code})") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Independent evaluator is unavailable") from exc
