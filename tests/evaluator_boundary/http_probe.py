"""Small unprivileged-UID HTTP probe used by the Linux identity test."""
import json
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen


url, method, input_file = sys.argv[1:4]
payload = json.load(open(input_file, encoding="utf-8"))
controller_token = payload.pop("controller_token", None)
body = json.dumps(payload).encode() if method == "POST" else None
headers = {}
if method == "POST":
    headers["Content-Type"] = "application/json"
token = payload.get("authorization_token")
if token:
    headers["Authorization"] = "Bearer " + token
elif controller_token:
    headers["Authorization"] = "Bearer " + controller_token
try:
    with urlopen(Request(url, body, headers, method=method), timeout=5) as response:
        print(json.dumps({"status_code": response.status, "body": json.loads(response.read())}))
except HTTPError as exc:
    print(json.dumps({"status_code": exc.code, "body": exc.read().decode(errors="replace")}))
