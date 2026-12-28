# syntax=docker/dockerfile:1.7
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv/taskmint
COPY workers/selection-requirements.txt /tmp/selection-requirements.txt
RUN pip install --no-cache-dir -r /tmp/selection-requirements.txt \
 && python - <<'PY'
from pathlib import Path
import sklearn
data = Path(sklearn.__file__).parent / "datasets" / "data"
if not data.is_dir():
    raise SystemExit("scikit-learn dataset resource path not found")
for path in data.iterdir():
    if path.is_file():
        path.unlink()
PY
RUN useradd --system --uid 10002 --home-dir /nonexistent --shell /usr/sbin/nologin taskmint-selection
COPY research /srv/taskmint/research
COPY workers /srv/taskmint/workers
RUN chown -R root:root /srv/taskmint && chmod -R a+rX /srv/taskmint
USER 10002:10002
ENTRYPOINT ["python", "-m", "workers.benchmark"]
