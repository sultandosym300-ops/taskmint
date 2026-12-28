FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TASKMINT_EVALUATOR_ROOT=/var/lib/taskmint-evaluator
WORKDIR /srv/taskmint
COPY evaluator/requirements.txt /srv/taskmint/evaluator/requirements.txt
RUN pip install --no-cache-dir -r evaluator/requirements.txt \
 && useradd --system --uid 10003 --home-dir /nonexistent --shell /usr/sbin/nologin taskmint-evaluator
COPY evaluator /srv/taskmint/evaluator
USER 10003:10003
EXPOSE 8781
CMD ["uvicorn", "evaluator.service:app", "--host", "0.0.0.0", "--port", "8781", "--workers", "1"]
