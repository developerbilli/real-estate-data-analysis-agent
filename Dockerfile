# For strict reproducible builds, pin to an immutable digest from your registry:
# FROM python:3.11-slim@sha256:<verified-digest>
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash appuser
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app
RUN chown -R 10001:10001 /app

USER 10001:10001
EXPOSE 5050
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5050/health', timeout=4).read()"]
CMD ["gunicorn", "--bind", "0.0.0.0:5050", "--workers", "2", "--graceful-timeout", "30", "app:app"]
