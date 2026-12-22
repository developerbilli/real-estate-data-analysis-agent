FROM python:3.11-slim

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir flask==3.1.3 pydantic==2.12.5 openpyxl==3.1.5 gunicorn==23.0.0 \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 5050
CMD ["gunicorn", "--bind", "0.0.0.0:5050", "--workers", "2", "--graceful-timeout", "30", "app:app"]
