# Dellivery NDR rescue pilot — FastAPI app image (Checkpoint 4, Step 4B).
FROM python:3.12-slim

# Unbuffered logs for the platform log drain; no .pyc clutter in the image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first so code changes never invalidate the pip layer.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# App code, static UI (ops console + customer chat) and the eval harness.
COPY app/ ./app/
COPY static/ ./static/
COPY scripts/ ./scripts/

# Run as a non-root user; /app stays writable for the default SQLite file.
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# /health probes the database for real; a non-200 marks the container unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=4)"

# Render (and most PaaS) inject PORT; fall back to 8000 for local runs.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
