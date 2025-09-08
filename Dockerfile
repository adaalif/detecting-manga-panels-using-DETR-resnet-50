# Slim, single-stage Dockerfile optimized for image size
# Multi-stage build for small runtime image

# Builder stage: install Python dependencies only
FROM python:3.9-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /tmp
COPY requirements.txt .
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Runtime stage
FROM python:3.9-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEVICE=cpu \
    THRESHOLD=0.5 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    NUMEXPR_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    libgl1 \
    libglib2.0-0 \
    libjpeg62-turbo \
    libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local /usr/local

# Working directory
WORKDIR /app

# Copy application files
COPY app.py .
COPY static/ ./static/
COPY detr_model_weights.pth .

# Expose port
EXPOSE 8000

# Health check (allow model load time)
HEALTHCHECK --interval=10s --timeout=10s --start-period=60s --retries=5 \
    CMD python -c "import requests; r=requests.get('http://localhost:8000/healthz'); exit(0 if r.status_code==200 else 1)" || exit 1

# Entrypoint
CMD ["python", "app.py"]
