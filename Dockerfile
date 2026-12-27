FROM python:3.12-slim AS builder
WORKDIR /build
RUN python -m venv /opt/venv
COPY requirements-api.txt .
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements-api.txt
COPY pyproject.toml README.md ./
COPY predictive_maintenance_mlops ./predictive_maintenance_mlops
RUN /opt/venv/bin/pip install --no-cache-dir --no-deps .

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 app
WORKDIR /app
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
COPY --from=builder /opt/venv /opt/venv
COPY api ./api
COPY mcp_server ./mcp_server
COPY models/final_model.joblib ./models/
COPY reports/threshold.json reports/metrics.json reports/reference_sample.csv ./reports/
RUN mkdir data && chown app:app data
USER app
EXPOSE 8000 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]