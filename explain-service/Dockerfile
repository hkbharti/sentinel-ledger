FROM python:3.10-slim

WORKDIR /app

# libgomp1 required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY explain-service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY explain-service/main.py ./main.py
COPY ml/artifacts ./artifacts

ENV ARTIFACTS_DIR=/app/artifacts
EXPOSE 8001

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8001}"]
