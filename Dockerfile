FROM python:3.11-slim

# No .pyc files in the image; logs are flushed immediately so `docker logs` shows them live.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app

# implicit's compiled ALS uses OpenMP threads, whose runtime (libgomp) the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Dependencies first: this layer is cached and only rebuilt when requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY recsys/ recsys/

EXPOSE 8000
CMD ["python", "-m", "recsys.serving.main", "--port=8000"]
