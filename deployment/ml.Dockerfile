# syntax=docker/dockerfile:1
#
# Production image for the ML service. Built, tested and published by .github/workflows/deploy.yml:
#   docker build -f deployment/ml.Dockerfile -t shopiq-ml .
# It holds no secrets: BACKEND_URL and INTERNAL_API_KEY come from the server's app settings.

FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY startup.sh .
COPY app ./app

RUN useradd --system --no-create-home app
USER app

EXPOSE 8000
CMD ["bash", "startup.sh"]
