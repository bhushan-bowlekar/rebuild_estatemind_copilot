# ===============================
# Dockerfile - Home Price Prediction + Estimate + Recommend API (app.py)
# ===============================
# The model, preprocessor, cleaner and target encoder are NOT inside the image.
# app.py downloads them from the DagsHub MLflow registry at startup, so pass
# the token when you RUN the container (never at build time):
#   docker build -t estatemind-api .
#   docker run -p 8000:8000 -e DAGSHUB_TOKEN=<token> estatemind-api

# Same Python as myenv and CI, so pickled models load safely
FROM python:3.11-slim

# LightGBM needs OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install packages first so this layer is cached when only code changes
COPY requirements-dockers.txt ./
RUN pip install --no-cache-dir -r requirements-dockers.txt

# Copy only what app.py needs
COPY app.py params.yaml ./
COPY src/ ./src/
# DVC-tracked (not in git): run "dvc pull cache/run_information.json" before building
COPY cache/run_information.json ./cache/run_information.json
# Recommender for POST /recommend (DVC-tracked, ~44 MB):
#   dvc pull data/cleaned/final_cleaned_rec_data.csv cache/recommender/features.npz
COPY data/cleaned/final_cleaned_rec_data.csv ./data/cleaned/final_cleaned_rec_data.csv
COPY cache/recommender/features.npz ./cache/recommender/features.npz
# Price estimate for POST /estimate (DVC-tracked, ~4 MB):
#   dvc pull data/interim/train.csv cache/evaluation/eval_metrics.json
COPY data/interim/train.csv ./data/interim/train.csv
COPY cache/evaluation/eval_metrics.json ./cache/evaluation/eval_metrics.json

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MODEL_ALIAS=production

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
