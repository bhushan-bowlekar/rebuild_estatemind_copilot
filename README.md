# EstateMind: Mumbai Property Price Prediction and Recommender

## Goal
Help a flat buyer in the Mumbai region answer two questions:

1. **"What should this flat cost?"** → a price prediction model
2. **"Which other flats are like this one?"** → a recommender

Both are served as a live API, and the full ML workflow (pipeline, experiment tracking, testing, deployment) is automated so a new model goes live only when it is good enough.

**Live API:** https://estatemind-api-3p13.onrender.com/docs (free server, so the first request can take about a minute)

This API also powers my AI chat assistant, [estatemind-agent](https://github.com/bhushan-bowlekar/estatemind-agent).

---

## Data
About **12,000 flat listings scraped from MagicBricks** for Mumbai, Thane, Navi Mumbai and nearby areas. After cleaning, **11,812 flats** remain.

Important columns:

- `price` = listing price in crore (the target)
- `city`, `location` = where the flat is
- `bed`, `bath`, `area` = BHK, bathrooms, carpet area in sqft
- `furnish`, `status` = furnishing and ready / under construction
- `builder`, `project_name` = who built it
- `lattitude`, `longitude` and nearby schools, stations, malls = neighbourhood details

**Cleaning done:** converted prices like "85 Lac" and "1.2 Cr" to one unit, fixed area units, removed impossible rows, and added ratio features such as price per sqft. The **same cleaning function runs in training and in the API**, so the model always sees data in the format it learned.

---

## Approach

### 1. Price prediction

<p align="center">
  <img src="images/pipeline.png" alt="ML pipeline" width="90%" />
</p>

- **DVC pipeline**: cleaning → train/test split (80/20) → training → evaluation → register model. `dvc repro` reruns only the steps whose code or data changed.
- **Target = log(price)**: a few flats cost 20+ crore, and the log stops them from dominating the model.
- **Encoding**: target encoding for columns with many values (location, builder), one-hot for small ones, KNN imputation for missing numbers.
- **Optuna** tuned four models with cross-validation and picked the best:

<p align="center">
  <img src="images/model_comparison.png" alt="Model comparison" width="75%" />
</p>

- **MLflow on DagsHub** tracks every run. The best model is registered as `@staging`.

### 2. Recommender
**Content-based filtering**: every flat becomes a list of numbers (price, size, BHK, location, builder…), and two flats are similar when their lists point the same way (**cosine similarity**).

I used content-based and not collaborative filtering because there is no user history yet, only flat details.

### 3. API (FastAPI)

| Endpoint | What it does |
|---|---|
| `POST /predict` | Price from the full details of a flat |
| `POST /estimate` | Price from just city, location, BHK and area (fills the rest with typical values of that location) |
| `POST /recommend` | Similar flats for given filters (city, BHK, budget…) |
| `POST /flats` | Up to 20 listings by id |
| `GET /health` | Is the server up |

---

## Results

### Price model (hold-out test set, 2,363 flats)

| Metric | Value | In simple words |
|---|---|---|
| R² | **0.88** | explains 88% of the price differences between flats |
| MAE | **0.48 Cr** | off by about 48 lakh on average |
| MAPE | **17.9%** | off by about 18% of the price on average |
| Median error | **11%** | half of the flats are within 11% |

<p align="center">
  <img src="images/actual_vs_predicted.png" alt="Actual vs predicted price" width="60%" />
</p>

<p align="center">
  <img src="images/error_distribution.png" alt="Error distribution" width="75%" />
</p>

**Observation**

Most points sit close to the "perfect prediction" line, across cheap and expensive flats. **72% of flats are predicted within 20%** of their real price, which is good enough to tell a buyer whether a price is fair, overpriced or a bargain.

The few large errors are mostly very expensive or unusual flats, where there are fewer similar listings to learn from.

**Sample prediction from the API:**

<p align="center">
  <img src="images/sample_prediction.png" alt="Sample prediction" width="55%" />
</p>

### Recommender

The first version said every flat was almost 100% similar to every other, because big numbers like price drowned out the rest. Scaling all features and adding BHK fixed it.

Checked on 300 sample flats:

| Check | Before | After |
|---|---|---|
| Recommended flat in the same location | 15% | **66%** |
| Average price difference from the chosen flat | 50% | **37%** |

---

## MLOps: how a new model goes live

```
git push → CI tests the model → promote to @production → build Docker image → deploy on Render
```

1. **CI (GitHub Actions)** pulls the data with DVC and runs **59 tests**: model registry, model performance, recommender, API and Streamlit pages.
2. **Quality gate**: the model is promoted from `@staging` to `@production` only if MAE ≤ 0.60 Cr, MAPE ≤ 25%, and it is not more than 1% worse than the current production model.
3. **CD** builds a Docker image, pushes it to GitHub Container Registry (ghcr.io) and redeploys Render.

If a new model is worse, it is not promoted and the live API keeps the old one.

<p align="center">
  <img src="images/dagshub_production.png" alt="Model registry on DagsHub" width="90%" />
</p>

**All free tools:** DagsHub instead of AWS S3, ghcr.io instead of AWS ECR, Render instead of AWS EC2.

---

## Streamlit app
A quick Python website with two pages:

- **Price prediction**: enter 6 details and get a price, a likely range, and ₹/sqft compared with the area
- **Recommendations**: filters, similar flats, a compare tray (up to 4 flats), rent estimate and a map

<p align="center">
  <img src="images/streamlit_price.png" alt="Streamlit price page" width="49%" />
  <img src="images/streamlit_recommend.png" alt="Streamlit recommendations page" width="49%" />
</p>

---

## How to run

```bash
python -m venv myenv
myenv\Scripts\activate
pip install -r requirements-dev.txt
dvc pull                 # download data and model files
dvc repro                # run the pipeline
python app.py            # API at http://localhost:8000/docs
python -m streamlit run streamlit_app/main.py
pytest tests -v
```

---

## Project structure

```
rebuild_estatemind_copilot/
├── app.py                        # FastAPI: /predict, /estimate, /recommend, /flats
├── dvc.yaml, params.yaml         # pipeline stages and settings
├── src/
│   ├── data/                     # data_cleaning.py, data_preparation.py
│   ├── models/                   # training (Optuna), evaluation, register, estimate, quality gate
│   └── recommender/              # cleaning + content-based filtering
├── streamlit_app/                # price and recommendations pages
├── scripts/                      # promote_model_to_prod.py, sample_predictions.py
├── tests/                        # 59 tests (run in CI)
├── notebooks/                    # experiments
├── Dockerfile
└── .github/workflows/ci_cd.yaml  # CI (test + promote) and CD (build + deploy)
```

---

## Possible next steps
- Retrain on fresher listings and add rental prices.
- Use saved flats from the chat app to improve recommendations (collaborative filtering).
- Add monitoring to catch when new listings drift away from the training data.
