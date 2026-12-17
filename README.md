# EstateMind: Property Price Prediction and Recommendation (Mumbai region)

## Goal
Help a flat buyer answer two questions:

1. **"What should this flat cost?"** → a price prediction model
2. **"Which other flats are like this one?"** → a recommendation system

Both run as a live API. The whole ML workflow (cleaning, training, tracking, testing, deployment) is automated, so a new model goes live only when it is good enough.

**Live API:** https://estatemind-api-3p13.onrender.com/docs (free server: the first request can take about a minute)

This API also powers my AI chat assistant, [estatemind-agent](https://github.com/bhushan-bowlekar/estatemind-agent).

### Tools and techniques at a glance

| Area | Used |
|---|---|
| Data and cleaning | pandas, NumPy, regex parsing, Haversine distance, one cleaning function for training and API |
| Experiments (notebooks) | EDA, missing-value analysis, LOF / IQR outlier removal, RFECV and permutation-importance feature selection, TF-IDF + SVD, Word2Vec (CBOW, Skip-gram), Sentence-BERT, 43 MLflow-tracked experiments |
| Preprocessing | `ColumnTransformer`, KNN / median / most-frequent imputation, one-hot, ordinal, multi-label binarizer, missing indicators, StandardScaler, MinMaxScaler, fold-safe target encoding |
| Modelling | Random Forest, Extra Trees, LightGBM, XGBoost, log-target, K-fold CV, Optuna (TPE + median pruner), L1/L2 regularization, early stopping, OOF CV ensemble |
| Recommendation | content-based filtering, cosine similarity |
| MLOps | DVC pipeline, MLflow tracking + model registry on DagsHub, `@staging` → `@production` quality gate |
| Serving and deployment | FastAPI, Pydantic, Docker, GitHub Container Registry, Render, Streamlit |
| Testing and CI/CD | pytest (68 tests), GitHub Actions CI + CD |

---

## Project flow

<p align="center">
  <img src="images/project_flow.png" alt="Project flow" width="95%" />
</p>

### Full flow (detailed)

Every script, file and step in one picture: the training pipeline, the recommender pipeline, CI/CD, and how `app.py` turns raw JSON into a price.
Rectangles are scripts or steps, pills are files, circles are start and end points, and the diamond is the quality gate.

<p align="center">
  <img src="images/full_flow.png" alt="Full project flow" width="95%" />
</p>

The sections below explain each part in detail.

---

## 1. Experiments in notebooks
Before writing the pipeline, I explored the data and tested ideas in 20 Jupyter notebooks. Every experiment was logged to MLflow, so I could compare runs and keep only what helped. The notebooks are kept in [`notebooks/`](notebooks) as the record of how each decision was made. The final, clean code lives in `src/`.

| Notebooks | What I did |
|---|---|
| 1 | Data cleaning: parse prices, areas and floors from text, fix types, build new features |
| 2–3 | Univariate and multivariate analysis: distributions, skew, how each feature relates to price |
| 4 | Missing values: which columns are missing, and whether missing means something |
| 5 | Basic analysis to prepare the baseline model |
| 6–20 | 43 model experiments (below) |

<p align="center">
  <img src="images/experiment_journey.png" alt="Test error across 43 experiments" width="95%" />
</p>

| Experiments | What I tried | What I learned |
|---|---|---|
| 1–18 | Random Forest baseline; scaling; feature selection (RFECV, permutation importance); outlier removal (LOF, IQR); text features from `nearby_landmarks` (Word2Vec CBOW and Skip-gram, Sentence-BERT) | Error stayed around 19–21%. IQR outlier removal made it much worse (34%). The text embeddings added little. |
| 19–31 | Target encoding on high-cardinality columns; TF-IDF + SVD on landmarks; keep only the top-K categories | Brought the error down to about 18%. But the target encoding was fitted on all the data, so the scores were a little too optimistic (leakage). |
| 32–34 | Switched to LightGBM, tuned with Optuna | R² went up to 0.92; MAPE about 18.5%. |
| 35–40 | **CV-safe target encoding** (fitted inside each fold), **out-of-fold CV ensemble**, Optuna tuning | Biggest jump: about 17%, and now an honest score. Selecting features on all the data leaked too, so I moved it inside the folds. |
| 41–43 | Stage-wise workflow: Optuna searches 4 models at once, then CV ensemble, then final refit | About 16%. This became the code in `src/` and the DVC pipeline. |

The notebook scores are not directly comparable with the pipeline results in [section 6](#6-evaluation): the notebooks remove 228 more duplicate rows and use a different random split, so they test on different flats.

## 2. Data
- **Source:** flat listings scraped from **MagicBricks** for Mumbai, Thane, Navi Mumbai and nearby areas.
- **Raw:** 12,022 listings × 290 columns (listing details, address, nearby places, amenities, ratings).
- **After cleaning:** 11,812 flats × 73 columns.
- **Split:** 80% train (9,449 flats) / 20% test (2,363 flats), fixed seed.

## 3. Data cleaning
`src/data/data_cleaning.py`

- **Price:** text like "85 Lac" or "1.2 Cr" → one number in crore.
- **Area:** carpet / built-up / super built-up combined into one `area` column; unsupported units removed.
- **Rooms and floors:** `bed`, `bath`, `balcony`, `parking`, `flat_on_floor`, `total_floor` parsed from text.
- **Location:** city and locality pulled from the address; misspellings mapped to one name ("rd" → "road", east/west suffixes).
- **Nearby places:** for schools, transport, malls, hospitals, offices and tourist spots → mean distance, nearest distance, and how many are within 2 km.
- **Distance to city centre** with the Haversine formula.
- **Engineered ratios:** area per bedroom, bath-to-bed, floor ratio, project density, and more.
- **Amenities:** combined into a count and a weighted score.
- **Removed:** duplicates, rent and apartment listings, impossible values and columns more than 70% empty; wrong coordinates were cleared.

**One function for training and for the API.** `perform_property_data_cleaning(df, training=True/False)`:

| | Training (`training=True`, DVC) | API (`training=False`, one flat) |
|---|---|---|
| Target `price` | parsed and kept | not present, skipped |
| Drop all-empty columns | checks the whole dataset | skipped: one flat has many empty fields that are not empty in the full data, so dropping them would remove real features |
| Every other step | same | same |

So the API sees exactly the features the model was trained on.

## 4. Preprocessing
`src/models/model_config.py`: one `ColumnTransformer` with a different technique for each group of columns.

| Columns | Technique |
|---|---|
| 44 numeric features (area, distances, ratios, ratings, floors…) | KNN imputation |
| `lattitude`, `longitude`, `lift` | median imputation |
| `property_type` | most-frequent imputation + one-hot |
| `status`, `furnish` | most-frequent imputation + **ordinal** (under construction < ready; unfurnished < furnished) |
| `ownership`, `facing` | "missing" category + one-hot |
| `overlooking`, `extra_rooms`, `flooring` (several values per flat) | "missing" category + **multi-label binarizer** |
| `assigned_amenities_score` | missing indicator + KNN imputation + MinMax scaling |
| `construction` (age band) | missing indicator + ordinal encoding |
| `city`, `seller` | one-hot |
| `distance_to_center_km` | KNN imputation + MinMax scaling |
| "within 2 km" counts | StandardScaler |
| `builder`, `project_name`, `location` (hundreds of values) | rare values → "other", then **target encoding** (smoothing 0.5), fitted inside each fold |
| target `price` | `log1p` (prices are very skewed), converted back with `expm1` |

## 5. Model building

**4 models tried:** Random Forest, Extra Trees, LightGBM, XGBoost.

**Hyperparameter search:**
- Experiments 1–31 used fixed settings, so I could see the effect of each data change on its own.
- From experiment 32 I used **Optuna**: it searches the model type *and* its settings together, learns from earlier trials (TPE sampler) and stops weak trials early (median pruner), so it finds good settings in far fewer runs.

**Regularization (to avoid overfitting):**

| Model | How |
|---|---|
| LightGBM, XGBoost | L1 (`reg_alpha`) and L2 (`reg_lambda`), row/column subsampling, **early stopping** on the validation fold |
| Random Forest, Extra Trees | limits on `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features` |

### Stage-wise production workflow

<p align="center">
  <img src="images/training_workflow.png" alt="Training workflow" width="95%" />
</p>

| Stage | What happens |
|---|---|
| **Stage 1: Optuna-tuned multi-model search** | For every trial, K-fold CV runs the full chain inside each fold: target encoding and the preprocessor are **fitted on the training fold only**, then the model is scored on the held-out fold (MAE in crore). This is **CV-safe inline target encoding**: no leakage from the fold being scored. |
| **Stage 2: OOF-based CV ensemble** | The best model is trained once per fold. Each flat gets an **out-of-fold prediction** from the model that never saw it, giving an honest training score. Test predictions are averaged across the folds. |
| **Stage 3: Final model** | The best settings are refit on all training data, then evaluated on the untouched test set. |

<p align="center">
  <img src="images/model_comparison.png" alt="Model comparison" width="75%" />
</p>

**XGBoost won** with the lowest cross-validated error: **0.45 Cr**, against 0.49 for Random Forest, 0.53 for Extra Trees and 0.57 for LightGBM. Its best settings were shallow trees (max depth 4), learning rate 0.05 and early stopping.

In Stage 2 the out-of-fold score on the training data was R² 0.91 and MAPE 17.4%, close to the test score below, so the model is not overfitting badly.

## 6. Evaluation

**Metrics used:** MAE (main, in crore), RMSE, R², MAPE.

| Metric (test set, 2,363 flats) | Value | In simple words |
|---|---|---|
| R² | **0.89** | explains 89% of the price differences between flats |
| MAE | **0.45 Cr** | off by about 45 lakh on average |
| MAPE | **16.8%** | off by about 17% of the price on average |
| Median error | **10.5%** | half of the flats are within about 10% |

<p align="center">
  <img src="images/actual_vs_predicted.png" alt="Actual vs predicted" width="60%" />
</p>

<p align="center">
  <img src="images/error_distribution.png" alt="Error distribution" width="75%" />
</p>

**More tuning helped**

My first run used a quick search (3 Optuna trials, 2 folds) and picked Random Forest: MAE 0.48 Cr, MAPE 17.9%, R² 0.88. With a fuller search (30 trials, 5 folds, set in `params.yaml`) Optuna found XGBoost, which cut the error on every metric. Because DVC tracks `params.yaml`, this was just: change two numbers, run `dvc repro`, merge, and CI/CD promoted the new model.

**Observation**

Most flats sit close to the "perfect prediction" line, for cheap and expensive flats alike. **74% of flats are predicted within 20%** of their real price, good enough to tell a buyer whether a price is fair, overpriced or a bargain. The largest errors are very expensive or unusual flats, which have few similar listings to learn from.

## 7. DVC pipeline
Every step runs with one command, `dvc repro`, which reruns only the stages whose code, data or `params.yaml` changed.

```
property_data_cleaning → data_preparation → preprocessing_and_train → evaluation → register_model
property_data_cleaning_rec → recommender_build
```

Data and outputs are versioned with DVC and stored on **DagsHub** (instead of AWS S3); `dvc.lock` records the exact version of every file.

## 8. Experiment tracking and model registry (MLflow on DagsHub)
- Every run logs its parameters, metrics, model, preprocessor and encoders to **MLflow**, so models can be compared side by side.
- The best model is registered in the **Model Registry** with the alias `@staging`.
- After it passes the tests and the quality gate, it gets `@production`. The live API loads `@production`.
- **Rollback:** to go back to an earlier model, move the `@production` alias to that version and restart the API. No retraining needed.

<p align="center">
  <img src="images/dagshub_production.png" alt="Model registry on DagsHub" width="95%" />
</p>

## 9. Recommendation system
**Content-based filtering:** every flat becomes a list of numbers, and two flats are similar when their lists point the same way (**cosine similarity**).

- Numbers (area, rooms, ratings, distances, price per sqft…): median imputation + StandardScaler
- Categories (type, ownership, facing, city, furnishing, status) and builder / location: one-hot
- Each row is normalised to length 1, so cosine similarity compares the pattern, not the size

**Why content-based?** There is no user history yet (no ratings or clicks), so collaborative filtering would face a cold start. Content-based works from day one using only the flat details.

**Improvement I measured (300 sample flats):**

| Check | Before | After scaling + BHK feature |
|---|---|---|
| Recommended flat in the same location | 15% | **66%** |
| Average price difference from the chosen flat | 50% | **37%** |

Before scaling, large numbers like price per sqft dominated, and every flat looked about 100% similar to every other.

## 10. FastAPI

| Endpoint | What it does |
|---|---|
| `POST /predict` | Price from the full details of a flat |
| `POST /estimate` | Price from just city, location, BHK and area (other features filled with typical values for that location), plus a likely range |
| `POST /recommend` | Similar flats for filters (city, BHK, budget…), `static` or `dynamic` mode, k = 1–50 |
| `POST /flats` | Up to 20 listings by ID |
| `GET /health` | Is the server up |

Pydantic checks every request, so bad input gets a clear `422` instead of crashing the model. Unknown locations get a `404` with suggestions.

<p align="center">
  <img src="images/sample_prediction.png" alt="Sample prediction" width="55%" />
</p>

## 11. Docker
- One image serves all endpoints: Python 3.11-slim with only the API packages.
- **The price model is not inside the image.** The container downloads the `@production` model from DagsHub at startup, so a new model needs only a restart, not a rebuild.
- The recommender files (~44 MB) are baked into the image during CD.
- The DagsHub token is passed at run time and never stored in the image.

## 12. Tests (68, pytest)

| File | Checks |
|---|---|
| `test_model_registry.py` (3) | `@staging` exists, loads, and its preprocessor and encoders come from the same run |
| `test_model_performance.py` (1) | test MAE ≤ 0.60 Cr and MAPE ≤ 25% |
| `test_recommender.py` (8) | saved files match the data, filters work, results repeatable, quality (same city ≥ 90%, location ≥ 55%, BHK ≥ 55%) |
| `test_recommend_api.py` (14) | filters, sorting, no NaN in JSON, 404 / 422 / 503 errors, `/flats` order |
| `test_estimate_api.py` (14) | bigger flat costs more, same price as the Streamlit page, unknown location → 404 with suggestions |
| `test_price_prediction.py` (14) | feature formulas match cleaning, estimates close to real prices on unseen flats |
| `test_streamlit_app.py` (14) | pages load, filters, compare tray, rent estimate, reset |

## 13. CI/CD (GitHub Actions)

<p align="center">
  <img src="images/cicd.png" alt="CI/CD pipeline" width="95%" />
</p>

**CI** (every push and pull request):
1. Check out the code, install Python 3.11 and the packages.
2. `dvc pull` the files the tests need.
3. Run the tests: model registry → model performance → recommender → APIs → Streamlit.
4. **Promote** `@staging` to `@production` only if MAE ≤ 0.60 Cr, MAPE ≤ 25% and the model is no more than 1% worse than the current production model (push to master only).

**CD** (push to master, only after CI passes):
1. `dvc pull` the recommender files.
2. Build the Docker image and push it to **GitHub Container Registry** (tags: `latest` + commit id).
3. Call Render's deploy hook, and **Render** runs the new image.

If a new model is worse, it isn't promoted and the live API keeps the old one.

**All free:** DagsHub instead of S3, ghcr.io instead of ECR, Render instead of EC2.

## 14. Streamlit app
A quick Python website with two pages:
- **Price prediction:** enter 6 details and get a price, a likely range, and ₹/sqft compared with the area (11% median error on unseen flats).
- **Recommendations:** filters, similar flats, a compare tray (up to 4 flats), rent estimate and a map.

<p align="center">
  <img src="images/streamlit_price.png" alt="Streamlit price page" width="85%" />
</p>

<p align="center">
  <img src="images/streamlit_recommend.png" alt="Streamlit recommendations page" width="95%" />
</p>

---

## Problems I faced and how I solved them

| Problem | Fix |
|---|---|
| Target encoding uses the target, so encoding before the CV split leaked the answer into validation | Fit the target encoder **inside each fold**, on the training part only |
| The API gets one flat, where many columns are empty, so the "drop all-empty columns" step would delete real features | `training=True/False` flag: that step runs only in training |
| Every recommended flat looked ~100% similar | StandardScaler + BHK feature (same-location matches 15% → 66%) |
| Docker container crashed on start | DagsHub ignored the token env var and tried a browser login; fixed with `dagshub.auth.add_app_token()` before `dagshub.init()` |
| Free server has only 512 MB RAM | Recommender loads only 18 columns (~13 MB instead of 202 MB) |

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

## Project structure

```
rebuild_estatemind_copilot/
├── notebooks/                    # experiments: cleaning, preprocessing, models
├── src/
│   ├── data/                     # data_cleaning.py (training=True/False), data_preparation.py
│   ├── models/                   # model_config, preprocess_train (Optuna + CV), evaluation,
│   │                             # register_model, estimate, quality_gate
│   └── recommender/              # cleaning + content-based filtering + API
├── app.py                        # FastAPI: /predict, /estimate, /recommend, /flats
├── dvc.yaml, params.yaml         # pipeline stages and settings
├── streamlit_app/                # price and recommendations pages
├── scripts/                      # promote_model_to_prod.py, sample_predictions.py
├── tests/                        # 68 tests
├── Dockerfile
└── .github/workflows/ci_cd.yaml  # CI (test + promote) and CD (build + deploy)
```

## Possible next steps
- Retrain on fresher listings and add rental prices.
- Use saved flats from the chat app for collaborative filtering (hybrid recommender).
- Add monitoring to catch when new listings drift away from the training data.
