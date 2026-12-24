# Hotel Booking Cancellation Prediction System: an End-to-End ML Application with Deployment

**Devixo Solutions · AI/ML Internship Program · Task 04: End-to-End ML Application with Deployment**

**Author:** Saba Ahmad

**🌐 Live app:** <https://devixo-aiml-task-04-ml-application-akayhh5p7wtrk4zjhbovk5.streamlit.app/>  
**Repository:** <https://github.com/hafizzohaibaslam/Devixo-AIML-Task-04-ML-Application>

---

## Project Objective
Build a complete machine learning **application**, not only a notebook: it takes real-world user input (the details of a hotel
booking), processes it with the saved pipeline, predicts whether the booking will be cancelled and presents the result, with its
probability and the reasons behind it, in an interactive Streamlit interface that is ready to deploy online.

Chosen project from the task list: **Customer Churn Prediction System**, applied to hotels: a cancelled booking is a customer who
leaves before the stay. It continues **Task 01** (exploratory analysis: 27.7% of bookings cancelled, about €11.5 M of room revenue),
**Task 02** (six models compared) and **Task 03** (reusable pipeline) on the same real-world dataset.

## Dataset
| | |
|---|---|
| **Name** | Hotel Booking Demand |
| **Source** | Kaggle: <https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand> (Antonio, Almeida & Nunes, *Data in Brief* 22, 2019) |
| **Size (raw)** | 119,390 rows × 32 columns (City Hotel Lisbon + Resort Hotel Algarve, arrivals July 2015 to August 2017) |
| **Size (cleaned)** | 86,628 bookings (69,302 train / 17,326 test, stratified 80/20) |
| **Target** | `is_canceled` (27.7% cancelled, 72.3% kept) |

## Technologies
Python 3.13 · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · Seaborn · Altair · Joblib / Pickle · Streamlit · Git & GitHub · Docker

## Project Structure
```
Task_04_AI_ML/
├── app/                                    # Streamlit application (multi-page)
│   ├── Home.py                             # entry point: streamlit run app/Home.py
│   ├── common.py                           # cached model/data loading, styling, gauge chart
│   └── pages/
│       ├── 1_🔮_Predict.py                 # single booking: probability, risk, action, explanation, all models
│       ├── 2_📂_Batch_Scoring.py           # CSV upload -> scored CSV download
│       ├── 3_📊_Data_Explorer.py           # data visualization page with filters
│       ├── 4_📈_Model_Performance.py       # metrics, confusion matrix + threshold slider, ROC, importance
│       └── 5_ℹ️_About.py
├── src/                                    # reusable ML package (used by notebook, scripts and app)
│   ├── data.py                             # load_raw(), clean_data()
│   ├── outliers.py                         # detect_outliers_iqr(), OutlierCapper (new)
│   ├── features.py                         # FeatureEngineer (22 engineered features)
│   ├── pipeline.py                         # build_pipeline(): capping -> features -> encoding/scaling -> model
│   ├── models.py                           # 5 model definitions + search spaces
│   ├── predict.py                          # load models, predict_bookings(), explain_booking(), CLI
│   └── train.py                            # python -m src.train  (retrain from the raw CSV)
├── notebook/Task_04_ML_Application.ipynb   # full workflow, executed with outputs
├── models/
│   ├── final_model.joblib / final_model.pkl  # best pipeline (tuned XGBoost), Joblib and Pickle
│   ├── all_models/*.joblib                 # all five tuned pipelines (model selector in the app)
│   └── model_metadata.json                 # thresholds, parameters, metrics, input options
├── dataset/
│   ├── hotel_bookings.csv                  # raw Kaggle data (same file as Tasks 01-03)
│   ├── hotel_bookings_cleaned.csv.gz       # cleaned data for the Data Explorer page
│   └── task03_final_ranking.csv            # Task 03 results, for comparison
├── results/                                # result tables (CSV) and test-set probabilities
├── images/                                 # charts, workflow diagram, code/output/app screenshots
├── report/Task_04_Report.pdf
├── tests/test_app.py                       # smoke tests: models + every app page (Streamlit AppTest)
├── .streamlit/config.toml                  # theme and server settings
├── Dockerfile, .dockerignore               # container deployment
├── requirements.txt                        # pinned runtime dependencies (app + training)
└── requirements-dev.txt                    # + Jupyter for the notebook
```

## How to Run
```bash
pip install -r requirements.txt

# 1. The application
streamlit run app/Home.py                       # opens http://localhost:8501

# 2. The full ML workflow (about 7 minutes on 4 CPU cores)
pip install -r requirements-dev.txt
cd notebook && jupyter notebook Task_04_ML_Application.ipynb     # Run All

# 3. Scripts (from the project root)
python -m src.train                             # retrain all five models with the stored hyperparameters
python -m src.predict --input bookings.csv --output scored.csv [--model random_forest]
python tests/test_app.py                        # smoke tests before deploying
```

## Workflow
**1. Data processing:** load the CSV (`NULL` read as missing) → missing values (company → flag, agent → 0, country → "Unknown",
children → 0) → 31,998 duplicates and 764 invalid rows removed, leakage columns dropped → **outlier detection** with the IQR rule
and z-scores, extremes **capped at the training 99th percentile** (`OutlierCapper`, inside the Pipeline) → 22 engineered features
→ `OneHotEncoder` (7 categorical), `TargetEncoder` (country, agent), `StandardScaler` (28 numerical) → 63 model columns.

**2. Model development:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting (HistGB) and XGBoost (+ majority
baseline), reported with Accuracy, Precision, Recall, F1, confusion matrices and ROC-AUC.

**3. Hyperparameter tuning:** `GridSearchCV` (Logistic Regression, Decision Tree) and `RandomizedSearchCV` (Random Forest, HistGB,
XGBoost), 3-fold stratified CV on the training set, F1 scoring; before/after comparison on the test set; best model by CV F1;
decision threshold per model from out-of-fold predictions.

**4. Model saving:** final pipeline with **Joblib and Pickle**; all five tuned pipelines with Joblib; JSON metadata.

**5. Streamlit application** and **6. deployment** (below).

## Results (test set, 17,326 unseen bookings)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost (tuned) @ 0.472** | **0.835** | 0.667 | **0.808** | **0.731** | **0.912** |
| Random Forest (tuned) @ 0.509 | 0.836 | 0.678 | 0.778 | 0.724 | 0.907 |
| Gradient Boosting (HistGB) (tuned) @ 0.567 | 0.835 | 0.672 | 0.787 | 0.725 | 0.910 |
| Decision Tree (tuned) @ 0.347 | 0.808 | 0.623 | 0.775 | 0.691 | 0.884 |
| Logistic Regression (tuned) @ 0.553 | 0.793 | 0.600 | 0.754 | 0.668 | 0.868 |
| *XGBoost before tuning (0.5)* | 0.843 | 0.751 | 0.651 | 0.697 | 0.911 |
| *Baseline (majority class)* | 0.723 | 0.000 | 0.000 | 0.000 | 0.500 |

Tuning plus a tuned threshold raised the F1 of every model (Decision Tree 0.625 → 0.691, Logistic Regression 0.629 → 0.668,
HistGB 0.689 → 0.725, Random Forest 0.702 → 0.724, XGBoost 0.697 → 0.731). **Final model: tuned XGBoost** (best 3-fold CV F1 0.718): it catches 81% of cancellations with 67% precision.
Most important inputs (permutation importance): agent, country, lead time, special requests, market segment, parking spaces, price.

## The Application
| Page | Features |
|---|---|
| **Home** | Overview, key numbers, navigation |
| **🔮 Predict** | Form with 4 tabs and example bookings → **Predict** button → probability gauge, prediction, risk band, suggested action, revenue at risk, **“Why this prediction?”** (per-booking explanation), **what all five models say**; model selector and custom threshold in the sidebar |
| **📂 Batch Scoring** | Upload a CSV (or use the sample), score all bookings, risk distribution, accuracy check if the outcome is present, download |
| **📊 Data Explorer** | Filters (hotel, year, segment, deposit, lead time) → KPIs and interactive charts over time, lead time & price, segments, countries, correlations |
| **📈 Model Performance** | All models before/after tuning, confusion matrix and metrics **at any threshold**, ROC curves, feature importance, hyperparameters |
| **ℹ️ About** | Data, pipeline, how to read a prediction, limitations |

Bonus items of the task: ✅ prediction probability · ✅ feature importance (global and per booking) · ✅ data visualization page ·
✅ model performance page · ✅ multiple model selection.

## Deployment
The app is **live on Streamlit Community Cloud**: <https://devixo-aiml-task-04-ml-application-akayhh5p7wtrk4zjhbovk5.streamlit.app/>

It was deployed with the steps below.

**Streamlit Community Cloud (free):**
1. Push this folder to a public GitHub repository (see below).
2. Go to <https://share.streamlit.io> → **Create app** → *Deploy a public app from GitHub*.
3. Repository: this repo · Branch: `main` · Main file path: `app/Home.py` · *Advanced settings* → Python **3.13**.
4. Deploy. Streamlit installs `requirements.txt` (versions pinned so the saved models load exactly) and gives a public
   `https://<name>.streamlit.app` URL.

**Docker (Render, Railway, Hugging Face Spaces, any VM):**
```bash
docker build -t hotel-cancel .
docker run -p 8501:8501 hotel-cancel            # http://localhost:8501
```

**Git & GitHub:**
```bash
git init && git add . && git commit -m "Task 04: hotel cancellation prediction app"
git branch -M main
git remote add origin https://github.com/hafizzohaibaslam/Devixo-AIML-Task-04-ML-Application.git
git push -u origin main
```

## Limitations
* Two Portuguese hotels, 2015 to 2017; patterns drift (Task 03 time-based check: F1 about 0.65 on future months), so retrain regularly.
* Some inputs (changes, requests, parking) can change after the booking is made.
* Class weights shift the probabilities; they rank risk well but are not calibrated chances.
* Country and agent are strong predictors and must not be used to treat guests unfairly.

## Future Improvements
Probability calibration and a cost-based threshold · SHAP explanations · monthly retraining with drift monitoring ·
FastAPI endpoint for the hotel's booking system · CI that runs `tests/test_app.py` on every push.

## Author
**Saba Ahmad**, AI/ML Intern, Devixo Solutions
