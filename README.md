# 📈 Microgcc Sales Forecasting System

A machine learning-powered sales forecasting system that automatically selects the best-performing model for each region and serves predictions via a REST API. Built with Python, FastAPI, and multiple ML/time-series algorithms.

---

## 🚀 Features

- **Multi-model comparison** — trains and evaluates XGBoost, SARIMA, Prophet, and LSTM (proxy) for every state/region
- **Auto model selection** — picks the winner based on lowest MAE on held-out test data
- **REST API** — serves 8-week forecasts per state via FastAPI endpoints
- **Data preprocessing pipeline** — cleans raw Excel data and engineers lag/rolling features automatically
- **Persistent model registry** — saves all trained models with `joblib` for fast API inference

---

## 🗂️ Project Structure

```
Forecasting-System/
│
├── app.py            # FastAPI server — serves forecast predictions
├── train.py          # Model training & selection pipeline
├── preprocess.py     # Data cleaning & feature engineering
├── data.xlsx         # Raw sales data (by state/region)
├── requirements.txt  # Python dependencies
├── models/           # Auto-created after training; stores final_models.pkl
└── README.md
```

---

## 🤖 Models Used

| Model | Library | Notes |
|---|---|---|
| XGBoost | `xgboost` | Uses lag + rolling features |
| SARIMA | `statsmodels` | Seasonal ARIMA (1,1,1)(1,1,1,7) |
| Prophet | `prophet` | Weekly seasonality enabled |
| LSTM (proxy) | `sklearn` | Linear Regression used for demo speed |

For each state, all four models are trained and evaluated. The one with the **lowest MAE** on the last 8 weeks of data is saved to the registry.

---

## ⚙️ Setup & Installation

**1. Clone the repo**
```bash
git clone https://github.com/bushraraeen/Forecasting-System.git
cd Forecasting-System
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## 🏋️ Training the Models

Run this first — it reads `data.xlsx`, trains all models per state, and saves the best ones.

```bash
python train.py
```

Output example:
```
Comparing 4 models for Punjab...
Winner for Punjab: xgboost (MAE: 42.17)
Comparing 4 models for Sindh...
Winner for Sindh: sarima (MAE: 38.90)
SUCCESS: All mandatory models compared and saved.
```

This creates a `models/final_models.pkl` file used by the API.

---

## 🌐 Running the API

```bash
python app.py
```

The API starts at `http://127.0.0.1:8000`

**Interactive docs:** `http://127.0.0.1:8000/docs`

---

## 📡 API Endpoints

### `GET /`
Health check.
```json
{
  "status": "API is online",
  "instructions": "Go to /docs to test predictions"
}
```

### `GET /predict/{state_name}`
Returns an 8-week sales forecast for the given state.

**Example:**
```
GET /predict/Punjab
```

**Response:**
```json
{
  "state": "Punjab",
  "algorithm_used": "xgboost",
  "forecast_next_8_weeks": [412.0, 389.5, 430.1, 401.3, 445.6, 398.2, 421.0, 409.8]
}
```

Returns `404` if the state name is not found in the trained registry.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **FastAPI** — REST API framework
- **XGBoost** — gradient boosting regression
- **Statsmodels** — SARIMA time-series model
- **Prophet** (Meta) — time-series forecasting with seasonality
- **Scikit-learn** — preprocessing, metrics, LSTM proxy
- **Pandas / NumPy** — data manipulation
- **Joblib** — model serialization
- **Uvicorn** — ASGI server

---

## 📋 Requirements

Install all dependencies via:
```bash
pip install -r requirements.txt
```

Key packages: `fastapi`, `uvicorn`, `xgboost`, `prophet`, `statsmodels`, `scikit-learn`, `pandas`, `joblib`, `openpyxl`

---

## 👩‍💻 Author

**Bushra Raeen**
[GitHub](https://github.com/bushraraeen)
