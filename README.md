# Healthcare Resource Planning System

A Streamlit-based **machine-learning and predictive analytics** prototype for exploring hospital resource trends and estimating future demand for beds, nurses, medicine usage, and medical equipment.

## What it includes

- Interactive operational overview with department capacity and forecast watchlist.
- Historical trend and utilization analysis in one consolidated workspace.
- Chronological walk-forward comparison of Ridge Regression, Random Forest, and a seasonal-naive baseline.
- Selectable Ridge / Random Forest forecasting, with an automatic option that selects the ML model with the lowest mean department MAE.
- Bed and four-resource demand estimates, configurable planning assumptions, CSV upload, and downloads.
- Interactive Plotly charts and a filtered dataset explorer.

## Machine-learning approach

The bed-demand models use time index, weekday sine/cosine, previous-day occupancy, previous-week occupancy, and a trailing seven-day mean. Evaluation uses the latest 30 observations in chronological order; models are refitted as the test window advances and each prediction uses only earlier actual observations. Models are compared with MAE and RMSE. The seasonal-naive reference predicts occupancy from seven days earlier and is a baseline, not an ML model.

The automatic model choice compares the average department MAE of Ridge Regression and Random Forest. The seasonal-naive score is shown for context and is not eligible for automatic selection.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Dataset format

Use one row per date and department. Download the CSV template from the app and keep its column names unchanged. The included sample dataset is synthetic. Uploaded records are validated for required columns, dates, and numeric values.

## Important limitations

- Included data is synthetic and results do not establish real-world hospital forecasting accuracy.
- The nurse, medicine-buffer, and equipment recommendations are illustrative arithmetic assumptions, not validated staffing or inventory policies.
- Patient acuity, shifts, medicine expiry, procurement lead time, equipment categories, and other real operational constraints are not modelled.
- This is an educational decision-support prototype, not a clinical system. Do not use its outputs to make patient-care or real hospital allocation decisions.

## Project structure

```text
Healthcare_Resource_Planning/
├── app.py
├── data/
│   └── healthcare_resources.csv
├── src/
│   ├── analysis.py
│   ├── data_loader.py
│   ├── forecasting.py
│   └── resource_forecasting.py
├── requirements.txt
└── README.md
```

### Performance note
Model evaluation uses chronological walk-forward testing: each model is fitted on the training period once, then evaluated sequentially while lag features are updated with previously observed values. Streamlit caches the evaluation result for the same dataset and department selection, avoiding repeated model training when dashboard controls change.
