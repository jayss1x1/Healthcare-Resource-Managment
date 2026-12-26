# CarePlan — Healthcare Resource Intelligence

A machine-learning and predictive analytics prototype built with Python and Streamlit to analyze hospital resource trends, forecast future demand, and support resource-capacity planning.

The application combines historical analysis, forecasting model evaluation, and multi-resource planning in an interactive dashboard.

## Features

- **Operational Overview:** Monitor available beds, occupied beds, occupancy rates, and potential capacity risks.
- **Historical Analysis:** Explore patient admissions, bed occupancy, medicine usage, and equipment utilization.
- **Machine Learning Forecasting:** Compare Ridge Regression and Random Forest against a Seasonal Naive baseline.
- **Automatic Model Selection:** Select the ML model with the lowest average department MAE.
- **Bed Demand Forecasting:** Generate forecasts for 7, 14, and 30 days.
- **Resource Planning:** Estimate demand for beds, nurses, medicines, and medical equipment.
- **Interactive Visualizations:** Explore trends and forecasts through Plotly charts.
- **Dataset Explorer:** Upload CSV data, filter records, and download forecasts and filtered datasets.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Models | Ridge Regression, Random Forest |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Data Storage | CSV |

## Machine Learning Methodology

The project uses historical daily occupied-bed records to estimate future demand.

**Input features**
- Time index
- Weekday sine and cosine features
- Previous-day occupancy (`lag_1`)
- Previous-week occupancy (`lag_7`)
- Trailing seven-day average

**Models evaluated**
1. Ridge Regression
2. Random Forest
3. Seasonal Naive baseline

The models are evaluated using chronological walk-forward testing on the latest 30 observations. Performance is measured using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

The automatic selection option chooses between the two machine-learning models based on average department MAE. Seasonal Naive is retained as a reference baseline.

## Resource Forecasting

The application estimates demand across four resource categories:

| Resource | Forecasting approach |
|---|---|
| Hospital beds | Predicted occupied beds and target occupancy |
| Nurses | Predicted occupancy and configurable beds-per-nurse ratio |
| Medicines | Historical medicine consumption forecasting |
| Medical equipment | Historical equipment-use forecasting and target utilization |

The resource recommendations use configurable assumptions and are intended for demonstration purposes.

## Dataset

The included sample dataset contains:

- 2,920 daily department records
- Four departments: General Medicine, Orthopedics, Pediatrics, and Surgery
- Historical period: October 2024 – October 2026
- 11 columns covering admissions, beds, staffing, medicine usage, and equipment usage

**Note:** The included dataset is synthetically generated and does not contain real patient or hospital records.

## Project Structure

```text
Healthcare_Resource_Planning/
├── app.py
├── generate_data.py
├── requirements.txt
├── README.md
├── data/
│   └── healthcare_resources.csv
└── src/
    ├── __init__.py
    ├── analysis.py
    ├── data_loader.py
    ├── forecasting.py
    └── resource_forecasting.py
```

## Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/jayss1x1/Healthcare-Resource-Managment.git
cd Healthcare-Resource-Managment
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate it (Windows PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the application**

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Important Limitations

- The included dataset is synthetic; model performance does not establish real-world forecasting accuracy.
- Nurse recommendations use an illustrative beds-per-nurse assumption.
- Medicine and equipment planning do not account for all real procurement, expiry, maintenance, or operational constraints.
- The project is an educational decision-support prototype, not a clinically validated hospital management system.
- Its outputs should not be used for real patient-care or hospital allocation decisions.

## Future Improvements

- Evaluate models on real, anonymized operational datasets.
- Add more forecasting algorithms and department-level comparisons.
- Incorporate procurement lead times and medicine expiry.
- Improve staffing recommendations using shift-level information.
- Add model explainability and more detailed evaluation reports.

---

**Project:** CarePlan — Healthcare Resource Intelligence  
**Category:** Machine Learning / Predictive Analytics  
**Developer:** Jayakrishnan S  
**GitHub:** https://github.com/jayss1x1/Healthcare-Resource-Managment
