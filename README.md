# E-Commerce Return Predictor

An end-to-end machine learning project that estimates whether an e-commerce
order will be returned within 30 days. It includes dataset preparation,
exploratory analysis, model comparison, evaluation charts, and an interactive
Streamlit web application.

> **Dataset notice:** The bundled ReturnIQ records are simulated demo data.
> The project demonstrates a complete prediction workflow, but its results
> do not represent measured behavior from a real retailer.

## Features

- Builds an order-level dataset from customers, orders, products, order lines,
  returns, and reviews.
- Applies a strict 30-day observation cutoff to exclude orders whose outcomes
  are not yet fully observable.
- Uses only checkout-time basket and customer-tenure fields for prediction.
- Compares Logistic Regression, Decision Tree, and Random Forest classifiers.
- Selects the best model using held-out test ROC-AUC.
- Generates EDA, confusion-matrix, and ROC-curve visualizations.
- Provides interactive return-risk predictions through Streamlit.

## Project Structure

```text
.
|-- app.py                 # Streamlit prediction interface
|-- main.py                # Data preparation and exploratory analysis
|-- train.py               # Model training and evaluation
|-- requirements.txt       # Python dependencies
|-- data/
|   |-- README.md          # Dataset schema and labeling guidance
|   |-- customers.csv
|   |-- products.csv
|   |-- orders.csv
|   |-- order_items.csv
|   |-- returns.csv
|   `-- reviews.csv
|-- models/
|   `-- best_model.joblib  # Saved selected pipeline
`-- outputs/
    |-- model_comparison.csv
    |-- statistical_summary.csv
    |-- confusion_matrices.png
    |-- roc_curves.png
    `-- EDA charts
```

## Prediction Inputs

The app accepts checkout-time information only:

- Average item price
- Average basket discount
- Catalog product rating
- Number of items
- Basket value
- Shipping fee
- Customer tenure at checkout
- Product category
- Payment method
- Sales channel
- Customer state
- Order month

Delivery duration, reviews, refund amount, return reason, and realized return
information are excluded because they are unavailable at checkout or would leak
the label into the model.

## Data and Target

The demo cohort contains 49,000 source orders dated from October 2024 through
September 2026. An order is eligible for the 30-day task only when its order
date plus 30 days is strictly before the September 30, 2026 observation cutoff.

The target, `returned_within_30_days`, is 1 when a valid return event occurs
between the order date and the order's 30-day deadline, inclusive. The order
level is produced by aggregating order lines and joining the resulting basket
features to the eligible orders.

See [data/README.md](data/README.md) for full table descriptions and joins.

## Setup

### Prerequisites

- Windows, macOS, or Linux
- Python 3.10 or newer

### 1. Create and activate a virtual environment

From the project directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, allow scripts for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

### Generate the prepared-data analysis

```powershell
python main.py
```

This prints source-table and prepared-data summaries, writes
`outputs/statistical_summary.csv`, and generates the EDA PNG charts.

### Train and compare models

```powershell
python train.py
```

The training script:

1. Creates the order-level modeling dataset.
2. Splits data into 80% training and 20% test sets using stratification.
3. Fits preprocessing pipelines for numeric and categorical features.
4. Trains Logistic Regression, Decision Tree, and Random Forest models.
5. Writes `outputs/model_comparison.csv`.
6. Saves confusion matrices and ROC curves in `outputs/`.
7. Saves the best pipeline in `models/best_model.joblib`.

Missing values and categorical encoding are handled inside each fitted pipeline.
The model with the highest test-set ROC-AUC is selected.

### Start the Streamlit app

```powershell
streamlit run app.py
```

Train the model first if `models/best_model.joblib` is missing:

```powershell
python train.py
streamlit run app.py
```

Open the local URL printed by Streamlit. Enter checkout details and submit the
form to see the estimated return probability and risk band.

Risk bands shown in the app are descriptive:

- Low: below 25%
- Medium: 25% to below 50%
- High: 50% or above

## Model Evaluation

The saved model comparison is at
[outputs/model_comparison.csv](outputs/model_comparison.csv). Models are
compared on accuracy, precision, recall, F1 score, and ROC-AUC.

In the bundled results, Logistic Regression has the highest test ROC-AUC and
is saved as the selected model.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7795 | 0.5288 | 0.1019 | 0.1709 | 0.7066 |
| Random Forest | 0.7759 | 0.4907 | 0.1280 | 0.2031 | 0.6955 |
| Decision Tree | 0.6759 | 0.2858 | 0.3024 | 0.2939 | 0.5428 |

## Regenerating Results

Run both commands after changing the data preparation or model code:

```powershell
python main.py
python train.py
```

The Streamlit app reads the newly generated model and comparison output.
