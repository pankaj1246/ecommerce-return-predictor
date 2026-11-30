# E-Commerce Product Return Prediction

A beginner-friendly Statistical Machine Learning project that compares Logistic
Regression, Decision Tree and Random Forest models and predicts the probability
of an order being returned within 30 days.

## Important dataset note

The project uses the public Kaggle [ReturnIQ Ecommerce Returns dataset](https://www.kaggle.com/datasets/abhaygupta619/returniq-ecommerce-returns)
(CC BY-SA 4.0). Its own documentation says the demo records were simulated
(seed 42) and its reviews use scripted text. The model is genuinely trained on
that downloaded dataset, but its results reflect the simulator's assumptions,
not observed retailer behavior. The dataset README is included in `data/`.

The workspace had no dataset when this project was created. The source archive
contains six related CSV tables; `reviews.csv` is included for completeness but
is never used as a model feature.

## Dataset and prediction target

The main tables used by the project are:

- `orders.csv`: order/customer IDs, order date, payment method, channel, state,
  shipping fee and customer tenure at order time.
- `order_items.csv`: product category, quantity, unit price, discount,
  catalog rating and line value.
- `returns.csv`: return date, reason and refund amount.

The prediction unit is an **order/basket**, because the source records return
events by `order_id`. A positive label means the order has a return event on or
after its order date and no later than 30 days afterwards. Orders are included
only when their full 30-day label window ends before the source's
`2026-09-30` observation cutoff. Post-order review fields, return details and
realized delivery duration are excluded from model inputs to prevent leakage.

This dataset does not contain customer age or prior-return history. The app
uses the provided customer tenure at checkout instead. Discount, price,
category, basket size, rating, payment method and other available checkout
information are based on the actual source columns rather than invented data.

## Project structure

```text
data/          Source CSVs and source documentation
models/        Saved best model and preprocessing pipeline
outputs/       EDA charts, statistics and evaluation results
notebooks/     Reserved for optional class exploration
app.py         Streamlit prediction app
train.py       Preprocessing, model comparison and model saving
main.py        Dataset understanding and exploratory analysis
requirements.txt
README.md
```

## Setup and run (Windows)

Open a terminal in this project folder. If the workspace virtual environment
is not already active, activate it first:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the requirements if needed, inspect the data and create the EDA files,
then train and compare the models:

```powershell
pip install -r requirements.txt
python main.py
python train.py
```

Start the app:

```powershell
python -m streamlit run app.py
```

The training script saves the best complete scikit-learn pipeline to
`models/best_model.joblib`, the metrics to `outputs/model_comparison.csv`, and
confusion-matrix and ROC charts to `outputs/`.

## How the ML workflow works

1. `main.py` reads and summarizes each source table, builds an order-level
   dataset, reports missing values and duplicates, calculates descriptive
   statistics, and saves six EDA charts.
2. The return target is built from `returns.csv` using the 30-day rule above.
   The return reason, refund amount, reviews and delivery duration are not
   predictors.
3. `train.py` reserves 20% of labeled orders for a stratified test set. The
   `ColumnTransformer` imputes missing numeric values, standardizes numeric
   features, imputes missing categories and one-hot encodes categories. It is
   fitted only on the training data inside each model pipeline.
4. The three classifiers are compared using accuracy, precision, recall,
   F1-score and ROC-AUC. The highest test-set ROC-AUC selects the saved model
   (F1-score breaks a tie), prioritizing ranking quality for the
   probability-prediction task.
5. The Streamlit app loads that same saved pipeline for `predict_proba`.
   Return-risk bands are Low below 25%, Medium from 25% to below 50%, and High
   at 50% or above.

## Viva notes and limitations

- One-hot encoding changes category text into numeric indicator columns.
- StandardScaler puts numeric inputs on comparable scales; its parameters are
  learned from training data only.
- Precision measures how many predicted returns were returns; recall measures
  how many actual returns were found. F1-score balances the two.
- The confusion matrix displays correct and incorrect keep/return predictions.
- A probability is the selected model's estimated probability on these
  simulated records; it is not a guarantee or a real retailer's return rate.
- The default 0.5 classification threshold can produce a modest return recall;
  the app displays the estimated probability separately from its descriptive
  risk band.
- The holdout is a stratified random 80/20 split. Performance is an educational
  comparison on this dataset, not a time-forward or real-world validation.
