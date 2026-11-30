from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
OUTPUTS_DIR = ROOT_DIR / "outputs"

st.set_page_config(
    page_title="E-Commerce Return Predictor",
    page_icon="📦",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #f3f8fb 0%, #fbfcfe 100%); }
    .block-container { max-width: 1180px; padding-top: 2rem; }
    [data-testid="stAppViewContainer"] .main h1,
    [data-testid="stAppViewContainer"] .main h2,
    [data-testid="stAppViewContainer"] .main h3,
    [data-testid="stAppViewContainer"] .main h4,
    [data-testid="stAppViewContainer"] .main p,
    [data-testid="stAppViewContainer"] .main label,
    [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"],
    [data-testid="stAppViewContainer"] .main [data-testid="stWidgetLabel"] {
        color: #111827 !important;
    }
    .hero {
        padding: 1.6rem 1.8rem; border-radius: 18px; color: white;
        background: linear-gradient(110deg, #16324f, #256d85);
        margin-bottom: 1.2rem;
    }
    .hero h1, .hero p { color: #ffffff !important; }
    .hero p { margin-bottom: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train.py` from the project folder first.")
    st.stop()

artifact = joblib.load(MODEL_PATH)

st.markdown(
    """
    <div class="hero">
      <h1>📦 E-Commerce Product Return Prediction</h1>
      <p>Estimate the chance that an order is returned within 30 days using a trained classifier.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info(
    "Dataset note: this Kaggle dataset is simulated. The score demonstrates a trained "
    "model workflow; it is not evidence of real-world retailer return behavior."
)

with st.expander("What information does this model use?", expanded=False):
    st.write(
        "Inputs are checkout-time order, basket, catalog and customer-tenure fields. "
        "Customer age and previous-return history are not supplied by this dataset. "
        "Actual delivery duration and reviews are known after checkout, so they are "
        "excluded to avoid leakage."
    )

st.subheader("Enter checkout details")
with st.form("prediction_form"):
    product_col, customer_col = st.columns(2)

    with product_col:
        st.markdown("#### Product and basket")
        category = st.selectbox("Most common product category", artifact["categories"])
        unit_price = st.number_input(
            "Average item price (INR)",
            min_value=0.0,
            max_value=100000.0,
            value=1000.0,
            step=100.0,
        )
        discount_pct = st.slider("Average discount (%)", 0.0, 100.0, 10.0, 1.0)
        rating = st.slider("Catalog product rating", 1.0, 5.0, 4.0, 0.1)
        item_count = st.number_input(
            "Number of items",
            min_value=1,
            max_value=100,
            value=1,
            step=1,
        )
        shipping_fee = st.number_input(
            "Shipping fee (INR)",
            min_value=0.0,
            max_value=10000.0,
            value=0.0,
            step=10.0,
        )

    with customer_col:
        st.markdown("#### Customer and checkout")
        payment_method = st.selectbox("Payment method", artifact["payment_methods"])
        channel = st.selectbox("Sales channel", artifact["channels"])
        state = st.selectbox("Customer state", artifact["states"])
        days_since_signup = st.number_input(
            "Customer tenure at checkout (days)",
            min_value=0,
            max_value=10000,
            value=180,
            step=30,
        )
        order_month = st.selectbox("Order month", artifact["months"])

    submitted = st.form_submit_button(
        "Predict return probability", type="primary", width="stretch"
    )

if submitted:
    basket_value = item_count * unit_price * (1 - discount_pct / 100)
    input_row = pd.DataFrame(
        [
            {
                "unit_price": unit_price,
                "discount_pct": discount_pct,
                "rating": rating,
                "item_count": item_count,
                "basket_value": basket_value,
                "shipping_fee": shipping_fee,
                "days_since_signup": days_since_signup,
                "category": category,
                "payment_method": payment_method,
                "channel": channel,
                "state": state,
                "order_month": order_month,
            }
        ],
        columns=artifact["feature_columns"],
    )
    return_probability = artifact["pipeline"].predict_proba(input_row)[0, 1]
    keep_probability = 1 - return_probability
    if return_probability < 0.25:
        risk = "Low"
    elif return_probability < 0.50:
        risk = "Medium"
    else:
        risk = "High"

    st.markdown("---")
    st.subheader("Prediction")
    return_col, keep_col, risk_col = st.columns(3)
    return_col.metric("Return probability", f"{return_probability:.1%}")
    keep_col.metric("Keep probability", f"{keep_probability:.1%}")
    risk_col.metric("Return risk", risk)
    st.progress(float(return_probability))

st.markdown("---")
st.subheader("Model performance")
performance_col, detail_col = st.columns([1, 1])
with performance_col:
    st.write(f"Selected model: **{artifact['model_name']}**")
    metrics = pd.DataFrame(
        [
            {
                metric: value
                for metric, value in artifact["metrics"].items()
            }
        ]
    )
    st.dataframe(
        metrics.style.format("{:.3f}"),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "The best model is selected by test-set ROC-AUC. Risk bands are descriptive: "
        "Low <25%, Medium 25–49.9%, High ≥50%."
    )
with detail_col:
    comparison_path = OUTPUTS_DIR / "model_comparison.csv"
    if comparison_path.exists():
        st.dataframe(
            pd.read_csv(comparison_path).style.format(
                {
                    "accuracy": "{:.3f}",
                    "precision": "{:.3f}",
                    "recall": "{:.3f}",
                    "f1_score": "{:.3f}",
                    "roc_auc": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

st.subheader("Dataset insights")
st.caption(
    f"{artifact['data_rows']:,} eligible orders · "
    f"{artifact['return_rate']:.1%} returned within 30 days · "
    f"observation cutoff {artifact['observation_cutoff']}"
)

visualization_columns = st.columns(2)
visualizations = [
    ("Return outcomes", "return_distribution.png"),
    ("Return rate by category", "returns_by_category.png"),
    ("Price analysis", "price_analysis.png"),
    ("Discount analysis", "discount_analysis.png"),
    ("Customer tenure", "customer_tenure_analysis.png"),
    ("Correlation heatmap", "correlation_heatmap.png"),
]
for index, (title, filename) in enumerate(visualizations):
    image_path = OUTPUTS_DIR / filename
    with visualization_columns[index % 2]:
        st.markdown(f"#### {title}")
        if image_path.exists():
            st.image(str(image_path), width="stretch")
        else:
            st.warning("Run `python main.py` to generate the dataset visualizations.")
