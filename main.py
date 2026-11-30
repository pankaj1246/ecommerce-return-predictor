from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
OBSERVATION_CUTOFF = pd.Timestamp("2026-09-30")
TARGET_COLUMN = "returned_within_30_days"

NUMERIC_FEATURES = [
    "unit_price",
    "discount_pct",
    "rating",
    "item_count",
    "basket_value",
    "shipping_fee",
    "days_since_signup",
]
CATEGORICAL_FEATURES = [
    "category",
    "payment_method",
    "channel",
    "state",
    "order_month",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def most_common_value(values):
    """Return the most common non-missing value in a group."""
    common_values = values.dropna().mode()
    if common_values.empty:
        return float("nan")
    return common_values.iloc[0]


def prepare_order_data():
    """Join checkout-time order and basket data to a 30-day return label."""
    orders = pd.read_csv(DATA_DIR / "orders.csv")
    items = pd.read_csv(DATA_DIR / "order_items.csv")
    returns = pd.read_csv(DATA_DIR / "returns.csv")

    orders = orders.drop_duplicates(subset="order_id").copy()
    items = items.drop_duplicates().copy()
    returns = returns.drop_duplicates().copy()

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    returns["return_date"] = pd.to_datetime(returns["return_date"], errors="coerce")

    basket_summary = items.groupby("order_id").agg(
        unit_price=("unit_price", "mean"),
        discount_pct=("discount_pct", "mean"),
        rating=("rating", "mean"),
        item_count=("quantity", "sum"),
        basket_value=("line_value", "sum"),
    )
    basket_summary["category"] = items.groupby("order_id")["category"].agg(
        most_common_value
    )

    # Keep only orders whose complete 30-day outcome window is observable.
    eligible_orders = orders.loc[
        orders["order_date"].notna()
        & (orders["order_date"] + pd.Timedelta(days=30) < OBSERVATION_CUTOFF)
    ].copy()

    return_events = returns.merge(
        orders[["order_id", "order_date"]], on="order_id", how="inner"
    )
    valid_return_events = return_events.loc[
        return_events["return_date"].between(
            return_events["order_date"],
            return_events["order_date"] + pd.Timedelta(days=30),
        )
    ]
    returned_order_ids = set(valid_return_events["order_id"])
    eligible_orders[TARGET_COLUMN] = (
        eligible_orders["order_id"].isin(returned_order_ids).astype(int)
    )

    data = eligible_orders.merge(basket_summary, on="order_id", how="left")
    data["order_month"] = data["order_date"].dt.month.astype("Int64").astype("string")
    data["order_month"] = data["order_month"].str.zfill(2)

    return data


def make_eda_plots(data):
    """Save simple charts used by the report and Streamlit app."""
    OUTPUTS_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")

    counts = data[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.barplot(
        x=["Kept", "Returned within 30 days"],
        y=counts.values,
        hue=["Kept", "Returned within 30 days"],
        legend=False,
        palette=["#44a08d", "#ef8354"],
        ax=axis,
    )
    axis.set(title="Orders by 30-day return outcome", xlabel="", ylabel="Orders")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "return_distribution.png", dpi=150)
    plt.close(figure)

    category_rates = data.groupby("category", dropna=False)[TARGET_COLUMN].mean()
    category_rates = category_rates.sort_values(ascending=False).reset_index()
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=category_rates,
        x=TARGET_COLUMN,
        y="category",
        hue="category",
        legend=False,
        palette="crest",
        ax=axis,
    )
    axis.set(
        title="30-day return rate by most common basket category",
        xlabel="Return rate",
        ylabel="Category",
        xlim=(0, 1),
    )
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "returns_by_category.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4))
    sns.histplot(
        data=data,
        x="unit_price",
        hue=TARGET_COLUMN,
        bins=35,
        stat="density",
        common_norm=False,
        element="step",
        ax=axis,
    )
    axis.set(title="Average item price by return outcome", xlabel="Price (INR)")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "price_analysis.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=data, x=TARGET_COLUMN, y="discount_pct", ax=axis)
    axis.set(
        title="Checkout discount by return outcome",
        xlabel="Returned within 30 days (0 = no, 1 = yes)",
        ylabel="Discount (%)",
    )
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "discount_analysis.png", dpi=150)
    plt.close(figure)

    tenure_data = data.copy()
    tenure_data["tenure_group"] = pd.cut(
        tenure_data["days_since_signup"],
        bins=[-1, 30, 180, 365, 730, float("inf")],
        labels=["0-30", "31-180", "181-365", "366-730", "Over 730"],
    )
    tenure_rates = tenure_data.groupby(
        "tenure_group", observed=False
    )[TARGET_COLUMN].mean()
    figure, axis = plt.subplots(figsize=(8, 4))
    tenure_rates.plot(kind="bar", color="#5887a8", ax=axis)
    axis.set(
        title="Return rate by customer tenure at checkout",
        xlabel="Days since customer signup",
        ylabel="Return rate",
    )
    axis.tick_params(axis="x", rotation=0)
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "customer_tenure_analysis.png", dpi=150)
    plt.close(figure)

    numeric_data = data[NUMERIC_FEATURES + [TARGET_COLUMN]].apply(
        pd.to_numeric, errors="coerce"
    )
    figure, axis = plt.subplots(figsize=(9, 6))
    sns.heatmap(
        numeric_data.corr(),
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        ax=axis,
    )
    axis.set_title("Correlation heatmap (checkout-time numeric features)")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(figure)


def print_source_overview():
    """Show the raw tables' dimensions, columns, missing values and examples."""
    for file_path in sorted(DATA_DIR.glob("*.csv")):
        table = pd.read_csv(file_path)
        print(f"\n{file_path.name}: {table.shape[0]} rows x {table.shape[1]} columns")
        print("Columns:", ", ".join(table.columns))
        print("Missing values:", int(table.isna().sum().sum()))
        print("Duplicate rows:", int(table.duplicated().sum()))
        print(table.head(3).to_string(index=False))


def main():
    OUTPUTS_DIR.mkdir(exist_ok=True)
    print("Source tables")
    print_source_overview()

    data = prepare_order_data()
    print("\nPrepared order-level data")
    print("Rows and columns:", data.shape)
    print("Numerical model features:", NUMERIC_FEATURES)
    print("Categorical model features:", CATEGORICAL_FEATURES)
    print("Target:", TARGET_COLUMN)
    print("Missing values by prepared column:\n", data.isna().sum().to_string())
    print("Duplicate prepared orders:", int(data["order_id"].duplicated().sum()))
    print("\nFirst five prepared rows:")
    print(data[FEATURE_COLUMNS + [TARGET_COLUMN]].head().to_string(index=False))

    numeric_data = data[NUMERIC_FEATURES + [TARGET_COLUMN]].apply(
        pd.to_numeric, errors="coerce"
    )
    statistics = pd.DataFrame(
        {
            "mean": numeric_data.mean(),
            "median": numeric_data.median(),
            "mode": numeric_data.mode().iloc[0],
            "variance": numeric_data.var(),
            "standard_deviation": numeric_data.std(),
        }
    )
    print("\nNumerical statistics:")
    print(statistics.round(2).to_string())
    statistics.to_csv(OUTPUTS_DIR / "statistical_summary.csv")

    print("\nReturn outcome counts:")
    print(data[TARGET_COLUMN].value_counts().rename(index={0: "Kept", 1: "Returned"}))
    print(f"\nOverall eligible-order return rate: {data[TARGET_COLUMN].mean():.1%}")
    make_eda_plots(data)
    print(f"\nSaved EDA charts and statistics in: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
