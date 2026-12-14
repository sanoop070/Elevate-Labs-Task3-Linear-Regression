import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_and_save_data(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load California Housing dataset and persist raw CSV snapshot."""
    data_dir.mkdir(parents=True, exist_ok=True)
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    raw_path = data_dir / "california_housing_raw.csv"
    df.to_csv(raw_path, index=False)
    logger.info("Loaded dataset shape %s (nulls=%d) -> %s", df.shape, df.isnull().sum().sum(), raw_path)
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]
    return X, y


def evaluate_predictions(y_true: pd.Series, y_pred) -> dict[str, float]:
    """Compute MAE, MSE, and R2 score."""
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "MSE": round(float(mean_squared_error(y_true, y_pred)), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def run_regression_pipeline(test_size: float, random_state: int) -> None:
    data_dir = Path("data")
    reports_dir = Path("reports")
    plots_dir = Path("plots")
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_and_save_data(data_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info("Train/Test split complete: train=%d, test=%d", len(X_train), len(X_test))

    # 1. Simple Linear Regression (MedInc -> MedHouseVal)
    simple_model = LinearRegression()
    simple_model.fit(X_train[["MedInc"]], y_train)
    y_pred_simple = simple_model.predict(X_test[["MedInc"]])
    simple_metrics = evaluate_predictions(y_test, y_pred_simple)
    simple_slope = round(float(simple_model.coef_[0]), 4)
    simple_intercept = round(float(simple_model.intercept_), 4)
    logger.info(
        "Simple LR (MedInc) | Intercept=%.4f, Slope=%.4f | MAE=%.4f, MSE=%.4f, R2=%.4f",
        simple_intercept, simple_slope, simple_metrics["MAE"], simple_metrics["MSE"], simple_metrics["R2"],
    )

    # 2. Multiple Linear Regression (Leakage-free StandardScaler fit on train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    multi_model = LinearRegression()
    multi_model.fit(X_train_scaled, y_train)
    y_pred_multi = multi_model.predict(X_test_scaled)
    multi_metrics = evaluate_predictions(y_test, y_pred_multi)
    multi_intercept = round(float(multi_model.intercept_), 4)
    logger.info(
        "Multiple LR (All 8 features) | Intercept=%.4f | MAE=%.4f, MSE=%.4f, R2=%.4f",
        multi_intercept, multi_metrics["MAE"], multi_metrics["MSE"], multi_metrics["R2"],
    )

    # Save metrics summary
    metrics_df = pd.DataFrame([
        {"Model": "Simple Linear Regression (MedInc)", "Intercept": simple_intercept, **simple_metrics},
        {"Model": "Multiple Linear Regression (All 8 Features)", "Intercept": multi_intercept, **multi_metrics},
    ])
    metrics_path = reports_dir / "model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Save standardized & raw-scale multiple regression coefficients
    coef_df = pd.DataFrame({
        "Feature": X.columns,
        "Standardized_Coef": [round(float(c), 4) for c in multi_model.coef_],
        "Raw_Scale_Coef": [round(float(c / s), 4) for c, s in zip(multi_model.coef_, scaler.scale_)],
    }).sort_values(by="Standardized_Coef", key=abs, ascending=False)
    coef_path = reports_dir / "coefficients.csv"
    coef_df.to_csv(coef_path, index=False)
    logger.info("Saved metrics & coefficients -> %s, %s", metrics_path, coef_path)

    # Plot 1: Simple Linear Regression Line
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(X_test["MedInc"], y_test, alpha=0.25, s=14, color="#2b5c8f", label="Test Observations")
    x_line = pd.DataFrame({"MedInc": [X_test["MedInc"].min(), X_test["MedInc"].max()]})
    ax.plot(
        x_line["MedInc"],
        simple_model.predict(x_line),
        color="#d9534f",
        linewidth=2.5,
        label=f"Fit: y = {simple_slope}x + {simple_intercept} (R² = {simple_metrics['R2']})",
    )
    ax.set_title("Simple Linear Regression: Median Income vs. House Value", fontsize=13, fontweight="bold")
    ax.set_xlabel("Median Income (MedInc, $10k units)")
    ax.set_ylabel("Median House Value ($100k units)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    simple_plot_path = plots_dir / "simple_regression_fit.png"
    plt.savefig(simple_plot_path, dpi=150)
    plt.close()

    # Plot 2: Multiple Regression Diagnostics (Actual vs Predicted, Residuals, Coefficients)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel A: Actual vs Predicted
    axes[0].scatter(y_test, y_pred_multi, alpha=0.25, s=12, color="#2b5c8f")
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", linewidth=2, label="Ideal Fit (y = x)")
    axes[0].set_title(f"Actual vs. Predicted (R² = {multi_metrics['R2']})", fontweight="bold")
    axes[0].set_xlabel("Actual Median House Value ($100k)")
    axes[0].set_ylabel("Predicted Median House Value ($100k)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Panel B: Residuals vs Predicted
    residuals = y_test - y_pred_multi
    axes[1].scatter(y_pred_multi, residuals, alpha=0.25, s=12, color="#4a90e2")
    axes[1].axhline(0, color="#d9534f", linestyle="--", linewidth=1.8)
    axes[1].set_title("Residual Plot (Homoscedasticity Check)", fontweight="bold")
    axes[1].set_xlabel("Predicted Value ($100k)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].grid(alpha=0.25)

    # Panel C: Standardized Feature Coefficients
    sorted_coef = coef_df.sort_values(by="Standardized_Coef", ascending=True)
    colors = ["#d9534f" if v < 0 else "#2b5c8f" for v in sorted_coef["Standardized_Coef"]]
    axes[2].barh(sorted_coef["Feature"], sorted_coef["Standardized_Coef"], color=colors)
    axes[2].axvline(0, color="black", linewidth=0.9)
    axes[2].set_title("Standardized Feature Coefficients", fontweight="bold")
    axes[2].set_xlabel("Coefficient Magnitude (per 1 SD change)")
    axes[2].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    multi_plot_path = plots_dir / "multiple_regression_diagnostics.png"
    plt.savefig(multi_plot_path, dpi=150)
    plt.close()
    logger.info("Saved regression plots -> %s, %s", simple_plot_path, multi_plot_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 3: Simple & Multiple Linear Regression pipeline.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction.")
    parser.add_argument("--random-state", type=int, default=42, help="Reproducibility seed.")
    args = parser.parse_args()
    run_regression_pipeline(args.test_size, args.random_state)