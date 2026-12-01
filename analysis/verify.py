"""Reproduce holdout metrics and charts for FIFA player ratings."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CHARTS = ROOT / "charts"
SKILLS = ["Finishing", "HeadingAccuracy", "ShortPassing", "BallControl",
          "Acceleration", "SprintSpeed", "Reactions", "Stamina", "Strength",
          "Vision", "Composure", "Marking", "StandingTackle", "GKDiving",
          "GKHandling", "GKReflexes"]


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(CHARTS / filename, metadata={"Date": None})
    plt.close(fig)


def main():
    raw = pd.read_csv(ROOT / "football.csv")
    data = raw.dropna(subset=["ID", "Overall"]).copy()
    if data["ID"].duplicated().any():
        raise ValueError("Expected one row per player ID.")
    # Use same-snapshot skills. Exclude Potential and position ratings,
    # which are related game scores, plus wage, value and identifiers.
    features = ["Age", *SKILLS, "Position"]
    x, y = data[features], data["Overall"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.30, random_state=42
    )
    # Fit imputation, scaling and position encoding only on training rows.
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         ["Age", *SKILLS]),
        ("position", OneHotEncoder(handle_unknown="ignore"), ["Position"]),
    ])
    models = {
        "Training mean": DummyRegressor(strategy="mean"),
        "Ridge regression": make_pipeline(preprocess, Ridge(alpha=1.0)),
    }
    print(f"Players: {len(raw):,}; training: {len(y_train):,}; holdout: {len(y_test):,}")
    errors = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        errors[name] = mean_absolute_error(y_test, predicted)
        print(f"{name}: MAE={errors[name]:.3f}; R²={r2_score(y_test, predicted):.4f}")

    CHARTS.mkdir(exist_ok=True)
    plt.rcParams["svg.hashsalt"] = "fifa-overall-analysis"
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    ax.hist(y, bins=range(int(y.min()), int(y.max()) + 2), color="#28647e")
    ax.set(title="Published overall ratings in the FIFA dataset",
           xlabel="Overall rating (points)", ylabel="Players")
    print(f"Ratings: min={y.min()}, median={y.median():.0f}, max={y.max()}")
    save(fig, "rating-distribution.svg")

    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    bars = ax.barh(list(errors), list(errors.values()), color=["#778a98", "#28647e"])
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set(title="Rating prediction error on the same holdout",
           xlabel="Mean absolute error (rating points)", xlim=(0, max(errors.values()) * 1.18))
    save(fig, "holdout-error.svg")

    fig, ax = plt.subplots(figsize=(7.5, 4))
    # Hexagonal bins show where predictions cluster without overplotting players.
    density = ax.hexbin(y_test, predicted, gridsize=20, mincnt=1, cmap="Blues")
    lower = min(y_test.min(), predicted.min())
    upper = max(y_test.max(), predicted.max())
    ax.plot([lower, upper], [lower, upper], "--", color="#9e5137", label="Exact prediction")
    ax.set(title="Ridge predictions against published ratings",
           xlabel="Published overall rating", ylabel="Predicted overall rating")
    ax.legend(frameon=False)
    fig.colorbar(density, ax=ax, label="Players per bin")
    save(fig, "actual-vs-predicted.svg")


if __name__ == "__main__":
    main()
