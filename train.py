import argparse
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts"
MODEL = OUTPUT / "model.joblib"
DATA_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
NUMERIC = ["G1", "G2", "studytime", "failures"]
CATEGORICAL = ["schoolsup", "famsup", "paid"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "G3"


def read_math_csv(archive):
    for name in archive.namelist():
        if Path(name).name == "student-mat.csv":
            return archive.read(name)
    for name in archive.namelist():
        if Path(name).name == "student.zip":
            with ZipFile(BytesIO(archive.read(name))) as nested:
                return read_math_csv(nested)
    raise ValueError("The UCI archive does not contain student-mat.csv.")


def load_data(path=None):
    if path is not None:
        return pd.read_csv(path, sep=None, engine="python")
    local = ROOT / "data" / "student-mat.csv"
    if local.is_file():
        return pd.read_csv(local, sep=None, engine="python")

    with urlopen(DATA_URL, timeout=30) as response:
        with ZipFile(BytesIO(response.read())) as archive:
            csv_bytes = read_math_csv(archive)
    return pd.read_csv(BytesIO(csv_bytes), sep=";")


def save_eda(data, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    axes[0, 0].hist(data[TARGET], bins=range(22), align="left")
    axes[0, 0].set(xlabel="Final grade", ylabel="Students")
    axes[0, 1].scatter(data["G2"], data[TARGET], alpha=0.35)
    axes[0, 1].set(xlabel="Second-period grade", ylabel="Final grade")
    for axis, column, label in [
        (axes[1, 0], "studytime", "Weekly study-time category"),
        (axes[1, 1], "failures", "Previous class failures (coded)"),
    ]:
        means = data.groupby(column)[TARGET].mean()
        axis.bar(means.index, means.values)
        axis.set(xlabel=label, ylabel="Mean final grade", ylim=(0, 20))
        axis.set_xticks(means.index)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def train(path=None, *, save=True):
    data = load_data(path)[FEATURES + [TARGET]]
    if data.isna().any().any():
        raise ValueError("The selected dataset columns contain missing values.")
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=42
    )
    preprocess = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=1
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            objective="reg:squarederror", random_state=42, n_jobs=1,
        ),
    }
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    pipelines = {}
    rows = []
    for name, estimator in estimators.items():
        pipeline = make_pipeline(clone(preprocess), estimator)
        pipelines[name] = pipeline
        scores = cross_validate(pipeline, X_train, y_train, cv=folds, scoring=scoring, error_score="raise")
        rows.append({
            "model": name,
            "cv_mae": float(-scores["test_mae"].mean()),
            "cv_rmse": float(-scores["test_rmse"].mean()),
            "cv_r2": float(scores["test_r2"].mean()),
        })
    comparison = pd.DataFrame(rows).sort_values("cv_rmse", ignore_index=True)
    winner = comparison.loc[0, "model"]
    model = pipelines[winner].fit(X_train, y_train)
    predicted = model.predict(X_test)
    report = {
        "best_model": winner,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_metrics": {
            "mae": float(mean_absolute_error(y_test, predicted)),
            "rmse": float(root_mean_squared_error(y_test, predicted)),
            "r2": float(r2_score(y_test, predicted)),
        },
    }
    bundle = {"pipeline": model, "report": report, "sample": X_train.head(10)}
    if save:
        OUTPUT.mkdir(exist_ok=True)
        save_eda(data, OUTPUT / "eda.png")
        comparison.to_csv(OUTPUT / "comparison.csv", index=False)
        (OUTPUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        joblib.dump(bundle, MODEL)
        print(comparison.to_string(index=False, float_format=lambda score: f"{score:.3f}"))
        print(json.dumps(report, indent=2))
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate student grade regressors.")
    parser.add_argument("--data", type=Path, help="Path to a local student-mat.csv file.")
    train(parser.parse_args().data)
