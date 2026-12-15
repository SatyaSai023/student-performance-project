import argparse
from importlib.metadata import version

import joblib

from train import MODEL


def main():
    parser = argparse.ArgumentParser(description="Register the trained model in Snowflake.")
    parser.add_argument("--connection", required=True, help="Named Snowflake connection.")
    parser.add_argument("--version", required=True, help="Unique model version, such as V1.")
    args = parser.parse_args()

    if not MODEL.is_file():
        parser.error("Run python train.py before registering the model.")

    from snowflake.ml.registry import Registry
    from snowflake.snowpark import Session

    bundle = joblib.load(MODEL)
    report = bundle["report"]
    dependencies = [f"{name}=={version(name)}" for name in ("scikit-learn", "pandas")]
    if report["best_model"] == "XGBoost Regressor":
        dependencies.append(f"xgboost=={version('xgboost')}")

    session = Session.builder.config("connection_name", args.connection).create()
    try:
        registry = Registry(session=session)
        registered = registry.log_model(
            bundle["pipeline"],
            model_name="STUDENT_GRADE_PREDICTOR",
            version_name=args.version,
            sample_input_data=bundle["sample"],
            metrics=report["test_metrics"],
            conda_dependencies=dependencies,
            comment=f"UCI mathematics final grade predictor using {report['best_model']}.",
        )
        print(registered)
    finally:
        session.close()


if __name__ == "__main__":
    main()
