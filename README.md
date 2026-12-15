# Student Academic Performance Prediction Using Machine Learning and Snowflake

Predict the final mathematics grade (G3, out of 20) after the second grading period. The project uses the 395 mathematics records in the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student-performance) (Paulo Cortez and Alice Silva, 2008). The dataset is also [available on Kaggle](https://www.kaggle.com/datasets/uciml/student-alcohol-consumption).

## Run locally

Use Python 3.11.

```powershell
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

Training automatically downloads the official UCI archive. For an offline run, extract `student-mat.csv` and put it under `data/`, or pass its path with `python train.py --data path/to/student-mat.csv`.

## Method and results

The input features are G1, G2, study time, previous class failures, extra educational support, family support, and paid classes. The app assumes these inputs are available at prediction time. The training script uses an 80/20 split and compares Linear Regression, Decision Tree, Random Forest, and XGBoost using five-fold cross-validation on the training set. The pipeline encodes categorical features within each fold. The model with the lowest mean validation RMSE is fitted on the training set and evaluated once on the held-out set. Cross-validation and test metrics use raw predictions. The app clips displayed grades to the valid range.

| Generated file | Contents |
|---|---|
| artifacts/comparison.csv | Validation MAE, RMSE and R² for every model |
| artifacts/results.json | Winning model and held-out MAE, RMSE and R² |
| artifacts/eda.png | Final-grade distribution and comparisons with G2, study time and past failures |
| artifacts/model.joblib | Fitted preprocessing and regression pipeline |

## Snowflake Model Registry

Install `snowflake-ml-python` in the training environment. Configure a named Snowflake connection with a default database and schema and a role that can create models in that schema. Register the trained pipeline and evaluation metrics using a unique version.

```powershell
python -m pip install snowflake-ml-python
python register_snowflake.py --connection student_project --version V1
```

[Snowflake Model Registry documentation](https://docs.snowflake.com/en/developer-guide/snowflake-ml/model-registry/overview)

## Streamlit deployment

Push the project to GitHub and select `app.py` as the entry point in Streamlit Community Cloud. Select Python 3.11 if offered. The app trains once per server process when a saved model is absent. It uses `data/student-mat.csv` when present and downloads the dataset otherwise. Use the resulting app URL in the assignment sheet.

## Assignment sheet

| Field | Entry |
|---|---|
| Student Name | [Your name] |
| Roll Number | [Your roll number] |
| Selected ML Problem Type | Regression |
| Dataset Name | UCI Student Performance Dataset (Mathematics) |
| Dataset Source | UCI Machine Learning Repository / Kaggle |
| Dataset Link | [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student-performance) |
| ML Model/s Used | Linear Regression, Decision Tree Regressor, Random Forest Regressor, XGBoost Regressor |
| Best Performing ML Model Name | Copy best_model from artifacts/results.json |
| GitHub Link | [Your published repository URL] |
| Deployed App (Project) Link | [Your deployed Streamlit URL] |
| LinkedIn Post Link | [Your published project post URL] |
