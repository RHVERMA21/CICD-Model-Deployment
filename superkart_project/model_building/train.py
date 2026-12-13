# for data manipulation
import pandas as pd
import numpy as np
# for data preprocessing and pipeline creation
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
# for model training, tuning, and evaluation
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (root_mean_squared_error, mean_absolute_error,
                             r2_score, mean_absolute_percentage_error)
# for model serialization
import joblib
# for experiment tracking
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("superkart-sales-forecast-training")

# Xtrain/Xtest/ytrain/ytest are downloaded from the previous job's artifact
Xtrain = pd.read_csv("Xtrain.csv")
Xtest  = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest  = pd.read_csv("ytest.csv").squeeze()

# Define numeric and categorical features
numeric_features = [
    "Product_Weight", "Product_Allocated_Area",
    "Product_MRP", "Store_Establishment_Year",
]
categorical_features = [
    "Product_Sugar_Content", "Product_Type", "Store_Size",
    "Store_Location_City_Type", "Store_Type",
]

# Preprocessor: scale numeric features, one-hot encode categorical features
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features)
)

# Define base XGBoost Regressor
xgb_model = xgb.XGBRegressor(random_state=42, n_jobs=-1)

# Small grid so the pipeline runs fast on GitHub Actions.
# Widen this if you want a more thorough hyperparameter search.
param_grid = {
    "xgbregressor__n_estimators": [100, 200],
    "xgbregressor__max_depth": [3, 5],
    "xgbregressor__learning_rate": [0.05, 0.1],
    "xgbregressor__subsample": [0.8, 1.0],
}

# Pipeline: preprocessing + model
model_pipeline = make_pipeline(preprocessor, xgb_model)

with mlflow.start_run():
    # Hyperparameter tuning with 5-fold cross validation
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, n_jobs=-1,
                               scoring="neg_root_mean_squared_error")
    grid_search.fit(Xtrain, ytrain)

    # Log every parameter combination and its cross-validated score as a nested run
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        param_set = results["params"][i]
        mean_score = results["mean_test_score"][i]
        std_score = results["std_test_score"][i]

        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_cv_rmse", -mean_score)
            mlflow.log_metric("std_cv_rmse", std_score)

    # Log best parameters separately in the main (parent) run
    mlflow.log_params(grid_search.best_params_)

    # Best model
    best_model = grid_search.best_estimator_
    print("Best params:", grid_search.best_params_)

    # Predictions
    y_pred_train = best_model.predict(Xtrain)
    y_pred_test = best_model.predict(Xtest)

    # Metrics for the best model on train and test sets
    metrics = {
        "train_RMSE": root_mean_squared_error(ytrain, y_pred_train),
        "test_RMSE": root_mean_squared_error(ytest, y_pred_test),
        "train_MAE": mean_absolute_error(ytrain, y_pred_train),
        "test_MAE": mean_absolute_error(ytest, y_pred_test),
        "train_R2": r2_score(ytrain, y_pred_train),
        "test_R2": r2_score(ytest, y_pred_test),
        "train_MAPE": mean_absolute_percentage_error(ytrain, y_pred_train),
        "test_MAPE": mean_absolute_percentage_error(ytest, y_pred_test),
    }
    mlflow.log_metrics(metrics)
    print(pd.Series(metrics).round(4).to_string())

    # Save next to app.py so the Streamlit app can load it directly, and log
    # it as an MLflow artifact for traceability
    model_path = "superkart_project/deployment/best_superkart_sales_model_v1.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"Model saved to {model_path}")
