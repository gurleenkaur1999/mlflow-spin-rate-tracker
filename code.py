START_DATE = "2023-04-01"
END_DATE = "2023-04-15"
PITCH_TYPE = "FF"
TEST_SIZE = 0.2
RANDOM_STATE = 42

import pybaseball
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import mlflow
import mlflow.sklearn
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor


# Pull the first two weeks of the 2023 season from Statcast
df = pybaseball.statcast(start_dt=START_DATE, end_dt=END_DATE)

# Keep only four-seam fastballs
# (spin differs by pitch type, so one pitch type keeps the model consistent)
df = df[df['pitch_type'] == PITCH_TYPE]


# Select model columns
df = df[['release_speed', 'release_spin_rate', 'release_extension', 'pfx_z', 'p_throws', 'pitcher']]


df=df.dropna()

X = pd.get_dummies(
    df[["release_speed", "release_extension", "pfx_z", "p_throws"]],
    columns=["p_throws"],
    drop_first=True,
    dtype=float,
)
y = df['release_spin_rate']
groups = df['pitcher']

splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(X, y, groups=groups))
xtrain, xtest = X.iloc[train_idx], X.iloc[test_idx]
ytrain, ytest = y.iloc[train_idx], y.iloc[test_idx]

xtrain_random, xtest_random, ytrain_random, ytest_random = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


# Baseline model, tracked in MLflow
mlflow.set_experiment("spin_rate_model")

shared_params = {
    "split_method": "GroupShuffleSplit",
    "test_size": TEST_SIZE,
    "random_state": RANDOM_STATE,
    "features": list(X.columns),
    "target": "release_spin_rate",
    "n_train_samples": len(xtrain),
    "n_test_samples": len(xtest),
    "n_features": len(X.columns),
    "start_date": START_DATE,
    "end_date": END_DATE,
    "pitch_type": PITCH_TYPE,
}
shared_params_random = {
    "split_method": "random",
    "test_size": TEST_SIZE,
    "random_state": RANDOM_STATE,
    "features": list(X.columns),
    "target": "release_spin_rate",
    "n_train_samples": len(xtrain_random),
    "n_test_samples": len(xtest_random),
    "n_features": len(X.columns),
    "start_date": START_DATE,
    "end_date": END_DATE,
    "pitch_type": PITCH_TYPE,
}
rf_params = {"n_estimators": 100, "max_depth": None}
rf_shallow_params = {"n_estimators": 100, "max_depth": 8}

with mlflow.start_run():
    model = LinearRegression()
    model.fit(xtrain, ytrain)
    pred_train = model.predict(xtrain)
    pred_test = model.predict(xtest)
    train_mae = mean_absolute_error(ytrain, pred_train)
    test_mae = mean_absolute_error(ytest, pred_test)
    r2 = r2_score(ytest, pred_test)
    # Log parameters, metric and model
    mlflow.log_params(shared_params)
    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_metric("train_mae", train_mae)
    mlflow.log_metric("test_mae", test_mae)
    mlflow.log_metric("test_r2", r2)
    mlflow.sklearn.log_model(model, name="linear_model")
    mlflow.set_tag("role", "baseline_model")


with mlflow.start_run():
    model = DummyRegressor(strategy="mean")
    model.fit(xtrain, ytrain)
    pred_train = model.predict(xtrain)
    pred_test = model.predict(xtest)
    train_mae = mean_absolute_error(ytrain, pred_train)
    test_mae = mean_absolute_error(ytest, pred_test)
    r2 = r2_score(ytest, pred_test)
    # Log parameters, metric and model
    mlflow.log_params(shared_params)
    mlflow.log_param("model_type", "DummyRegressor")
    mlflow.log_metric("train_mae", train_mae)
    mlflow.log_metric("test_mae", test_mae)
    mlflow.log_metric("test_r2", r2)
    mlflow.sklearn.log_model(model, name="dummy_model")
    mlflow.set_tag("role", "no_skill_floor")

with mlflow.start_run():
    model = RandomForestRegressor(**rf_params, random_state=RANDOM_STATE)
    model.fit(xtrain, ytrain)
    pred_train = model.predict(xtrain)
    pred_test = model.predict(xtest)
    r2 = r2_score(ytest, pred_test)
    train_mae = mean_absolute_error(ytrain, pred_train)
    test_mae = mean_absolute_error(ytest, pred_test)
    # Log parameters, metric and model
    mlflow.log_params(shared_params)
    mlflow.log_metric("train_mae", train_mae)
    mlflow.log_metric("test_mae", test_mae)
    mlflow.log_metric("test_r2", r2)
    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_params(rf_params)
    mlflow.sklearn.log_model(model, name="random_forest_model", skops_trusted_types=["sklearn.tree._tree.Tree"])
    mlflow.set_tag("role", "candidate_model")

with mlflow.start_run():
    model = RandomForestRegressor(**rf_shallow_params, random_state=RANDOM_STATE)
    model.fit(xtrain, ytrain)
    pred_train = model.predict(xtrain)
    pred_test = model.predict(xtest)
    r2 = r2_score(ytest, pred_test)
    train_mae = mean_absolute_error(ytrain, pred_train)
    test_mae = mean_absolute_error(ytest, pred_test)
    # Log parameters, metric and model
    mlflow.log_params(shared_params)
    mlflow.log_metric("train_mae", train_mae)
    mlflow.log_metric("test_mae", test_mae)
    mlflow.log_metric("test_r2", r2)
    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_params(rf_shallow_params)
    mlflow.sklearn.log_model(model, name="random_forest_depth8", skops_trusted_types=["sklearn.tree._tree.Tree"])
    mlflow.set_tag("role", "candidate_model")

with mlflow.start_run():
    model = RandomForestRegressor(**rf_shallow_params, random_state=RANDOM_STATE)
    model.fit(xtrain_random, ytrain_random)
    pred_train = model.predict(xtrain_random)
    pred_test = model.predict(xtest_random)
    r2 = r2_score(ytest_random, pred_test)
    train_mae = mean_absolute_error(ytrain_random, pred_train)
    test_mae = mean_absolute_error(ytest_random, pred_test)
    # Log parameters, metric and model
    mlflow.log_params(shared_params_random)
    mlflow.log_metric("train_mae", train_mae)
    mlflow.log_metric("test_mae", test_mae)
    mlflow.log_metric("test_r2", r2)
    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_params(rf_shallow_params)
    mlflow.sklearn.log_model(model, name="random_forest_depth8_random", skops_trusted_types=["sklearn.tree._tree.Tree"])
    mlflow.set_tag("role", "leakage_test")


    