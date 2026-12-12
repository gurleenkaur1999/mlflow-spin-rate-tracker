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
groups = df['pitcher']got 

splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(X, y, groups=groups))
xtrain, xtest = X.iloc[train_idx], X.iloc[test_idx]
ytrain, ytest = y.iloc[train_idx], y.iloc[test_idx]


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

with mlflow.start_run():
    model = LinearRegression()
    model.fit(xtrain, ytrain)
    preds = model.predict(xtest)
    mae = mean_absolute_error(ytest, preds)
    r2 = r2_score(ytest, preds)
    # Log parameters, metric and model
    mlflow.log_params(shared_params)
    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)
    mlflow.sklearn.log_model(model, name="linear_model")
    mlflow.set_tag("role", "baseline_model")


with mlflow.start_run():
    model = DummyRegressor(strategy="mean")
    model.fit(xtrain, ytrain)
    preds = model.predict(xtest)
    mae = mean_absolute_error(ytest, preds)
    r2 = r2_score(ytest, preds)
    # Log parameters, metric and model
    mlflow.log_params(shared_params)
    mlflow.log_param("model_type", "DummyRegressor")
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)
    mlflow.sklearn.log_model(model, name="dummy_model")
    mlflow.set_tag("role", "no_skill_floor")

    