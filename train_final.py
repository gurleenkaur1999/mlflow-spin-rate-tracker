START_DATE = "2023-04-01"
END_DATE = "2023-04-15"
PITCH_TYPE = "FF"
RANDOM_STATE = 42


import pybaseball
import pandas as pd
from pybaseball import cache
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import mlflow
import mlflow.sklearn

cache.enable()


# Pull the first two weeks of the 2023 season from Statcast
df = pybaseball.statcast(start_dt=START_DATE, end_dt=END_DATE)

# Keep only four-seam fastballs
# (spin differs by pitch type, so one pitch type keeps the model consistent)
df = df[df['pitch_type'] == PITCH_TYPE]


# Select model columns
df = df[['release_speed', 'release_spin_rate', 'release_extension', 'p_throws']]


df=df.dropna()

X = pd.get_dummies(
    df[["release_speed", "release_extension", "p_throws"]],
    columns=["p_throws"],
    drop_first=True,
    dtype=float,
)

y=df['release_spin_rate']


print(X.shape, y.shape)
print(X.columns.tolist())

mlflow.set_tracking_uri("sqlite:///mlflow.db")


mlflow.set_experiment("spin_rate_model")

shared_params = {
    "features": list(X.columns),
    "target": "release_spin_rate",
    "n_features": len(X.columns),
    "start_date": START_DATE,
    "end_date": END_DATE,
    "pitch_type": PITCH_TYPE,
}


with mlflow.start_run():
    model = LinearRegression()
    model.fit(X,y)
    mlflow.log_params(shared_params)
    mlflow.log_param("model_type", "LinearRegression")
    mlflow.sklearn.log_model(model, name="linear_model",input_example=X.head(3),registered_model_name="spin_rate_model")
    mlflow.set_tag("role", "final_model")
