import mlflow
import pandas as pd

model = mlflow.sklearn.load_model("models:/spin_rate_model@champion")

pitches = pd.DataFrame({
    "release_speed":     [95.0, 92.0, 97.5],
    "release_extension": [6.5,  6.0,  7.0],
    "p_throws_R":        [1.0,  0.0,  1.0],
})
spin_rates = model.predict(pitches)

print(spin_rates)