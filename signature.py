import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")

loaded=mlflow.pyfunc.load_model("models:/spin_rate_model@champion")


pitches = pd.DataFrame({
    "release_speed":     [95.0, 92.0, 97.5],
    "release_extension": [6.5,  6.0,  7.0],
    "p_throws_R":        [1.0,  0.0,  1.0],
})

print(loaded.predict(pitches))


pitches1 = pd.DataFrame({
    "speed":     [95.0, 92.0, 97.5],
    "release_extension": [6.5,  6.0,  7.0],
    "p_throws_R":        [1.0,  0.0,  1.0],
})

print(loaded.predict(pitches1))
