from deltalake import write_deltalake, DeltaTable
import pandas as pd
import mlflow.sklearn

gl= DeltaTable("data/silver_pitches").to_pandas()


gl = pd.get_dummies(
    gl[["pitcher", "game_date", "player_name", "release_spin_rate",
        "release_speed", "release_extension", "p_throws"]],
    columns=["p_throws"],
    drop_first=True,
    dtype=float,
)


mlflow.set_tracking_uri("sqlite:///mlflow.db")

model = mlflow.sklearn.load_model("models:/spin_rate_model@champion")
gl['predictions']=model.predict(gl[["release_speed", "release_extension", "p_throws_R"]])

gl['residuals'] = gl['release_spin_rate']-gl['predictions']

std = gl['residuals'].std()

gl['z_score'] = gl['residuals']/std

gl['flagged'] = gl['z_score']>3

summary=gl.groupby(["pitcher","player_name","game_date"]).agg(n_pitches=('z_score','count'),avg_spin=('release_spin_rate','mean'),avg_residual=('residuals','mean'),n_flagged=('flagged','sum')).reset_index()


write_deltalake("data/gold_pitcher_daily",summary,mode='overwrite',schema_mode="overwrite")

gold=DeltaTable("data/gold_pitcher_daily").to_pandas()

print(len(gold))
print(gold.head())


