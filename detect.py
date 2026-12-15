START_DATE = "2023-04-01"
END_DATE = "2023-04-15"
PITCH_TYPE = "FF"


import pybaseball
import pandas as pd
import mlflow
import mlflow.sklearn
from pybaseball import cache

cache.enable()

# Pull the first two weeks of the 2023 season from Statcast
df = pybaseball.statcast(start_dt=START_DATE, end_dt=END_DATE)

# Keep only four-seam fastballs
# (spin differs by pitch type, so one pitch type keeps the model consistent)
df = df[df['pitch_type'] == PITCH_TYPE]


# Select model columns
df = df[['release_speed', 'release_spin_rate', 'release_extension', 'pfx_z', 'p_throws', 'pitcher',"player_name"]]


df=df.dropna()

df= pd.get_dummies(
    df[["release_speed", "release_extension", "pfx_z", "p_throws","pitcher","player_name","release_spin_rate"]],
    columns=["p_throws"],
    drop_first=True,
    dtype=float,
)


model = mlflow.sklearn.load_model("models:/spin_rate_model@champion")
    
df['predicted_spin_rate']= model.predict(df[["release_speed", "release_extension","p_throws_R"]])

df['residuals']=df['release_spin_rate']-df['predicted_spin_rate']

std = df['residuals'].std()

df['z_score'] = df['residuals']/std

df['flagged'] = df['z_score']>3

print(std)

print(df['flagged'].sum())

print(df['flagged'].sum()/len(df)*100)


print(df[df['flagged']][['player_name','release_spin_rate','predicted_spin_rate','residuals','z_score']])


# Summarize per pitcher
summary = df.groupby('pitcher').agg(
    player_name  = ('player_name', 'first'),
    n_pitches    = ('z_score', 'count'),
    n_flagged    = ('flagged', 'sum'),
    avg_residual = ('residuals', 'mean'),
)

summary['flag_rate'] = summary['n_flagged'] / summary['n_pitches']

summary = summary[summary['n_pitches'] >= 25]

top10 = summary.sort_values('avg_residual', ascending=False).head(10)
print(top10)