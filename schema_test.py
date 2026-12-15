START_DATE = "2023-04-01"
END_DATE = "2023-04-15"
PITCH_TYPE = "FF"

import pybaseball
import pandas as pd
from pybaseball import cache
from deltalake import write_deltalake, DeltaTable

cache.enable()

# Pull the first two weeks of the 2023 season from Statcast
df = pybaseball.statcast(start_dt=START_DATE, end_dt=END_DATE)


sample = df.head(5).copy()
sample["release_spin_rate"] = "lots of spin"

write_deltalake("data/bronze_pitches",sample,mode="append")


