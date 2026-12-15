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

write_deltalake("data/bronze_pitches", df,mode="overwrite")

dt = DeltaTable("data/bronze_pitches")
dt.version()          # current version number
dt.to_pandas()        # read it back as a DataFrame


first_version=DeltaTable("data/bronze_pitches", version=0)
print(len(first_version.to_pandas()))
print(len(dt.to_pandas()))


