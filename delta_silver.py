from deltalake import write_deltalake, DeltaTable
import pandas as pd

sl= DeltaTable("data/bronze_pitches").to_pandas()
sl[['game_pk','at_bat_number','pitch_number']]


sl = sl[sl['pitch_type']=='FF'][['game_pk','at_bat_number','pitch_number','release_spin_rate','release_speed','release_extension','p_throws','pitcher', 'player_name','game_date','pfx_z']]
sl =sl.dropna()
sl = sl.reset_index(drop=True)


check=sl.groupby(['game_pk', 'at_bat_number', 'pitch_number']).size().reset_index(name='row_count')
print(check[check['row_count']>1])                                  # duplicate keys (expect none)


write_deltalake("data/silver_pitches",sl,mode="overwrite",schema_mode="overwrite")

silver =DeltaTable("data/silver_pitches").to_pandas()
silver.columns

corrections=silver.head(3).copy()                                 
corrections['release_spin_rate']=corrections['release_spin_rate']+100
row_to_copy=corrections.iloc[[0,1]].copy()
row_to_copy['pitch_number']=[98,99]                                 
merged=pd.concat([corrections,row_to_copy])
print(len(merged))

dt=DeltaTable("data/silver_pitches")
rows_before = len(dt.to_pandas())                                  
dt.merge(source=merged,
         predicate="t.game_pk = s.game_pk AND t.at_bat_number = s.at_bat_number AND t.pitch_number = s.pitch_number",
         source_alias="s",
         target_alias="t").when_matched_update_all().when_not_matched_insert_all().execute()
           


# The MERGE above is a demonstration (3 edited spins + 2 synthetic pitches).
# Restore the clean silver data as a new version; the demo stays visible in the history (time travel).
write_deltalake("data/silver_pitches", sl, mode="overwrite")
print("Silver restored:", len(DeltaTable("data/silver_pitches").to_pandas()), "rows")
