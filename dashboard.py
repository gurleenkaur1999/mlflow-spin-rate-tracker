import streamlit as st
from deltalake import  DeltaTable

@st.cache_data

def load_gold():
    return DeltaTable("data/gold_pitcher_daily").to_pandas()

gold=load_gold()

st.title("Spin Rate Monitor")

st.caption(f"The data ranges from {min(gold['game_date'])} and {max(gold['game_date'])}. Statistical patterns, not evidence of rule-breaking.")

col1,col2,col3=st.columns(3)

col1.metric("pitchers", gold['pitcher'].nunique())
col2.metric("pitches", gold['n_pitches'].sum())
col3.metric("flagged",gold['n_flagged'].sum())

min_pitches = st.slider("Minimum pitches", 0, 100, 25)

g=gold.copy()
g['residual_total']=g['n_pitches']*g['avg_residual']

per_pitcher= g.groupby(["pitcher","player_name"]).agg(n_pitches=("n_pitches","sum"),n_flagged=("n_flagged","sum"),residual_total=("residual_total","sum")).reset_index()

per_pitcher["avg_residual"] = per_pitcher["residual_total"] / per_pitcher["n_pitches"]


per_pitcher=per_pitcher[per_pitcher['n_pitches']>=min_pitches]

top10=per_pitcher.sort_values("avg_residual",ascending=False).head(10)

st.subheader("Most unusual spin")
st.dataframe(top10[["player_name", "n_pitches", "n_flagged", "avg_residual"]])


st.subheader("One pitcher, day by day")

name=st.selectbox("pick a pitcher",top10['player_name'])

filtered=gold[gold['player_name']==name]

st.line_chart(filtered,x="game_date",y="avg_residual")


st.dataframe(filtered[["game_date", "n_pitches", "avg_residual", "n_flagged"]], hide_index=True)