import pandas as pd
import json

with open("data/schedule_2023-04-01.json", "r") as f:
    data= json.load(f)

print(data['totalGames'])

games= pd.json_normalize(data["dates"],record_path="games",meta=['date'],sep='_')

print("Rows:", len(games))
print(list(games.columns))

selected = games[['gamePk','date','status_detailedState','teams_away_team_id', 'teams_home_team_id','teams_away_score', 'teams_home_score', 'venue_id']]

game_fact = selected.rename(columns={
    'gamePk': 'game_id',
    'date': 'game_date',
    'status_detailedState': 'status',
    'teams_away_team_id': 'away_team_id',
    'teams_home_team_id': 'home_team_id',
    'teams_away_score': 'away_score',
    'teams_home_score': 'home_score',
})

print(game_fact.head())

away_table = games[['teams_away_team_id', 'teams_away_team_name']]

away_table = away_table.rename(columns={'teams_away_team_id':'team_id','teams_away_team_name':'team_name'})


home_table = games[['teams_home_team_id', 'teams_home_team_name']]

home_table = home_table.rename(columns={'teams_home_team_id':'team_id','teams_home_team_name':'team_name'})

concated = pd.concat([home_table,away_table])


teams = concated.drop_duplicates().reset_index(drop=True)

print(len(teams))
print(teams["team_id"].is_unique)
print(teams.head())


mod1=game_fact.merge(teams,left_on='away_team_id', right_on='team_id',how='left')
mod1=mod1.rename(columns={'team_name':'away_team_name'})
mod1=mod1.drop(columns=['team_id'])


mod2=mod1.merge(teams,left_on='home_team_id', right_on='team_id',how='left')
mod2=mod2.rename(columns={'team_name':'home_team_name'})
mod2=mod2.drop(columns=['team_id'])


print(mod2[['game_id','away_team_name', 'away_score', 'home_team_name', 'home_score']])
print(len(mod2))       # expect 15