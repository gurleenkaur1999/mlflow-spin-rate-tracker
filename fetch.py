import requests
import time
import json


def fetch_json(url):
    wait=1
    for attempt in range(5):
        r=requests.get(url)
        if r.status_code==200:
            return r.json()
        elif r.status_code==429 or r.status_code>=500:
            time.sleep(wait)
            wait=wait*2
        else:
            raise Exception (f"{r.status_code}")
    raise Exception("gave up after 5 times")
    
if __name__ == "__main__":
    data = fetch_json("https://statsapi.mlb.com/api/v1/schedule?sportId=1&date=2023-04-01")
    print("Games:", data["totalGames"])
    with open("data/schedule_2023-04-01.json", "w") as f:      
      json.dump(data, f, indent=2)

