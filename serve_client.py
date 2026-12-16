import requests
URL = "http://127.0.0.1:5001/invocations"

good = {
    "dataframe_records": [
        {"release_speed": 95.0, "release_extension": 6.5, "p_throws_R": 1.0}
    ]
}

r = requests.post(URL, json=good)

print(r.status_code)
print(r.json())

good1 = {
    "dataframe_records": [
        {"speed": 95.0, "release_extension": 6.5, "p_throws_R": 1.0}
    ]
}

r1 = requests.post(URL, json=good1)

print(r1.status_code)
print(r1.json())
