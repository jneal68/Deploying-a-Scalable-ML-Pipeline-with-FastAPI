"""Send one GET and one POST to the API running on localhost:8000 and print the
status code plus the response body for each.

Start the API in another terminal first:

    uvicorn main:app --reload
"""
import json

import requests

URL = "http://127.0.0.1:8000"

# GET the welcome message from the root path
r = requests.get(URL)

print(f"Status Code: {r.status_code}")
print(f"Result: {json.loads(r.text)['message']}")


data = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

# POST the sample record to the inference path
r = requests.post(f"{URL}/data/", json=data)

print(f"Status Code: {r.status_code}")
print(f"Result: {json.loads(r.text)['result']}")
