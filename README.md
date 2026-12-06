# Deploying a Scalable ML Pipeline with FastAPI — Census Income classifier

**Project GitHub repository:** https://github.com/jneal68/Deploying-a-Scalable-ML-Pipeline-with-FastAPI

This project trains a classification model on the public Census Bureau income data,
prints its performance on data slices, unit tests the model and the API, and serves the
model with FastAPI.

## Environment set up (pick one)

Working from a command line is recommended. On Windows, use WSL2 or Git Bash.

### Option 1 — pip

```
python3 -m venv fastapi
source fastapi/bin/activate      # Windows: fastapi\Scripts\activate
pip install -r requirements.txt
```

Confirm the interpreter is the one in the environment: `which python` should print a
path ending in `fastapi/bin/python`.

### Option 2 — conda

```
conda env create -f environment.yml
conda activate fastapi
```

## Running the pipeline

From the repository root:

```
python train_model.py
```

It loads `data/census.csv`, splits it 80/20, processes both splits through
`process_data`, trains the model, saves `model/model.pkl` and `model/encoder.pkl`,
prints overall precision/recall/F1 on the held-out set, and writes the metrics for
every categorical slice to `slice_output.txt`.

## Tests and linting

```
pytest test_ml.py -v
pytest test_api.py -v
flake8 . --count --max-complexity=10 --max-line-length=100 --statistics
```

`test_ml.py` covers data processing shapes and dtypes, inference mode parity, the model
type and its predictions, the metric function against hand-computed values, a pickle
save/load round trip, and the label helper. `test_api.py` covers the GET and POST
endpoints with the FastAPI test client, including a rejected body. Both suites and
`flake8` must pass clean; the GitHub Actions workflow in `.github/workflows/ci.yml` runs
exactly those commands on every push to `main`.

## Running the API locally

In one terminal:

```
uvicorn main:app --reload
```

In a second terminal:

```
python local_api.py
```

Expected output:

```
Status Code: 200
Result: Hello from the API!
Status Code: 200
Result: <=50K
```

`GET /` returns a greeting, `POST /data/` takes one census record and returns `>50K` or
`<=50K`. The interactive docs are at http://127.0.0.1:8000/docs.

## Screenshots

Captured proof lives in `screenshots/`:

* `continuous_integration.png` — the GitHub Actions run with all workflow steps green.
* `unit_test.png` — terminal output of `pytest` with every test passing.
* `local_api.png` — terminal output of `local_api.py` showing both status codes and
  results.

## Repository layout

```
data/census.csv                     training data
ml/data.py                          process_data and apply_label
ml/model.py                         train_model, inference, save/load, metrics, slice metrics
train_model.py                      end-to-end pipeline, writes slice_output.txt
main.py                             FastAPI app: GET / and POST /data/
local_api.py                        local GET and POST client
test_ml.py                          unit tests for data and model functions
test_api.py                         tests for the API endpoints
model_card.md                       model documentation
model/model.pkl, model/encoder.pkl  saved model and fitted encoder
slice_output.txt                    metrics per categorical slice
```

## Model documentation

See `model_card.md` for details, intended use, evaluation metrics, ethical
considerations, and caveats.
