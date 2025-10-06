## Quick context

This repository is a small AWS SageMaker training + deployment demo for a mobile price-range classifier.
Key files:
- `research.ipynb` — orchestration notebook: prepares CSVs, uploads to S3, launches training, and deploys an endpoint.
- `script.py` — SageMaker training entry point (train/test data reader, model training, and model export via `joblib.dump`).
- `train-V-1.csv` / `test-V-1.csv` — dataset splits used by the training job.
- `mob_price_classification_train.csv` — original raw dataset used to create splits.
- `requirements.txt` — Python dependencies for local runs.

## Big-picture architecture & data flow

1. Notebook (`research.ipynb`) prepares data and writes `train-V-1.csv` / `test-V-1.csv` to disk.
2. Notebook uploads those CSVs to S3 via `sagemaker.Session().upload_data(...)` under `sk_prefix`.
3. Notebook uses `sagemaker.sklearn.estimator.SKLearn` with `entry_point="script.py"` to start a training job.
4. `script.py` trains a `RandomForestClassifier`, saves `model.joblib` to `SM_MODEL_DIR`.
5. After training the notebook creates an `SKLearnModel(model_data=artifact, entry_point='script.py')` and calls `model.deploy(...)` to create an endpoint. Inference is done by calling `predictor.predict(...)` with a list-of-lists payload.

Why structure this way: the `script.py` is both the training entry point and the inference entry point (SageMaker SKLearn model convention). Column-order consistency is important: the code determines label = last column (features.pop(-1)).

## Developer workflows (concrete commands)

- Install deps locally (Windows PowerShell):

  python -m pip install -r requirements.txt

- Run the training script locally (simulate SageMaker channels): place `train-V-1.csv` and `test-V-1.csv` in a folder and run:

  python .\script.py --train . --test . --model-dir .\model_artifacts --n_estimators 100 --random_state 0

  (The script reads `--train/--test` folders and default `--train-file`/`--test-file` names.)

- From the notebook the common invocation to infer is:

  predictor.predict(testX[features][:2].values.tolist())

  Ensure `features` preserves the same column ordering used during training; `testX[features].values.tolist()` is the expected shape.

- AWS requirements: valid AWS credentials in environment or configured profile, and the IAM role used in `research.ipynb` must exist and be correct. The notebook currently hard-codes a role ARN — update to your own role before running in your account.

- Endpoint cleanup: the notebook uses `sm_boto3.delete_endpoint(EndpointName=endpoint_name)`; ALWAYS delete endpoints you don't need to avoid charges.

## Project-specific conventions & gotchas

- Column ordering: both `script.py` and `research.ipynb` infer the label as the last column with `label = features.pop(-1)`. Never reorder columns without updating both training and inference code.

- Data filenames: the notebook writes `train-V-1.csv` / `test-V-1.csv` and uploads those exact names to S3. Changing the file naming requires updating the notebook and the training args.

- Model artifact name: `model.joblib` is the artifact name expected by the code. `script.py` writes `model.joblib` inside `--model-dir`.

- Predictor payload shape: the deployed SKLearn predictor expects a JSON list-of-lists (rows × features). The notebook uses Pandas `.values.tolist()` to create that payload.

## Integration points & external dependencies

- SageMaker Python SDK (`sagemaker`), `boto3`, `scikit-learn`, `joblib`, `pandas` — see `requirements.txt` for exact pinned packages.
- S3: data and model artifacts are stored in the S3 bucket referenced by `bucket` in the notebook (variable `bucket = "mobsagemaker231"`). Update this if you use a different bucket.
- IAM: the notebook contains a hard-coded role ARN. Replace with a parameter or a short-lived role appropriate for your account.

## Concrete code patterns to follow or watch for

- Training/inference entry point: `script.py` uses `argparse` with `--train`, `--test`, `--model-dir`, `--train-file`, `--test-file`. Any modification to arg names must keep parity with how SageMaker invokes entry points.

- Logging/prints: the script uses frequent `print()` statements (used by SageMaker for logs). Prefer adding similar prints when you add new steps so logs remain informative.

- Model-serving contract: `model_fn(model_dir)` should load and return the trained model object. (Note: current `script.py` loads via `joblib.load(...)` but does not return the loaded object — fix this when editing inference behavior.)

## When you touch code, quickly verify these checks

- Column shape: check `X_train.shape[1] == len(features)` before training.
- Local run: run `python .\script.py --train . --test . --model-dir .` and confirm `model.joblib` is created.
- Notebook-smoke: in `research.ipynb`, after `predictor` is created, run `testX[features][0:2]` and then `predictor.predict(...)` to validate payload shape.

## Suggested first edits for contributors (low-risk)

- Fix `model_fn` in `script.py` to `return clf` after loading so SageMaker model-serving can call it.
- Parameterize the IAM role ARN and S3 bucket in `research.ipynb` to avoid hard-coded account values.

If any part of this is unclear or you'd like me to add repository-specific examples (for example, a small local test harness or a corrected `model_fn` patch), say which part to expand and I will update the file.
