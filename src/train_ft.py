import fasttext, mlflow, pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri("sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db")
mlflow.set_experiment("ticket-router-fde")

train_df = pd.read_csv(ROOT / "data/processed/train.csv")
test_df = pd.read_csv(ROOT / "data/processed/test.csv")

# FastText reads a text file where each line starts with its label
labels = {q.replace(" ", "_"): q for q in train_df["queue"]}
train_file = "/content/fasttext_train.txt"
with open(train_file, "w") as f:
    for q, t in zip(train_df["queue"], train_df["text"]):
        f.write(f"__label__{q.replace(' ', '_')} {t}\n")

params = {"lr": 0.5, "epoch": 50, "wordNgrams": 2, "dim": 50}

with mlflow.start_run(run_name="fasttext"):
    model = fasttext.train_supervised(train_file, thread=1, **params)
    found, _ = model.predict(test_df["text"].tolist())
    pred = [labels[x[0].replace("__label__", "")] for x in found]
    y = test_df["queue"]
    metrics = {"accuracy": accuracy_score(y, pred),
               "precision": precision_score(y, pred, average="weighted", zero_division=0),
               "recall": recall_score(y, pred, average="weighted", zero_division=0),
               "f1_score": f1_score(y, pred, average="weighted", zero_division=0)}
    mlflow.log_params({"algorithm": "FastText", "training_records": len(train_df),
                       "testing_records": len(test_df), **params})
    mlflow.log_metrics(metrics)
    (ROOT / "models").mkdir(exist_ok=True)
    model_path = str(ROOT / "models/ticket_router_fasttext.bin")
    model.save_model(model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(metrics)
    print(classification_report(y, pred))
