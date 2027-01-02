import re
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/raw/tickets.csv")

def clean_text(text):
    text = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
    return " ".join(text.split())

df["text"] = (df["subject"].fillna("") + " " + df["description"].fillna("")).apply(clean_text)
df = df[df["text"] != ""][["ticket_id", "text", "queue"]]   # skips your empty tickets

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["queue"])
out = ROOT / "data/processed"
out.mkdir(parents=True, exist_ok=True)
train_df.to_csv(out / "train.csv", index=False)
test_df.to_csv(out / "test.csv", index=False)
print("Training:", len(train_df), "Testing:", len(test_df))
