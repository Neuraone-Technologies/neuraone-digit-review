"""Rebuild the offline NeuraOne digit review study."""
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.request import build_opener, ProxyHandler
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"


def mock_labels(records):
    """Serve only the dataset labels over a temporary loopback endpoint."""
    class Api(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/labels":
                self.send_error(404)
                return
            payload = json.dumps(records).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Api) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval":0.05})
        thread.start()
        try:
            client = build_opener(ProxyHandler({}))
            with client.open(f"http://127.0.0.1:{server.server_port}/labels", timeout=10) as r:
                return json.load(r)
        finally:
            server.shutdown()
            thread.join()


def ingest():
    raw = ROOT / "raw"
    raw.mkdir(exist_ok=True)
    digits = load_digits()
    df = pd.DataFrame(digits.data.astype(int), columns=[f"p{i}" for i in range(64)])
    df.insert(0, "id", np.arange(len(df)))
    df.to_csv(raw / "pixels.csv", index=False)
    # The whitespace is an intentional mock-API formatting difference.
    records = [{"id":i, "label":f" {v} "} for i,v in enumerate(digits.target)]
    labels = mock_labels(records)
    (raw / "labels.json").write_text(json.dumps(labels), encoding="utf8")
    return clean(pd.read_csv(raw / "pixels.csv"), pd.read_json(raw / "labels.json", dtype=False))


def clean(pixels, labels):
    cols = [f"p{i}" for i in range(64)]
    labels = labels[["id","label"]].copy()
    labels["label"] = pd.to_numeric(labels["label"].astype(str).str.strip(), errors="raise")
    data = pixels[["id", *cols]].merge(labels, on="id", how="outer", validate="one_to_one")
    if data.empty or data.isna().any().any():
        raise ValueError("Incomplete sample or unmatched key")
    values = data[cols].to_numpy(dtype=float)
    if not np.isin(values, np.arange(17)).all() or not data.label.isin(range(10)).all():
        raise ValueError("Unexpected pixel or label")
    return data.astype(int).sort_values("id").reset_index(drop=True)


def model(data, cfg):
    features = [f"p{i}" for i in range(64)]
    train, test = train_test_split(data, test_size=cfg["test_fraction"],
                                   random_state=cfg["seed"], stratify=data.label)
    assert set(train.id).isdisjoint(test.id)
    x, y = train[features], train.label
    holdout, truth = test[features], test.label
    baseline = DummyClassifier(strategy="most_frequent").fit(x, y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(x, y)
    probs = clf.predict_proba(holdout)
    pred = clf.classes_[probs.argmax(axis=1)]
    result = pd.DataFrame({"id":test.id.to_numpy(),"actual":truth.to_numpy(),
                           "predicted":pred, "score":probs.max(axis=1)})
    stats = dict(train=len(train), test=len(test), baseline=accuracy_score(truth,baseline.predict(holdout)),
                 accuracy=accuracy_score(truth,pred), macro_f1=f1_score(truth,pred,average="macro"),
                 matrix=confusion_matrix(truth,pred,labels=range(10)).tolist(), **cfg)
    return result.sort_values("id"), stats


def analyze(predictions, cutoff):
    params = {"cutoff":cutoff}
    with sqlite3.connect(":memory:") as db:
        predictions.to_sql("predictions", db, index=False)
        queries = (ROOT / "queries.sql").read_text().strip().split(";")
        groups, digits, pairs = [pd.read_sql_query(q, db, params=params) for q in queries if q.strip()]
    errors = int((predictions.actual != predictions.predicted).sum())
    assert groups["items"].sum() == digits["items"].sum() == len(predictions)
    assert groups.errors.sum() == digits.errors.sum() == pairs.occurrences.sum() == errors
    by_digit = predictions.groupby("actual").size().sort_index()
    assert by_digit.to_dict() == digits.set_index("actual")["items"].to_dict()
    for name, frame in zip(["routes", "digits", "substitutions"],[groups,digits,pairs]):
        frame.to_csv(OUT / f"{name}.csv", index=False)
    return groups


def main():
    OUT.mkdir(exist_ok=True)
    cfg = json.loads((ROOT / "sample.json").read_text())
    if not 0 <= cfg["review_threshold"] <= 1:
        raise ValueError("Choose a threshold from 0 to 1")
    data = ingest()
    data.to_csv(OUT / "cleaned.csv",index=False)
    predictions, stats = model(data, cfg)
    predictions.to_csv(OUT / "predictions.csv",index=False)
    groups = analyze(predictions, cfg["review_threshold"])
    (OUT / "metrics.json").write_text(json.dumps(stats, indent=2))
    payload = dict(stats, rows=predictions.to_dict(orient="records"))
    template = (ROOT / "dashboard.template").read_text(encoding="utf8")
    html = template.replace("__DATA__",json.dumps(payload,allow_nan=False))
    (OUT / "NeuraOne-Digit-Review.html").write_text(html,encoding="utf8")
    print(f"Samples {len(data)} | train {stats['train']} | test {stats['test']}")
    print(f"Accuracy {stats['accuracy']:.2%} | majority {stats['baseline']:.2%} | macro F1 {stats['macro_f1']:.4f}")
    print(groups.to_string(index=False))


if __name__ == "__main__":
    main()
