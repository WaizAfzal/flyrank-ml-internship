"""Evaluate a future decline label with only information available at the cutoff."""
import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
IDS = ["client_id", "content_id"]
STARTER_FEATURES = ["impressions_prev_30d", "clicks_prev_30d", "sessions_prev_30d"]
DAILY_FEATURES = ["early_impressions", "recent_impressions"]


def held_out(client):
    # Stable across runs, input row order, and pandas versions.
    digest = hashlib.sha256(("flyrank-v1:" + str(client)).encode()).digest()
    return int.from_bytes(digest[:8], "big") % 5 == 0


def starter(path):
    outcome = "impressions_last_30d"
    columns = IDS + STARTER_FEATURES + [outcome]
    df = pd.read_csv(path, usecols=columns, dtype={col: str for col in IDS})
    if df[columns].isna().any().any() or df.duplicated(IDS).any():
        raise ValueError("Missing values or duplicate client/page keys in starter input")
    counts = df[STARTER_FEATURES + [outcome]]
    if not np.isfinite(counts).all().all() or (counts < 0).any().any():
        raise ValueError("Counts must be finite and nonnegative")
    df = df[df.impressions_prev_30d > 0].copy()
    df["decline"] = df[outcome] * 5 < df.impressions_prev_30d * 4
    return df.drop(columns=outcome).sort_values(IDS).reset_index(drop=True)


def daily(path, cutoff):
    """Project a local daily-grain parquet file/glob onto equal 90-day windows."""
    if '://' in str(path):
        raise ValueError("Provide an authorized local Parquet path or glob")
    with duckdb.connect() as con:
        con.read_parquet(str(path)).create_view("facts")
        con.execute("""
            CREATE TEMP TABLE panel AS
            SELECT client_hash_id AS client_id, content_hash_id AS content_id,
                   CAST(report_date AS DATE) AS day, gsc_impressions AS impressions
            FROM facts WHERE CAST(report_date AS DATE) BETWEEN ? AND ?
        """, [cutoff - timedelta(days=89), cutoff + timedelta(days=90)])
        invalid = con.execute("""
            SELECT COUNT(*) FROM (
                SELECT client_id, content_id, day FROM panel GROUP BY ALL
                HAVING client_id IS NULL OR content_id IS NULL OR COUNT(*) <> 1
                    OR COUNT(impressions) <> 1 OR MIN(impressions) < 0
                    OR NOT isfinite(MIN(impressions))
            )
        """).fetchone()[0]
        if invalid:
            raise ValueError("Invalid client/page/day grain or impression counts")
        stats = con.execute("""
            SELECT client_id, content_id,
              COUNT(*) FILTER (WHERE day <= $cut) AS history_days,
              SUM(impressions) FILTER (WHERE day <= $mid) AS early_impressions,
              SUM(impressions) FILTER (WHERE day > $mid AND day <= $cut) AS recent_impressions,
              COUNT(*) FILTER (WHERE day > $cut) AS observed_future_days,
              SUM(impressions) FILTER (WHERE day > $cut) AS future_impressions
            FROM panel GROUP BY ALL ORDER BY client_id, content_id
        """, {"cut": cutoff, "mid": cutoff - timedelta(days=45)}).df()
    history = stats.early_impressions + stats.recent_impressions
    eligible = stats[(stats.history_days == 90) & (history > 0)].copy()
    complete = eligible[eligible.observed_future_days == 90].copy()
    complete["decline"] = complete.future_impressions * 5 < (
        complete.early_impressions + complete.recent_impressions) * 4
    return complete[IDS + DAILY_FEATURES + ["decline"]], eligible


def score(y, pred):
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                confusion_matrix=confusion_matrix(y, pred, labels=[False, True]).tolist())


def evaluate(train, test, features):
    if set(train.client_id) & set(test.client_id):
        raise ValueError("Train/test clients overlap")
    if test.empty or train.decline.nunique() != 2:
        raise ValueError("Need a populated holdout and both labels in training")
    if train.duplicated(IDS).any() or test.duplicated(IDS).any():
        raise ValueError("Each client/page key must be unique within each split")
    forest = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    baseline = DummyClassifier(strategy="most_frequent")
    result = {"features": features}
    for name, frame in [("train", train), ("test", test)]:
        result[name] = dict(rows=len(frame), clients=int(frame.client_id.nunique()),
                            positive=int(frame.decline.sum()), prevalence=float(frame.decline.mean()))
    for name, model in [("baseline", baseline), ("forest", forest)]:
        model.fit(train[features], train.decline)
        result[name] = score(test.decline, model.predict(test[features]))
    ranked = test[IDS].copy()
    ranked["decline_score"] = forest.predict_proba(test[features])[:, 1]
    ranked["requires_review"] = ranked.decline_score >= 0.5
    return result, ranked.sort_values(["decline_score"] + IDS, ascending=[False, True, True])


def run_starter(path=ROOT / "data/raw/content_refresh_anonymized.csv"):
    frame = starter(path)
    holdout = frame.client_id.map(held_out)
    result, ranked = evaluate(frame[~holdout], frame[holdout], STARTER_FEATURES)
    result["dataset"] = "starter: single pair of adjacent 30-day windows"
    return result, ranked


def run_daily(path, train_cutoff, test_cutoff):
    if train_cutoff + timedelta(days=90) > test_cutoff:
        raise ValueError("Training outcomes must have matured by the test cutoff")
    train, eligible_train = daily(path, train_cutoff)
    test, eligible_test = daily(path, test_cutoff)
    train = train[~train.client_id.map(held_out).astype(bool)]
    test = test[test.client_id.map(held_out).astype(bool)]
    result, ranked = evaluate(train, test, DAILY_FEATURES)
    result.update(dataset="daily panel: 90-day forecast", train_cutoff=str(train_cutoff),
                  test_cutoff=str(test_cutoff))
    for name, eligible, use_holdout in [("train", eligible_train, False), ("test", eligible_test, True)]:
        count = int((eligible.client_id.map(held_out) == use_holdout).sum())
        result[name]["eligible_at_cutoff"] = count
        result[name]["incomplete_future"] = count - result[name]["rows"]
    return result, ranked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-parquet", help="Local path or glob of authorized daily facts")
    parser.add_argument("--train-cutoff", type=date.fromisoformat)
    parser.add_argument("--test-cutoff", type=date.fromisoformat)
    parser.add_argument("--queue", type=Path, help="Optional private held-out review CSV")
    args = parser.parse_args()
    if args.daily_parquet:
        if not (args.train_cutoff and args.test_cutoff):
            parser.error("Supply both cutoffs for daily data")
        result, ranked = run_daily(args.daily_parquet, args.train_cutoff, args.test_cutoff)
    else:
        if args.train_cutoff or args.test_cutoff:
            parser.error("Cutoffs apply only to daily data")
        result, ranked = run_starter()
    if args.queue:
        ranked.to_csv(args.queue, index=False, mode="x")
    print(json.dumps(result, indent=2))

