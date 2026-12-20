"""Session-based next-item recommendation + general tabular analysis (single-file Streamlit app).

Run:  streamlit run app.py
Deps: streamlit, pandas, numpy, matplotlib, scikit-learn (openpyxl for Excel, tensorflow optional).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import pickle
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import streamlit as st
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SEED = 42
MAX_UPLOAD_ROWS = 2_000_000
TOP_K = 10
POOL_TRANS, POOL_POP, POOL_RANDOM, POOL_SEED = 25, 25, 100, 2026


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #
def fig_to_png(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def df_to_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def df_to_excel_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="data")
    return buffer.getvalue()


def download_frame(frame: pd.DataFrame, label: str, filename: str, key: str) -> None:
    st.download_button(label, df_to_csv_bytes(frame), file_name=filename, mime="text/csv", key=key)


def download_excel(frame: pd.DataFrame, label: str, filename: str, key: str) -> None:
    try:
        st.download_button(label, df_to_excel_bytes(frame), file_name=filename, key=key,
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except Exception as exc:  # openpyxl missing
        st.caption(f"Excel export unavailable: {exc}")


def download_png(fig, label: str, filename: str, key: str) -> None:
    st.download_button(label, fig_to_png(fig), file_name=filename, mime="image/png", key=key)


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return str(value)


def is_numeric_series(series: pd.Series, sample: int = 200) -> bool:
    values = series.dropna().astype(str).head(sample)
    if values.empty:
        return False
    hits = 0
    for value in values:
        try:
            float(value.replace(",", ""))
            hits += 1
        except Exception:
            pass
    return hits / len(values) > 0.9


# --------------------------------------------------------------------------- #
# file loading
# --------------------------------------------------------------------------- #
def _detect_separator(sample_text: str) -> str:
    try:
        return csv.Sniffer().sniff(sample_text, delimiters=",;\t|").delimiter
    except Exception:
        counts = {sep: sample_text.count(sep) for sep in [",", ";", "\t", "|"]}
        best = max(counts, key=counts.get)
        return best if counts[best] else ","


def _detect_header(probe: pd.DataFrame) -> bool:
    if len(probe) < 2:
        return False
    first = [str(v).strip() for v in probe.iloc[0]]
    rest = probe.iloc[1:]
    votes = 0
    numeric_first = 0
    for position, value in enumerate(first):
        column = rest.iloc[:, position].dropna().astype(str)
        if column.empty:
            continue
        column_numeric = sum(is_numeric_series(column, sample=len(column)) for _ in [0]) > 0
        if column_numeric and not _is_number(value):
            votes += 1
        if _is_number(value):
            numeric_first += 1
    if votes:
        return True
    return numeric_first == 0 and len(first) > 0


def _is_number(value) -> bool:
    try:
        float(str(value).replace(",", ""))
        return True
    except Exception:
        return False


def read_table_from_bytes(data: bytes, name: str, max_rows: int = MAX_UPLOAD_ROWS,
                          force_header: str = "auto") -> pd.DataFrame:
    extension = name.lower().rsplit(".", 1)[-1]
    if extension in ("xlsx", "xls", "xlsm"):
        frame = pd.read_excel(io.BytesIO(data))
        return frame.head(max_rows)
    text = data[:65536].decode("utf-8", errors="ignore")
    separator = _detect_separator(text)
    probe = pd.read_csv(io.BytesIO(data), sep=separator, header=None, nrows=100, dtype=str,
                        on_bad_lines="skip")
    if force_header == "yes":
        has_header = True
    elif force_header == "no":
        has_header = False
    else:
        has_header = _detect_header(probe)
    frame = pd.read_csv(io.BytesIO(data), sep=separator, header=0 if has_header else None,
                        nrows=max_rows, on_bad_lines="skip")
    if not has_header:
        frame.columns = [f"column_{i + 1}" for i in range(frame.shape[1])]
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def read_table_from_path(path: str, max_rows: int = MAX_UPLOAD_ROWS,
                         force_header: str = "auto") -> pd.DataFrame:
    extension = path.lower().rsplit(".", 1)[-1]
    if extension in ("xlsx", "xls", "xlsm"):
        return pd.read_excel(path).head(max_rows)
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(65536)
    separator = _detect_separator(text)
    probe = pd.read_csv(path, sep=separator, header=None, nrows=100, dtype=str,
                        on_bad_lines="skip")
    if force_header == "yes":
        has_header = True
    elif force_header == "no":
        has_header = False
    else:
        has_header = _detect_header(probe)
    frame = pd.read_csv(path, sep=separator, header=0 if has_header else None, nrows=max_rows,
                        on_bad_lines="skip")
    if not has_header:
        frame.columns = [f"column_{i + 1}" for i in range(frame.shape[1])]
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def make_demo_clicks(n_sessions: int = 3000, seed: int = 7) -> pd.DataFrame:
    """Synthetic click log with realistic session structure (demo only, not project data)."""
    rng = np.random.default_rng(seed)
    n_items, n_categories = 400, 6
    popularity = 1.0 / np.arange(1, n_items + 1) ** 0.9
    popularity /= popularity.sum()
    category_of = rng.integers(0, n_categories, size=n_items)
    rows = []
    start = pd.Timestamp("2026-01-01", tz="UTC")
    for session in range(1, n_sessions + 1):
        length = int(rng.integers(2, 12))
        interest = rng.choice(n_items, size=3, p=popularity)
        moment = start + pd.Timedelta(minutes=int(rng.integers(0, 60 * 24 * 30)))
        item = int(rng.choice(interest))
        for _ in range(length):
            rows.append((session, moment, item + 1, str(category_of[item])))
            moment += pd.Timedelta(seconds=int(rng.integers(5, 400)))
            if rng.random() < 0.55:
                item = int(rng.choice(interest))
            else:
                item = int(rng.choice(n_items, p=popularity))
    return pd.DataFrame(rows, columns=["session_id", "timestamp", "item_id", "category"])


# --------------------------------------------------------------------------- #
# click-log preparation
# --------------------------------------------------------------------------- #
def prepare_click_log(frame: pd.DataFrame, session_col: str, item_col: str,
                      time_col: str | None = None, category_col: str | None = None,
                      max_clicks: int = 200_000, min_item_clicks: int = 1,
                      min_session_len: int = 2, drop_duplicates: bool = True,
                      seed: int = SEED) -> dict:
    """Clean a click log and return ordered session sequences with dense item indices."""
    stats: dict = {"raw_rows": int(len(frame))}
    columns = [session_col, item_col]
    if time_col:
        columns.append(time_col)
    if category_col:
        columns.append(category_col)
    work = frame[columns].copy()
    rename = {session_col: "session", item_col: "item"}
    if time_col:
        rename[time_col] = "ts"
    if category_col:
        rename[category_col] = "category"
    work = work.rename(columns=rename)

    missing_rows = int(work[["session", "item"]].isna().any(axis=1).sum())
    work = work.dropna(subset=["session", "item"])
    stats["rows_missing_keys"] = missing_rows

    work["session_raw"] = work["session"].astype(str).str.strip()
    work["item_raw"] = work["item"].astype(str).str.strip()
    work = work[(work["session_raw"] != "") & (work["item_raw"] != "")]

    if time_col:
        work["ts"] = pd.to_datetime(work["ts"], errors="coerce", utc=True)
        bad_time = int(work["ts"].isna().sum())
        work = work.dropna(subset=["ts"])
        stats["rows_bad_timestamp"] = bad_time
        stats["has_time"] = True
    else:
        work = work.reset_index(drop=True)
        work["ts"] = pd.to_datetime(np.arange(len(work)), unit="s", utc=True)
        stats["has_time"] = False
        stats["rows_bad_timestamp"] = 0

    if category_col:
        work["category"] = work["category"].astype(str).str.strip().replace({"": "UNKNOWN", "nan": "UNKNOWN"})
    else:
        work["category"] = "UNKNOWN"

    duplicates = int(work.duplicated(subset=["session_raw", "item_raw", "ts"]).sum()) if drop_duplicates else 0
    if drop_duplicates:
        work = work.drop_duplicates(subset=["session_raw", "item_raw", "ts"], keep="first")
    stats["rows_duplicate"] = duplicates

    if min_item_clicks > 1:
        counts = work["item_raw"].value_counts()
        work = work[work["item_raw"].isin(counts[counts >= min_item_clicks].index)]

    stats["rows_after_cleaning"] = int(len(work))
    if len(work) == 0:
        raise ValueError("No usable rows left after cleaning. Check the column mapping.")

    if max_clicks and len(work) > max_clicks:
        rng = np.random.default_rng(seed)
        sizes = work.groupby("session_raw", sort=False).size()
        order = rng.permutation(sizes.index.values)
        cumulative = sizes.loc[order].cumsum()
        keep_sessions = order[: int(np.searchsorted(cumulative.values, max_clicks) + 1)]
        work = work[work["session_raw"].isin(keep_sessions)]
        stats["sampled_sessions"] = int(len(keep_sessions))

    work = work.sort_values(["session_raw", "ts"], kind="mergesort").reset_index(drop=True)

    if min_session_len > 1:
        sizes = work.groupby("session_raw", sort=False).size()
        keep = sizes[sizes >= min_session_len].index
        work = work[work["session_raw"].isin(keep)].reset_index(drop=True)

    session_codes, session_values = pd.factorize(work["session_raw"], sort=False)
    work["session_id"] = session_codes.astype("int32")

    item_values = np.sort(work["item_raw"].unique())
    item_map = pd.DataFrame({"item_raw": item_values,
                             "item_idx": np.arange(1, len(item_values) + 1, dtype="int32")})
    lookup = dict(zip(item_map["item_raw"], item_map["item_idx"]))
    work["item_idx"] = work["item_raw"].map(lookup).astype("int32")

    stats.update({
        "clicks": int(len(work)),
        "sessions": int(work["session_id"].nunique()),
        "items": int(len(item_map)),
        "categories": int(work["category"].nunique()),
        "start": work["ts"].min(),
        "end": work["ts"].max(),
        "single_click_sessions": int((work.groupby("session_id").size() == 1).sum()),
    })
    clicks = work[["session_id", "item_idx", "item_raw", "ts", "category"]].copy()
    return {"clicks": clicks, "item_map": item_map, "stats": stats}


def session_features(clicks: pd.DataFrame) -> pd.DataFrame:
    grouped = clicks.groupby("session_id", sort=False)
    features = grouped.agg(
        session_length=("item_idx", "count"),
        unique_items=("item_idx", "nunique"),
        start_time=("ts", "first"),
        end_time=("ts", "last"),
        first_item=("item_idx", "first"),
        last_item=("item_idx", "last"),
        unique_categories=("category", "nunique"),
    )
    features["duration_sec"] = (features["end_time"] - features["start_time"]).dt.total_seconds()
    features["repeated_clicks"] = features["session_length"] - features["unique_items"]
    features["avg_gap_sec"] = np.where(features["session_length"] > 1,
                                       features["duration_sec"] / (features["session_length"] - 1), 0.0)
    return features


def chronological_split(sessions: pd.DataFrame, fractions=(0.70, 0.15, 0.15)) -> dict:
    ordered = sessions.sort_values("start_time", kind="mergesort").reset_index()
    n_total = len(ordered)
    first_cut = int(n_total * fractions[0])
    second_cut = int(n_total * (fractions[0] + fractions[1]))
    return {
        "train": ordered.iloc[:first_cut].copy(),
        "validation": ordered.iloc[first_cut:second_cut].copy(),
        "test": ordered.iloc[second_cut:].copy(),
    }


def build_training_statistics(clicks: pd.DataFrame, train_ids: set) -> dict:
    train_clicks = clicks[clicks["session_id"].isin(train_ids)][["session_id", "ts", "item_idx"]]
    popularity = train_clicks["item_idx"].value_counts().to_dict()
    catalog = np.array(sorted(popularity.keys()), dtype="int32")
    top_popular = [int(k) for k, _ in sorted(popularity.items(), key=lambda kv: -kv[1])[:50]]

    same_session = train_clicks["session_id"].values[:-1] == train_clicks["session_id"].values[1:]
    sources = train_clicks["item_idx"].values[:-1][same_session]
    targets = train_clicks["item_idx"].values[1:][same_session]
    transitions = pd.DataFrame({"src": sources, "dst": targets}).value_counts().reset_index(name="cnt")

    top_transitions: dict = defaultdict(list)
    transition_counts: dict = {}
    for src, dst, count in zip(transitions["src"].values, transitions["dst"].values,
                               transitions["cnt"].values):
        src, dst, count = int(src), int(dst), int(count)
        transition_counts[(src, dst)] = count
        if len(top_transitions[src]) < 30:
            top_transitions[src].append((dst, count))

    return {
        "popularity": popularity,
        "catalog": catalog,
        "top_popular": top_popular,
        "top_transitions": dict(top_transitions),
        "transition_counts": transition_counts,
        "max_popularity": max(popularity.values()) if popularity else 1,
        "train_clicks": train_clicks,
    }


def sample_split_sessions(split_frame: pd.DataFrame, size: int, rng) -> np.ndarray:
    ids = split_frame.loc[split_frame["session_length"] >= 2, "session_id"].values
    if len(ids) == 0:
        return np.array([], dtype="int32")
    return rng.choice(ids, size=min(size, len(ids)), replace=False)


def split_targets_prefixes(session_ids, session_groups: dict) -> tuple[dict, dict]:
    targets, prefixes = {}, {}
    for sid in session_ids:
        items = session_groups[sid][0]
        targets[sid] = int(items[-1])
        prefixes[sid] = [int(x) for x in items[:-1]]
    return targets, prefixes


def build_shared_pool(session_ids, prefixes: dict, stats: dict, n_trans: int = POOL_TRANS,
                      n_pop: int = POOL_POP, n_random: int = POOL_RANDOM,
                      seed: int = POOL_SEED) -> dict:
    pool = {}
    rng = np.random.default_rng(seed)
    catalog = stats["catalog"]
    for sid in session_ids:
        prefix = prefixes[sid]
        last_item = prefix[-1]
        items, seen = [], set()
        for dst, _ in stats["top_transitions"].get(last_item, [])[:n_trans]:
            if int(dst) not in seen:
                items.append(int(dst))
                seen.add(int(dst))
        for item in prefix[::-1]:
            if int(item) not in seen:
                items.append(int(item))
                seen.add(int(item))
        for item in stats["top_popular"][:n_pop]:
            if int(item) not in seen:
                items.append(int(item))
                seen.add(int(item))
        if n_random:
            draws = rng.choice(catalog, size=min(n_random, len(catalog)), replace=False)
            for draw in draws:
                if int(draw) not in seen:
                    items.append(int(draw))
                    seen.add(int(draw))
        pool[sid] = np.array(items, dtype="int32")
    return pool


def rank_from_scores(score_dict: dict, pool: dict, seen: dict, top_k: int = TOP_K,
                     exclude_seen: bool = False) -> dict:
    ranked = {}
    for sid, scores in score_dict.items():
        items = pool[sid]
        order = np.lexsort((items, -np.asarray(scores, dtype="float64")))
        ordered = items[order]
        if exclude_seen:
            ordered = np.array([it for it in ordered if int(it) not in seen[sid]], dtype="int32")
        ranked[sid] = [int(x) for x in ordered[:top_k]]
    return ranked


def ranking_metrics(ranked: dict, targets: dict, pool: dict, top_k: int = TOP_K,
                    catalog_size: int = 1) -> dict:
    hits, mrr, ndcg, in_pool = [], [], [], []
    union = set()
    for sid, target in targets.items():
        top = ranked[sid][:top_k]
        union.update(top)
        inside = 1.0 if target in set(pool[sid].tolist()) else 0.0
        in_pool.append(inside)
        if target in top:
            position = top.index(target) + 1
            hits.append(1.0)
            mrr.append(1.0 / position)
            ndcg.append(1.0 / math.log2(position + 1))
        else:
            hits.append(0.0)
            mrr.append(0.0)
            ndcg.append(0.0)
    hits, mrr, ndcg, in_pool = map(np.array, (hits, mrr, ndcg, in_pool))
    covered = in_pool == 1
    return {
        "Recall@10": float(hits.mean()) if len(hits) else 0.0,
        "Recall@10 (in-pool)": float(hits[covered].mean()) if covered.any() else 0.0,
        "MRR@10": float(mrr.mean()) if len(mrr) else 0.0,
        "NDCG@10": float(ndcg.mean()) if len(ndcg) else 0.0,
        "Coverage@10": float(len(union) / max(1, catalog_size)),
        "Sessions Scored": int(len(hits)),
        "Targets In Pool": int(covered.sum()),
    }


def evaluate_scores(name: str, scores: dict, targets: dict, pool: dict, seen: dict,
                    train_seconds: float) -> dict:
    row = {"Model": name}
    row.update(ranking_metrics(rank_from_scores(scores, pool, seen), targets, pool,
                               catalog_size=max(1, len(seen) and 1) or 1))
    row["Training Time (s)"] = float(train_seconds)
    return row


def baseline_scores(mode: str, session_ids, prefixes: dict, pool: dict, stats: dict) -> dict:
    popularity = stats["popularity"]
    max_pop = stats["max_popularity"] + 1.0
    out = {}
    for sid in session_ids:
        prefix = prefixes[sid]
        candidates = pool[sid]
        last_item = prefix[-1]
        recency = {int(item): len(prefix) - 1 - position for position, item in enumerate(prefix)}
        scores = np.zeros(len(candidates), dtype="float64")
        for index, candidate in enumerate(candidates):
            candidate = int(candidate)
            pop = popularity.get(candidate, 0)
            tie = pop / max_pop
            if mode == "popularity":
                scores[index] = pop
            elif mode == "transition":
                scores[index] = stats["transition_counts"].get((last_item, candidate), 0) + tie
            else:
                scores[index] = (1.0 / (1.0 + recency[candidate]) + 1e-3 * tie) if candidate in recency \
                    else 1e-3 * tie
        out[sid] = scores
    return out


CANDIDATE_COLUMNS = [
    "session_id", "candidate_item_idx", "cand_popularity", "cand_log_pop", "prev_clicks_count",
    "in_session_before", "time_since_start_sec", "time_since_prev_sec", "transition_freq",
    "log_transition_freq", "last_item_position", "cand_recency_steps", "target",
]
FEATURE_COLUMNS = [
    "cand_popularity", "cand_log_pop", "prev_clicks_count", "in_session_before",
    "time_since_start_sec", "time_since_prev_sec", "transition_freq", "log_transition_freq",
    "last_item_position", "cand_recency_steps",
]


def build_candidate_frame(session_ids, session_groups: dict, stats: dict, rng,
                          n_neg: int = 5, pool: dict | None = None) -> pd.DataFrame:
    rows = []
    popularity = stats["popularity"]
    transitions = stats["transition_counts"]
    catalog = stats["catalog"]
    for sid in session_ids:
        items, timestamps = session_groups[sid]
        if len(items) < 2:
            continue
        prefix_items = items[:-1]
        prefix_ts = timestamps[:-1]
        target = int(items[-1])
        last_item = int(prefix_items[-1])
        seen_recency = {int(item): len(prefix_items) - 1 - position
                        for position, item in enumerate(prefix_items)}
        if pool is None:
            negatives = []
            while len(negatives) < n_neg:
                draws = rng.choice(catalog, size=n_neg * 2, replace=False)
                for draw in draws:
                    draw = int(draw)
                    if draw != target and draw not in negatives:
                        negatives.append(draw)
                        if len(negatives) == n_neg:
                            break
            candidates = [target] + negatives
        else:
            candidates = [int(c) for c in pool[sid]]
        prev_count = len(prefix_items)
        since_start = float((prefix_ts[-1] - prefix_ts[0]) / np.timedelta64(1, "s"))
        since_prev = float((prefix_ts[-1] - prefix_ts[-2]) / np.timedelta64(1, "s")) if prev_count >= 2 else 0.0
        for candidate in candidates:
            pop = popularity.get(candidate, 0)
            freq = transitions.get((last_item, candidate), 0)
            in_session = 1 if candidate in seen_recency else 0
            recency = seen_recency[candidate] if in_session else 999
            rows.append((sid, candidate, pop, math.log1p(pop), prev_count, in_session,
                         since_start, since_prev, freq, math.log1p(freq), prev_count, recency,
                         1 if candidate == target else 0))
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)


def model_scores(model, frame: pd.DataFrame, scaler, use_scaled: bool, stats: dict) -> dict:
    matrix = frame[FEATURE_COLUMNS].values
    if use_scaled:
        matrix = scaler.transform(matrix)
    probabilities = model.predict_proba(matrix)[:, 1]
    temp = frame[["session_id", "candidate_item_idx", "cand_popularity"]].copy()
    temp["score"] = probabilities
    temp["prior"] = 1e-6 * temp["cand_popularity"] / (stats["max_popularity"] + 1.0)
    return {sid: (group["score"].values + group["prior"].values).astype("float64")
            for sid, group in temp.groupby("session_id", sort=False)}


MODEL_SPECS = [
    ("Logistic Regression", lambda **kw: LogisticRegression(max_iter=500, random_state=SEED, **kw),
     True, [{"C": 0.1}, {"C": 1.0}, {"C": 5.0}]),
    ("Decision Tree", lambda **kw: DecisionTreeClassifier(min_samples_leaf=50, random_state=SEED, **kw),
     False, [{"max_depth": 4}, {"max_depth": 6}, {"max_depth": 8}]),
    ("KNN", lambda **kw: KNeighborsClassifier(n_jobs=-1, **kw), True,
     [{"n_neighbors": 7}, {"n_neighbors": 15}]),
    ("Random Forest", lambda **kw: RandomForestClassifier(n_estimators=60, min_samples_leaf=30,
                                                          n_jobs=-1, random_state=SEED, **kw),
     False, [{"max_depth": 6}, {"max_depth": 8}]),
    ("Gradient Boosting", lambda **kw: GradientBoostingClassifier(n_estimators=60, max_depth=4,
                                                                  random_state=SEED, **kw),
     False, [{"learning_rate": 0.05}, {"learning_rate": 0.1}]),
    ("AdaBoost", lambda **kw: AdaBoostClassifier(n_estimators=50, learning_rate=0.5,
                                                 random_state=SEED, **kw), False, [{}]),
]


def mine_prefixspan(sequences: list, min_support: int = 3, max_len: int = 3) -> dict:
    patterns: dict = {}

    def mine(prefix: tuple, projected: list):
        if len(prefix) >= max_len:
            return
        positions = defaultdict(list)
        for sequence_index, start in projected:
            sequence = sequences[sequence_index]
            seen_here = set()
            for position in range(start, len(sequence)):
                item = sequence[position]
                if item not in seen_here:
                    seen_here.add(item)
                    positions[item].append((sequence_index, position + 1))
        for item, next_db in positions.items():
            support = len(next_db)
            if support >= min_support:
                new_prefix = prefix + (item,)
                patterns[new_prefix] = support
                if len(new_prefix) < max_len:
                    mine(new_prefix, next_db)

    mine((), [(index, 0) for index in range(len(sequences))])
    return patterns


def prefix_rules(patterns: dict) -> dict:
    rules = defaultdict(list)
    for pattern, support in patterns.items():
        if len(pattern) >= 2:
            rules[pattern[:-1]].append((pattern[-1], support))
    for key in rules:
        rules[key].sort(key=lambda item: -item[1])
    return dict(rules)


def prefixspan_scores(session_ids, prefixes: dict, pool: dict, rules: dict, stats: dict,
                      long_context_weight: float = 2.0) -> dict:
    max_pop = stats["max_popularity"] + 1.0
    out = {}
    for sid in session_ids:
        prefix = prefixes[sid]
        best: dict = {}
        for context_len, weight in ((2, long_context_weight), (1, 1.0)):
            if len(prefix) >= context_len:
                key = tuple(prefix[-context_len:])
                for nxt, support in rules.get(key, []):
                    value = support * weight
                    if value > best.get(int(nxt), 0.0):
                        best[int(nxt)] = value
        scores = np.zeros(len(pool[sid]), dtype="float64")
        for index, candidate in enumerate(pool[sid]):
            candidate = int(candidate)
            scores[index] = best.get(candidate, 0.0) + 1e-6 * (stats["popularity"].get(candidate, 0) / max_pop)
        out[sid] = scores
    return out


# --------------------------------------------------------------------------- #
# recommendation comparison (one protocol for every method)
# --------------------------------------------------------------------------- #
def finish_row(name: str, scores: dict, targets: dict, pool: dict, seen: dict,
               seconds: float, catalog_size: int) -> dict:
    recs = rank_from_scores(scores, pool, seen)
    row = {"Model": name}
    row.update(ranking_metrics(recs, targets, pool, catalog_size=catalog_size))
    row["Training Time (s)"] = float(seconds)
    return row


def run_comparison(clicks: pd.DataFrame, sessions: pd.DataFrame, split: dict, stats: dict,
                   item_map: pd.DataFrame, n_train: int = 15_000, n_val: int = 3_000,
                   n_test: int = 3_000, model_names: list | None = None, use_gru: bool = False,
                   seed: int = SEED, progress=None) -> dict:
    """Score every selected method on one shared candidate pool and return all result tables."""
    def report(fraction: float, label: str):
        if progress is not None:
            progress.progress(min(1.0, max(0.0, fraction)), text=label)

    model_names = model_names if model_names is not None else [spec[0] for spec in MODEL_SPECS]
    rng = np.random.default_rng(seed)

    report(0.02, "Sampling sessions")
    train_ids = sample_split_sessions(split["train"], n_train, rng)
    val_ids = sample_split_sessions(split["validation"], n_val, rng)
    test_ids = sample_split_sessions(split["test"], n_test, rng)
    union_ids = set(train_ids) | set(val_ids) | set(test_ids)
    subset = clicks[clicks["session_id"].isin(union_ids)][["session_id", "ts", "item_idx"]]
    session_groups = {sid: (group["item_idx"].values, group["ts"].values)
                      for sid, group in subset.groupby("session_id", sort=False)}

    val_targets, val_prefixes = split_targets_prefixes(val_ids, session_groups)
    test_targets, test_prefixes = split_targets_prefixes(test_ids, session_groups)
    val_seen = {sid: set(val_prefixes[sid]) for sid in val_targets}
    test_seen = {sid: set(test_prefixes[sid]) for sid in test_targets}

    report(0.08, "Building training statistics")
    train_stats = build_training_statistics(clicks, set(split["train"]["session_id"]))
    catalog_size = len(train_stats["catalog"])

    report(0.12, "Building the shared candidate pool")
    val_pool = build_shared_pool(val_ids, val_prefixes, train_stats)
    test_pool = build_shared_pool(test_ids, test_prefixes, train_stats)

    def coverage_row(label, pool, targets):
        sizes = [len(pool[sid]) for sid in targets]
        inside = [1.0 if targets[sid] in set(pool[sid].tolist()) else 0.0 for sid in targets]
        in_catalog = [1.0 if targets[sid] in train_stats["popularity"] else 0.0 for sid in targets]
        return {"Split": label, "Sessions": len(targets),
                "Candidates/session": float(np.mean(sizes)) if sizes else 0.0,
                "Target in pool (%)": 100.0 * float(np.mean(inside)) if inside else 0.0,
                "Target in training catalogue (%)": 100.0 * float(np.mean(in_catalog)) if in_catalog else 0.0}

    coverage_table = pd.DataFrame([coverage_row("Validation", val_pool, val_targets),
                                   coverage_row("Test", test_pool, test_targets)])
    val_coverage = coverage_table.loc[0, "Target in pool (%)"] / 100.0
    test_coverage = coverage_table.loc[1, "Target in pool (%)"] / 100.0

    val_rows, test_rows = [], []
    val_scores, test_scores = {}, {}

    report(0.18, "Scoring baselines")
    for label, mode in [("Baseline: Popularity", "popularity"),
                        ("Baseline: Item Transition", "transition"),
                        ("Baseline: Recent-Item", "recent")]:
        started = time.time()
        scores_val = baseline_scores(mode, val_ids, val_prefixes, val_pool, train_stats)
        elapsed = time.time() - started
        val_scores[label] = scores_val
        val_rows.append(finish_row(label, scores_val, val_targets, val_pool, val_seen, elapsed, catalog_size))
        scores_test = baseline_scores(mode, test_ids, test_prefixes, test_pool, train_stats)
        test_scores[label] = scores_test
        test_rows.append(finish_row(label, scores_test, test_targets, test_pool, test_seen, elapsed, catalog_size))

    report(0.25, "Building candidate feature frames")
    train_frame = build_candidate_frame(train_ids, session_groups, train_stats, rng, n_neg=5)
    val_pool_frame = build_candidate_frame(val_ids, session_groups, train_stats, rng, pool=val_pool)
    test_pool_frame = build_candidate_frame(test_ids, session_groups, train_stats, rng, pool=test_pool)
    val_diag = build_candidate_frame(val_ids, session_groups, train_stats, rng, n_neg=5)
    test_diag = build_candidate_frame(test_ids, session_groups, train_stats, rng, n_neg=5)

    scaler = StandardScaler().fit(train_frame[FEATURE_COLUMNS].values)
    x_train = scaler.transform(train_frame[FEATURE_COLUMNS].values)
    y_train = train_frame["target"].values
    x_val_diag = scaler.transform(val_diag[FEATURE_COLUMNS].values)
    y_val_diag = val_diag["target"].values

    classification_rows = []
    feature_importance = None
    fitted_models = {}
    for spec_index, (name, factory, use_scaled, grid) in enumerate(MODEL_SPECS):
        if name not in model_names:
            continue
        report(0.3 + 0.4 * spec_index / max(1, len(MODEL_SPECS)), f"Training {name}")
        best_params, best_auc = {}, -1.0
        for params in grid:
            candidate_model = factory(**params)
            matrix = x_train if use_scaled else train_frame[FEATURE_COLUMNS].values
            candidate_model.fit(matrix, y_train)
            diag_matrix = x_val_diag if use_scaled else val_diag[FEATURE_COLUMNS].values
            try:
                auc = roc_auc_score(y_val_diag, candidate_model.predict_proba(diag_matrix)[:, 1])
            except Exception:
                auc = 0.5
            if auc > best_auc:
                best_auc, best_params = auc, params
        started = time.time()
        model = factory(**best_params)
        matrix = x_train if use_scaled else train_frame[FEATURE_COLUMNS].values
        model.fit(matrix, y_train)
        elapsed = time.time() - started
        label = f"{name} ({', '.join(f'{k}={v}' for k, v in best_params.items())})" if best_params else name
        scores_val = model_scores(model, val_pool_frame, scaler, use_scaled, train_stats)
        val_scores[label] = scores_val
        val_rows.append(finish_row(label, scores_val, val_targets, val_pool, val_seen, elapsed, catalog_size))
        scores_test = model_scores(model, test_pool_frame, scaler, use_scaled, train_stats)
        test_scores[label] = scores_test
        test_rows.append(finish_row(label, scores_test, test_targets, test_pool, test_seen, elapsed, catalog_size))

        diag_matrix = scaler.transform(test_diag[FEATURE_COLUMNS].values) if use_scaled \
            else test_diag[FEATURE_COLUMNS].values
        probabilities = model.predict_proba(diag_matrix)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        classification_rows.append({
            "Model": label,
            "Accuracy": accuracy_score(test_diag["target"].values, predictions),
            "Precision": precision_score(test_diag["target"].values, predictions, zero_division=0),
            "Recall": recall_score(test_diag["target"].values, predictions, zero_division=0),
            "F1-Score": f1_score(test_diag["target"].values, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(test_diag["target"].values, probabilities),
            "Confusion Matrix": confusion_matrix(test_diag["target"].values, predictions).tolist(),
        })
        fitted_models[name] = model
        if feature_importance is None and hasattr(model, "feature_importances_"):
            feature_importance = pd.DataFrame({"Feature": FEATURE_COLUMNS,
                                               "Importance": model.feature_importances_}) \
                .sort_values("Importance", ascending=False).reset_index(drop=True)

    report(0.72, "Mining sequential patterns (PrefixSpan)")
    train_sequences = (
        clicks[clicks["session_id"].isin(set(train_ids))]
        .groupby("session_id", sort=False)["item_idx"].apply(list).tolist()
    )
    best_support, best_val, best_rules, best_pattern_count = 3, -1.0, None, 0
    prefixspan_started = time.time()
    for support in (3, 5, 10):
        patterns = mine_prefixspan(train_sequences, min_support=support, max_len=3)
        rules = prefix_rules(patterns)
        scores_val = prefixspan_scores(val_ids, val_prefixes, val_pool, rules, train_stats)
        metrics = ranking_metrics(rank_from_scores(scores_val, val_pool, val_seen), val_targets,
                                  val_pool, catalog_size=catalog_size)
        if metrics["Recall@10"] > best_val:
            best_support, best_val, best_rules, best_pattern_count = support, metrics["Recall@10"], rules, len(patterns)
    prefixspan_seconds = time.time() - prefixspan_started
    if best_rules is not None:
        label = f"PrefixSpan (min_support={best_support})"
        scores_val = prefixspan_scores(val_ids, val_prefixes, val_pool, best_rules, train_stats)
        val_scores[label] = scores_val
        val_rows.append(finish_row(label, scores_val, val_targets, val_pool, val_seen, prefixspan_seconds,
                                   catalog_size))
        scores_test = prefixspan_scores(test_ids, test_prefixes, test_pool, best_rules, train_stats)
        test_scores[label] = scores_test
        test_rows.append(finish_row(label, scores_test, test_targets, test_pool, test_seen, prefixspan_seconds,
                                    catalog_size))

    gru_note = ""
    if use_gru:
        report(0.8, "Training GRU4Rec (TensorFlow)")
        try:
            gru_val, gru_test, gru_seconds = train_gru(train_sequences, val_ids, val_prefixes, val_targets,
                                                       val_pool, test_ids, test_prefixes, test_pool,
                                                       train_stats, epochs=6)
            label = "GRU4Rec (Deep Learning)"
            val_scores[label] = gru_val
            val_rows.append(finish_row(label, gru_val, val_targets, val_pool, val_seen, gru_seconds, catalog_size))
            test_scores[label] = gru_test
            test_rows.append(finish_row(label, gru_test, test_targets, test_pool, test_seen, gru_seconds, catalog_size))
        except Exception as exc:
            gru_note = f"GRU4Rec was skipped: {exc}"

    report(0.9, "Assembling the comparison")
    val_table = pd.DataFrame(val_rows).sort_values(["Recall@10", "MRR@10"], ascending=False).reset_index(drop=True)
    test_table = pd.DataFrame(test_rows).sort_values(["Recall@10", "MRR@10"], ascending=False).reset_index(drop=True)
    selected_model = str(val_table.iloc[0]["Model"]) if len(val_table) else ""
    selected_rows = test_table[test_table["Model"] == selected_model]

    new_item_ids = [sid for sid in test_targets if test_targets[sid] not in test_seen[sid]]
    sensitivity_rows = []
    for name, scores in test_scores.items():
        if not new_item_ids:
            break
        sub_scores = {sid: scores[sid] for sid in new_item_ids}
        sub_pool = {sid: test_pool[sid] for sid in new_item_ids}
        sub_seen = {sid: test_seen[sid] for sid in new_item_ids}
        recs = rank_from_scores(sub_scores, sub_pool, sub_seen, exclude_seen=True)
        sensitivity_rows.append({"Model": name,
                                 **ranking_metrics(recs, {sid: test_targets[sid] for sid in new_item_ids},
                                                   sub_pool, catalog_size=catalog_size)})
    sensitivity_table = pd.DataFrame(sensitivity_rows)
    if len(sensitivity_table):
        sensitivity_table = sensitivity_table.sort_values(["Recall@10", "MRR@10"],
                                                          ascending=False).reset_index(drop=True)

    reverse_items = dict(zip(item_map["item_idx"], item_map["item_raw"]))
    example_rows = []
    for sid in list(test_ids)[:3]:
        row = {"Session": int(sid),
               "Prefix (raw item ids)": " > ".join(str(reverse_items.get(int(i), i))
                                                   for i in test_prefixes[sid][-8:]),
               "Actual next item": str(reverse_items.get(test_targets[sid], test_targets[sid]))}
        for name, scores in test_scores.items():
            recs = rank_from_scores({sid: scores[sid]}, test_pool, test_seen)
            row[name] = ", ".join(str(reverse_items.get(int(i), i)) for i in recs[sid])
        example_rows.append(row)
    examples_table = pd.DataFrame(example_rows)

    timings = {
        "train_sessions": int(len(train_ids)),
        "val_sessions": int(len(val_ids)),
        "test_sessions": int(len(test_ids)),
        "train_pairs": int(len(train_frame)),
        "prefixspan_patterns": int(best_pattern_count),
        "prefixspan_support": int(best_support),
        "catalog_size": int(catalog_size),
        "val_coverage": float(val_coverage),
        "test_coverage": float(test_coverage),
        "repeat_share_test": float(1 - len(new_item_ids) / max(1, len(test_targets))),
        "gru_note": gru_note,
    }
    report(1.0, "Done")
    return {
        "validation": val_table,
        "test": test_table,
        "coverage": coverage_table,
        "sensitivity": sensitivity_table,
        "classification": pd.DataFrame(classification_rows),
        "examples": examples_table,
        "selected_model": selected_model,
        "selected_test": selected_rows.iloc[0].to_dict() if len(selected_rows) else {},
        "feature_importance": feature_importance,
        "timings": timings,
        "test_scores": test_scores,
        "test_pool": test_pool,
        "test_targets": test_targets,
        "test_prefixes": test_prefixes,
        "item_map": item_map,
        "sessions": sessions,
        "split": split,
        "train_stats": train_stats,
        "fitted_models": fitted_models,
        "scaler": scaler,
    }


def train_gru(train_sequences, val_ids, val_prefixes, val_targets, val_pool, test_ids, test_prefixes,
              test_pool, stats, epochs=6):
    """Compact GRU4Rec; requires tensorflow (pip install tensorflow-cpu)."""
    import tensorflow as tf
    from tensorflow import keras

    tf.random.set_seed(SEED)
    catalog = np.sort(stats["catalog"])
    item_to_index = {int(item): index + 1 for index, item in enumerate(catalog)}
    unknown_index = len(item_to_index) + 1
    vocabulary = unknown_index + 1
    max_len = 15

    def encode(sequence):
        return [item_to_index.get(int(item), unknown_index) for item in sequence]

    inputs, labels = [], []
    for sequence in train_sequences:
        encoded = encode(sequence)
        for position in range(1, len(encoded)):
            if encoded[position] == unknown_index:
                continue
            inputs.append(encoded[max(0, position - max_len):position])
            labels.append(encoded[position])
    x_train = keras.utils.pad_sequences(inputs, maxlen=max_len, padding="pre", value=0)
    y_train = np.array(labels, dtype="int32")

    model = keras.Sequential([
        keras.layers.Input(shape=(max_len,)),
        keras.layers.Embedding(input_dim=vocabulary, output_dim=64, mask_zero=True),
        keras.layers.GRU(64, dropout=0.2),
        keras.layers.Dense(vocabulary, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.003),
                  loss="sparse_categorical_crossentropy", metrics=["sparse_categorical_accuracy"])
    x_val = keras.utils.pad_sequences([encode(val_prefixes[sid])[-max_len:] for sid in val_ids],
                                      maxlen=max_len, padding="pre", value=0)
    y_val = np.array([item_to_index.get(int(val_targets[sid]), unknown_index) for sid in val_ids],
                     dtype="int32")
    stopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    started = time.time()
    model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=epochs, batch_size=256,
              callbacks=[stopping], verbose=0)
    elapsed = time.time() - started

    def score(ids, prefixes, pool):
        padded = keras.utils.pad_sequences([encode(prefixes[sid])[-max_len:] for sid in ids],
                                           maxlen=max_len, padding="pre", value=0)
        probabilities = model.predict(padded, batch_size=256, verbose=0)
        probabilities[:, 0] = 0.0
        probabilities[:, unknown_index] = 0.0
        out = {}
        for row_index, sid in enumerate(ids):
            candidates = pool[sid]
            indices = np.array([item_to_index.get(int(c), unknown_index) for c in candidates], dtype="int32")
            priors = np.array([stats["popularity"].get(int(c), 0) for c in candidates], dtype="float64") \
                / (stats["max_popularity"] + 1.0)
            out[sid] = probabilities[row_index, indices].astype("float64") + 1e-6 * priors
        return out

    return score(val_ids, val_prefixes, val_pool), score(test_ids, test_prefixes, test_pool), elapsed


# --------------------------------------------------------------------------- #
# general tabular helpers
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# reports, data quality and automated feature engineering
# --------------------------------------------------------------------------- #
TUNE_GRIDS = {
    "Logistic Regression": {"C": [0.1, 1.0]},
    "Decision Tree": {"max_depth": [None, 5]},
    "Random Forest": {"n_estimators": [50, 150], "max_depth": [None, 8]},
    "KNN": {"n_neighbors": [3, 7]},
    "SVM": {"C": [0.5, 1.0]},
    "Gradient Boosting": {"n_estimators": [50, 150]},
    "Linear Regression": {"fit_intercept": [True]},
}


def quality_report(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = max(1, len(frame))
    numeric_cols = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    for column in frame.columns:
        series = frame[column]
        missing = int(series.isna().sum())
        row = {"Column": str(column), "Type": str(series.dtype), "Missing": missing,
               "Missing (%)": round(100 * missing / total, 2),
               "Unique": int(series.nunique(dropna=True)),
               "Constant": bool(series.nunique(dropna=False) <= 1)}
        outliers = 0
        clean = series.dropna()
        if column in numeric_cols and len(clean) >= 4:
            q1, q3 = clean.quantile([0.25, 0.75])
            spread = q3 - q1
            if spread > 0:
                low, high = q1 - 1.5 * spread, q3 + 1.5 * spread
                outliers = int(((clean < low) | (clean > high)).sum())
        row["IQR outliers"] = outliers
        row["IQR outliers (%)"] = round(100 * outliers / max(1, len(clean)), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def auto_feature_frame(frame: pd.DataFrame, exclude: list = None) -> tuple:
    work = frame.copy()
    added = []
    exclude = set() if exclude is None else set(exclude)
    for column in list(frame.columns):
        if column in exclude:
            continue
        series = frame[column]
        parsed = None
        if pd.api.types.is_datetime64_any_dtype(series):
            parsed = series
        elif series.dtype == object:
            sample = series.dropna().astype(str).head(200)
            if len(sample):
                try:
                    converted = pd.to_datetime(sample, errors="coerce")
                except Exception:
                    converted = None
                if converted is not None and converted.notna().mean() >= 0.8:
                    parsed = pd.to_datetime(series, errors="coerce")
        if parsed is None:
            continue
        name = str(column)
        work[f"{name}_year"] = parsed.dt.year
        work[f"{name}_month"] = parsed.dt.month
        work[f"{name}_day"] = parsed.dt.day
        work[f"{name}_weekday"] = parsed.dt.weekday
        added.extend([f"{name}_year", f"{name}_month", f"{name}_day", f"{name}_weekday"])
    numeric = [c for c in work.columns
               if pd.api.types.is_numeric_dtype(work[c]) and c not in added and c not in exclude]
    if len(numeric) >= 2:
        corr = work[numeric].corr(numeric_only=True).abs()
        pairs = []
        for index, first in enumerate(numeric):
            for second in numeric[index + 1:]:
                value = corr.loc[first, second]
                if pd.notna(value):
                    pairs.append((float(value), first, second))
        pairs.sort(reverse=True)
        for value, first, second in pairs[:3]:
            ratio_name = f"{first}_div_{second}"
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = work[first].astype(float) / work[second].astype(float)
            work[ratio_name] = ratio.replace([np.inf, -np.inf], np.nan)
            work[f"{first}_minus_{second}"] = work[first].astype(float) - work[second].astype(float)
            added.extend([ratio_name, f"{first}_minus_{second}"])
    return work, added


def build_report_text(frame: pd.DataFrame, outcome, log_lines: list) -> str:
    profile = profile_frame(frame)
    lines = ["# Analysis report", "",
             f"Generated from the data loaded in this session: {frame.shape[0]:,} rows x "
             f"{frame.shape[1]} columns.", "", "## 1. Dataset",
             f"- Rows: {frame.shape[0]:,}",
             f"- Columns: {frame.shape[1]}",
             f"- Numeric columns: {len(profile['numeric'])}",
             f"- Categorical columns: {len(profile['categorical'])}",
             f"- Missing cells: {int(frame.isna().sum().sum()):,} "
             f"({100 * frame.isna().to_numpy().mean():.2f}%)",
             f"- Duplicate rows: {int(frame.duplicated().sum()):,}", "", "## 2. Cleaning"]
    if log_lines:
        lines.extend([f"- {line}" for line in log_lines])
    else:
        lines.append("- Cleaning was not applied in this session.")
    lines.extend(["", "## 3. Descriptive statistics"])
    if profile["numeric"]:
        lines.extend(["```", frame[profile["numeric"]].describe().T.round(3).to_string(), "```"])
    else:
        lines.append("- No numeric columns in the loaded data.")
    lines.extend(["", "## 4. Models"])
    table = outcome.get("table") if outcome else None
    if table is not None and len(table):
        lines.extend(["```", table.round(4).to_string(index=False), "```",
                      f"- Selected model: {table.iloc[0]['Model']}",
                      f"- Ranking metric: {outcome['metric']}"])
        best_params = outcome.get("best_params") or {}
        if best_params:
            lines.append(f"- Tuned parameters: {best_params}")
    else:
        lines.append("- No model was trained in this session.")
    lines.extend(["", "## 5. Notes",
                  "- Every number above was computed from the data loaded in this session."])
    return "\n".join(lines)


def pdf_report_bytes(text: str, title: str) -> bytes:
    from matplotlib.backends.backend_pdf import PdfPages
    buffer = io.BytesIO()
    lines = text.splitlines()
    per_page = 46
    with PdfPages(buffer) as pdf:
        for start in range(0, max(1, len(lines)), per_page):
            chunk = lines[start:start + per_page]
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.text(0.06, 0.95, title if start == 0 else f"{title} (continued)",
                        fontsize=14, weight="bold")
            figure.text(0.06, 0.90, "\n".join(chunk), fontsize=8, family="monospace",
                        va="top", linespacing=1.35)
            pdf.savefig(figure)
            plt.close(figure)
    buffer.seek(0)
    return buffer.getvalue()


def profile_frame(frame: pd.DataFrame) -> dict:
    numeric_cols = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    datetime_cols = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
    other_cols = [c for c in frame.columns if c not in numeric_cols + datetime_cols]
    categorical_cols = [c for c in other_cols if frame[c].nunique(dropna=True) <= max(50, int(0.05 * len(frame)))]
    text_cols = [c for c in other_cols if c not in categorical_cols]
    missing = pd.DataFrame({
        "Column": frame.columns,
        "Type": [str(frame[c].dtype) for c in frame.columns],
        "Missing": [int(frame[c].isna().sum()) for c in frame.columns],
        "Missing (%)": [round(100 * frame[c].isna().mean(), 2) for c in frame.columns],
        "Unique": [int(frame[c].nunique(dropna=True)) for c in frame.columns],
    })
    return {"numeric": numeric_cols, "categorical": categorical_cols, "datetime": datetime_cols,
            "text": text_cols, "missing": missing}


def clean_frame(frame: pd.DataFrame, drop_duplicates: bool, drop_constant: bool,
                strip_text: bool, missing_strategy: dict, outlier_action: str,
                outlier_columns: list, outlier_factor: float) -> tuple[pd.DataFrame, list]:
    log = []
    work = frame.copy()
    before = len(work)
    if drop_duplicates:
        work = work.drop_duplicates()
        log.append(f"Removed {before - len(work):,} duplicate rows.")
    if strip_text:
        for column in work.columns:
            if work[column].dtype == object:
                work[column] = work[column].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
        log.append("Trimmed whitespace in text columns and turned empty strings into missing values.")
    if drop_constant:
        constant = [c for c in work.columns if work[c].nunique(dropna=False) <= 1]
        if constant:
            work = work.drop(columns=constant)
            log.append(f"Dropped {len(constant)} constant column(s): {', '.join(map(str, constant))}.")
    for column, strategy in missing_strategy.items():
        if column not in work.columns or strategy == "keep":
            continue
        if strategy == "drop rows":
            work = work.dropna(subset=[column])
            log.append(f"Dropped rows with missing '{column}'.")
        elif strategy == "drop column":
            work = work.drop(columns=[column])
            log.append(f"Dropped column '{column}'.")
        elif strategy in ("mean", "median") and pd.api.types.is_numeric_dtype(work[column]):
            value = work[column].mean() if strategy == "mean" else work[column].median()
            work[column] = work[column].fillna(value)
            log.append(f"Filled '{column}' with its {strategy} ({value:.4g}).")
        elif strategy == "mode":
            mode = work[column].mode(dropna=True)
            if len(mode):
                work[column] = work[column].fillna(mode.iloc[0])
                log.append(f"Filled '{column}' with its most frequent value.")
        elif strategy == "zero":
            work[column] = work[column].fillna(0)
            log.append(f"Filled '{column}' with 0.")
        elif strategy == "constant":
            work[column] = work[column].fillna("UNKNOWN")
            log.append(f"Filled '{column}' with 'UNKNOWN'.")
    if outlier_action != "keep":
        touched = 0
        for column in outlier_columns:
            if column not in work.columns or not pd.api.types.is_numeric_dtype(work[column]):
                continue
            q1, q3 = work[column].quantile([0.25, 0.75])
            spread = q3 - q1
            if spread == 0:
                continue
            low, high = q1 - outlier_factor * spread, q3 + outlier_factor * spread
            if outlier_action == "clip":
                work[column] = work[column].clip(low, high)
            else:
                work = work[(work[column] >= low) & (work[column] <= high)]
            touched += 1
        log.append(f"{outlier_action.capitalize()}ped outliers in {touched} column(s) using the IQR rule "
                   f"(factor {outlier_factor}).")
    log.append(f"Rows: {before:,} -> {len(work):,}.")
    return work, log


def general_model_run(frame: pd.DataFrame, target: str, task: str, features: list,
                      model_names: list, test_size: float, scale: bool, seed: int = SEED,
                      selection: str = "None", select_k: int = 10, tune: bool = False,
                      encoding: str = "One-hot", balance: bool = False) -> dict:
    data = frame[features + [target]].dropna(subset=[target])
    x = data[features]
    y = data[target]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(x[c])]
    categorical = [c for c in features if c not in numeric]

    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                              ("scale", StandardScaler() if scale else "passthrough")]), numeric))
    if categorical:
        if encoding == "Label":
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        else:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                              ("encode", encoder)]), categorical))
    preprocessor = ColumnTransformer(transformers)

    stratify = None
    if task == "classification":
        counts = y.value_counts()
        if len(counts) > 1 and counts.min() >= 2:
            stratify = y
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=seed,
                                                        stratify=stratify)

    if task == "classification":
        library = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=seed),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=seed),
            "KNN": KNeighborsClassifier(),
            "Naive Bayes": GaussianNB(),
            "SVM": SVC(probability=True, random_state=seed),
            "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        }
        ensembles = {
            "Ensemble: Soft Voting": VotingClassifier(
                estimators=[("lr", LogisticRegression(max_iter=1000)),
                            ("rf", RandomForestClassifier(n_estimators=200, random_state=seed)),
                            ("gb", GradientBoostingClassifier(random_state=seed))], voting="soft"),
            "Ensemble: Stacking": StackingClassifier(
                estimators=[("rf", RandomForestClassifier(n_estimators=200, random_state=seed)),
                            ("gb", GradientBoostingClassifier(random_state=seed))],
                final_estimator=LogisticRegression(max_iter=1000)),
        }
    elif task == "regression":
        library = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=seed),
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=seed),
            "Gradient Boosting": GradientBoostingRegressor(random_state=seed),
        }
        ensembles = {
            "Ensemble: Voting Regressor": VotingRegressor(
                estimators=[("rf", RandomForestRegressor(n_estimators=200, random_state=seed)),
                            ("gb", GradientBoostingRegressor(random_state=seed))]),
        }
    else:
        library, ensembles = {}, {}

    select_step = None
    if selection == "SelectKBest" and task in ("classification", "regression"):
        probe = clone(preprocessor).fit(x_train, y_train)
        n_output = len(probe.get_feature_names_out())
        scorer = f_classif if task == "classification" else f_regression
        select_step = SelectKBest(score_func=scorer, k=max(1, min(int(select_k), n_output)))

    if balance:
        for collection in (library, ensembles):
            for key, estimator in list(collection.items()):
                if "class_weight" in estimator.get_params():
                    collection[key] = estimator.set_params(class_weight="balanced")

    rows, fitted, predictions, best_params = [], {}, {}, {}
    for name in model_names:
        estimator = library.get(name)
        if estimator is None:
            estimator = ensembles.get(name)
        if estimator is None:
            continue
        steps = [("prep", preprocessor)]
        if select_step is not None:
            steps.append(("select", select_step))
        steps.append(("model", estimator))
        started = time.time()
        pipeline = Pipeline(steps)
        fit_x, fit_y = x_train, y_train
        if tune and name in TUNE_GRIDS and name not in ensembles:
            if len(x_train) > 20000:
                sample = x_train.sample(20000, random_state=seed)
                fit_x, fit_y = sample, y_train.loc[sample.index]
            grid = {f"model__{key}": value for key, value in TUNE_GRIDS[name].items()}
            search = GridSearchCV(pipeline, grid, cv=3, n_jobs=1,
                                  scoring="f1_weighted" if task == "classification" else "r2")
            search.fit(fit_x, fit_y)
            pipeline = search.best_estimator_
            best_params[name] = search.best_params_
        else:
            pipeline.fit(fit_x, fit_y)
        elapsed = time.time() - started
        predicted = pipeline.predict(x_test)
        fitted[name] = pipeline
        predictions[name] = predicted
        row = {"Model": name, "Training Time (s)": round(elapsed, 2)}
        if task == "classification":
            row.update({
                "Accuracy": accuracy_score(y_test, predicted),
                "Precision": precision_score(y_test, predicted, average="weighted", zero_division=0),
                "Recall": recall_score(y_test, predicted, average="weighted", zero_division=0),
                "F1-Score": f1_score(y_test, predicted, average="weighted", zero_division=0),
            })
            if hasattr(pipeline, "predict_proba") and len(pipeline.classes_) == 2:
                row["ROC-AUC"] = roc_auc_score(y_test, pipeline.predict_proba(x_test)[:, 1])
        else:
            row.update({
                "MAE": mean_absolute_error(y_test, predicted),
                "MSE": mean_squared_error(y_test, predicted),
                "RMSE": math.sqrt(mean_squared_error(y_test, predicted)),
                "R2": r2_score(y_test, predicted),
            })
        rows.append(row)
    metric = "F1-Score" if task == "classification" else "R2"
    table = pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True) if rows else pd.DataFrame()
    return {"table": table, "fitted": fitted, "predictions": predictions, "y_test": y_test,
            "x_test": x_test, "task": task, "metric": metric, "features": features,
            "best_params": best_params}


def run_clustering(frame: pd.DataFrame, features: list, algorithm: str, n_clusters: int,
                   eps: float, min_samples: int, scale: bool = True) -> dict:
    data = frame[features].dropna()
    x = data.values.astype(float)
    if scale:
        x = StandardScaler().fit_transform(x)
    if algorithm == "K-Means":
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=SEED)
    elif algorithm == "DBSCAN":
        model = DBSCAN(eps=eps, min_samples=min_samples)
    else:
        model = AgglomerativeClustering(n_clusters=n_clusters)
    labels = model.fit_predict(x)
    valid = len(set(labels)) > 1 and (labels != -1).sum() > 1
    silhouette = float(silhouette_score(x, labels)) if valid else float("nan")
    davies = float(davies_bouldin_score(x, labels)) if valid else float("nan")
    return {"labels": labels, "data": data, "x": x, "silhouette": silhouette, "davies": davies,
            "counts": pd.Series(labels).value_counts().sort_index()}


# --------------------------------------------------------------------------- #
# app: data loading
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def cached_read_bytes(data: bytes, name: str, max_rows: int, header_choice: str) -> pd.DataFrame:
    return read_table_from_bytes(data, name, max_rows, header_choice)


@st.cache_data(show_spinner=False)
def cached_read_path(path: str, max_rows: int, header_choice: str) -> pd.DataFrame:
    return read_table_from_path(path, max_rows, header_choice)


def _column_shape(series: pd.Series) -> tuple:
    values = series.dropna().astype(str).values[:50000]
    if len(values) == 0:
        return 0.0, 0.0
    runs = 1 + int(np.sum(values[1:] != values[:-1]))
    unique = len(set(values))
    return runs / max(1, unique), unique / max(1, len(values))


def guess_columns(frame: pd.DataFrame) -> dict:
    """Content-based suggestions; every mapping stays editable in the UI."""
    columns = list(frame.columns)
    lowered = {c: str(c).lower() for c in columns}
    time_col = next((c for c in columns if any(k in lowered[c] for k in
                                               ("time", "date", "stamp", "ts"))), None)
    if time_col is None:
        for column in columns[:8]:
            sample = frame[column].dropna().astype(str).head(50)
            if len(sample) and pd.to_datetime(sample, errors="coerce", utc=True).notna().mean() > 0.9 \
                    and not is_numeric_series(sample, sample=len(sample)):
                time_col = column
                break

    shapes = {c: _column_shape(frame[c]) for c in columns if c != time_col}
    candidates = [c for c in columns if c != time_col and shapes[c][1] > 0.0005]
    item = None
    session = None
    if len(candidates) >= 2:
        recurring = [c for c in candidates if shapes[c][1] < 0.95]
        if len(recurring) >= 2:
            item = max(recurring, key=lambda c: shapes[c][0])
            rest = [c for c in recurring if c != item]
            session = min(rest, key=lambda c: shapes[c][0]) if rest else None
        else:
            ranked = sorted(candidates, key=lambda c: shapes[c][1])
            session, item = ranked[0], ranked[1]
    elif candidates:
        session = item = candidates[0]

    for keyword in ("session", "user", "visitor", "client", "customer"):
        match = next((c for c in columns if keyword in lowered[c]), None)
        if match:
            session = match
            break
    for keyword in ("item", "product", "sku", "article", "movie", "page"):
        match = next((c for c in columns if keyword in lowered[c]), None)
        if match:
            item = match
            break

    category = next((c for c in columns if c not in (session, item, time_col)
                     and any(k in lowered[c] for k in ("categor", "cat", "group", "brand"))), None)
    if category is None:
        low_cardinality = [c for c in columns if c not in (session, item, time_col)
                           and 1 < frame[c].nunique(dropna=True) <= 50]
        category = low_cardinality[0] if low_cardinality else None
    return {"session": session, "item": item, "time": time_col, "category": category}


def sidebar_data() -> tuple:
    st.sidebar.title("Data")
    source = st.sidebar.radio("Source", ["Upload a file", "File path on this computer",
                                         "Synthetic demo click log"], key="source")
    max_rows = int(st.sidebar.number_input("Maximum rows to load", min_value=1_000, max_value=5_000_000,
                                           value=300_000, step=50_000,
                                           help="Large logs are read up to this many rows."))
    header_choice = st.sidebar.selectbox("First row is a header", ["auto", "yes", "no"], key="header")

    frame, label = None, ""
    if source == "Upload a file":
        upload = st.sidebar.file_uploader("CSV, Excel, .dat or .txt",
                                          type=["csv", "xlsx", "xls", "dat", "txt"])
        if upload is not None:
            frame = cached_read_bytes(upload.getvalue(), upload.name, max_rows, header_choice)
            label = upload.name
    elif source == "File path on this computer":
        path = st.sidebar.text_input("Full path", placeholder=r"E:\Data Mining\yoochoose-clicks.dat")
        if st.sidebar.button("Load file", key="load_path") and path.strip():
            try:
                st.session_state["path_frame"] = cached_read_path(path.strip(), max_rows, header_choice)
                st.session_state["path_label"] = os.path.basename(path.strip())
                st.session_state["path_error"] = ""
            except Exception as exc:
                st.session_state["path_error"] = str(exc)
        if st.session_state.get("path_error"):
            st.sidebar.error(st.session_state["path_error"])
        frame = st.session_state.get("path_frame")
        label = st.session_state.get("path_label", "")
    else:
        if st.sidebar.button("Generate demo log", key="demo"):
            st.session_state["demo_frame"] = make_demo_clicks()
        frame = st.session_state.get("demo_frame")
        label = "synthetic demo click log (generated, not project data)"
    return frame, label


# --------------------------------------------------------------------------- #
# app: recommendation workflow
# --------------------------------------------------------------------------- #
def recommendation_ui(frame: pd.DataFrame):
    tabs = st.tabs(["1 · Data & mapping", "2 · EDA", "3 · Preprocessing",
                    "4 · Models & evaluation", "5 · Export"])
    guesses = guess_columns(frame)
    columns = list(frame.columns)

    with tabs[0]:
        st.subheader("Column mapping")
        st.caption("The app does not rely on fixed column names. Point it at the session, item, "
                   "timestamp and category columns of any click log.")
        col1, col2, col3, col4 = st.columns(4)
        session_col = col1.selectbox("Session / user column", columns,
                                     index=columns.index(guesses["session"]) if guesses["session"] in columns else 0,
                                     key="map_session")
        item_col = col2.selectbox("Item column", columns,
                                  index=columns.index(guesses["item"]) if guesses["item"] in columns else min(1, len(columns) - 1),
                                  key="map_item")
        time_options = ["(none)"] + columns
        time_col = col3.selectbox("Timestamp column", time_options,
                                  index=time_options.index(guesses["time"]) if guesses["time"] in time_options else 0,
                                  key="map_time")
        category_options = ["(none)"] + columns
        category_col = col4.selectbox("Category column (optional)", category_options,
                                      index=category_options.index(guesses["category"])
                                      if guesses["category"] in category_options else 0,
                                      key="map_category")

        st.subheader("Cleaning")
        c1, c2, c3, c4 = st.columns(4)
        max_clicks = c1.number_input("Max clicks kept (session-level sample)", 10_000, 3_000_000, 200_000,
                                     step=50_000)
        min_item_clicks = c2.number_input("Minimum clicks per item", 1, 50, 1)
        min_session_len = c3.number_input("Minimum clicks per session", 1, 50, 2)
        drop_duplicates = c4.checkbox("Remove exact duplicates", value=True)

        if st.button("Build sessions", type="primary", key="build_sessions"):
            with st.spinner("Cleaning the log and building sessions ..."):
                try:
                    prepared = prepare_click_log(
                        frame, session_col, item_col,
                        None if time_col == "(none)" else time_col,
                        None if category_col == "(none)" else category_col,
                        int(max_clicks), int(min_item_clicks), int(min_session_len),
                        drop_duplicates, SEED)
                    sessions = session_features(prepared["clicks"])
                    split = chronological_split(sessions)
                    st.session_state["rec"] = {"prepared": prepared, "sessions": sessions, "split": split,
                                               "mapping": {"session": session_col, "item": item_col,
                                                           "time": time_col, "category": category_col}}
                    st.session_state["rec_results"] = None
                except Exception as exc:
                    st.error(f"Could not build sessions: {exc}")

        rec = st.session_state.get("rec")
        if rec:
            stats = rec["prepared"]["stats"]
            st.markdown("**Cleaning summary**")
            metrics = st.columns(6)
            metrics[0].metric("Clicks used", fmt_int(stats["clicks"]))
            metrics[1].metric("Sessions", fmt_int(stats["sessions"]))
            metrics[2].metric("Items", fmt_int(stats["items"]))
            metrics[3].metric("Categories", fmt_int(stats["categories"]))
            metrics[4].metric("Duplicates removed", fmt_int(stats["rows_duplicate"]))
            metrics[5].metric("Missing-key rows", fmt_int(stats["rows_missing_keys"]))
            detail = pd.DataFrame({
                "Step": ["Rows in the loaded file", "Rows removed: missing session/item",
                         "Rows removed: unparsable timestamp", "Rows removed: duplicates",
                         "Rows after cleaning", "Sessions sampled", "Single-click sessions kept"],
                "Value": [fmt_int(stats["raw_rows"]), fmt_int(stats["rows_missing_keys"]),
                          fmt_int(stats["rows_bad_timestamp"]), fmt_int(stats["rows_duplicate"]),
                          fmt_int(stats["rows_after_cleaning"]), fmt_int(stats.get("sampled_sessions", stats["sessions"])),
                          fmt_int(stats["single_click_sessions"])],
            })
            st.dataframe(detail, hide_index=True)
            st.dataframe(rec["prepared"]["clicks"].head(10), hide_index=True)
            download_frame(rec["prepared"]["clicks"], "Download cleaned clicks (CSV)", "cleaned_clicks.csv",
                           "dl_clean_clicks")
            used = rec["mapping"]
            st.caption(f"Sessions built with: session = {used['session']} · item = {used['item']} · "
                       f"timestamp = {used['time']} · category = {used['category']}")
            if not stats["has_time"]:
                st.info("No timestamp column was mapped, so session order follows the file order and the "
                        "time-based charts are disabled.")
        else:
            st.info("Map the columns and press **Build sessions** to start.")

    rec = st.session_state.get("rec")
    if rec is None:
        for tab in tabs[1:]:
            with tab:
                st.info("Build the sessions in tab 1 first.")
        return

    clicks = rec["prepared"]["clicks"]
    sessions = rec["sessions"]
    split = rec["split"]
    stats = rec["prepared"]["stats"]
    item_map = rec["prepared"]["item_map"]
    reverse_items = dict(zip(item_map["item_idx"], item_map["item_raw"]))

    with tabs[1]:
        st.subheader("Exploratory analysis of the click log")
        overview = st.columns(4)
        overview[0].metric("Average session length", f"{sessions['session_length'].mean():.2f}")
        overview[1].metric("Median session length", f"{sessions['session_length'].median():.0f}")
        overview[2].metric("Repeat clicks (%)",
                           f"{100 * sessions['repeated_clicks'].sum() / max(1, sessions['session_length'].sum()):.1f}%")
        overview[3].metric("Items in catalogue", fmt_int(len(item_map)))

        figure, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].hist(sessions["session_length"].clip(upper=40), bins=40, color="#2b6cb0")
        axes[0].set_title("Session length distribution")
        axes[0].set_xlabel("Clicks per session (clipped at 40)")
        axes[0].set_ylabel("Sessions")
        axes[1].hist(sessions["duration_sec"].clip(upper=sessions["duration_sec"].quantile(0.99)), bins=40,
                     color="#319795")
        axes[1].set_title("Session duration distribution")
        axes[1].set_xlabel("Seconds (clipped at the 99th percentile)")
        st.pyplot(figure)
        download_png(figure, "Download figure (PNG)", "session_distributions.png", "dl_fig_sessions")

        if stats["has_time"]:
            timeline = clicks.copy()
            timeline["hour"] = timeline["ts"].dt.hour
            timeline["weekday"] = timeline["ts"].dt.day_name()
            figure, axes = plt.subplots(1, 2, figsize=(13, 4))
            timeline["hour"].value_counts().sort_index().plot(kind="bar", ax=axes[0], color="#805ad5")
            axes[0].set_title("Clicks by hour (UTC)")
            axes[0].set_xlabel("Hour")
            weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            timeline["weekday"].value_counts().reindex(weekday_order).plot(kind="bar", ax=axes[1],
                                                                          color="#dd6b20")
            axes[1].set_title("Clicks by weekday")
            st.pyplot(figure)
            download_png(figure, "Download figure (PNG)", "clicks_by_time.png", "dl_fig_time")

        top_items = clicks["item_raw"].value_counts().head(20)
        same_session = clicks["session_id"].values[:-1] == clicks["session_id"].values[1:]
        pairs = pd.DataFrame({"from": clicks["item_raw"].values[:-1][same_session],
                              "to": clicks["item_raw"].values[1:][same_session]})
        top_pairs = pairs.value_counts().head(20)
        figure, axes = plt.subplots(1, 2, figsize=(14, 4.6))
        axes[0].barh(top_items.index[::-1].astype(str), top_items.values[::-1], color="#2b6cb0")
        axes[0].set_title("Top 20 most clicked items")
        axes[0].set_xlabel("Clicks")
        labels = [f"{a} > {b}" for a, b in top_pairs.index[::-1]]
        axes[1].barh(labels, top_pairs.values[::-1], color="#38a169")
        axes[1].set_title("Top 20 consecutive item pairs")
        axes[1].tick_params(axis="y", labelsize=7)
        st.pyplot(figure)
        download_png(figure, "Download figure (PNG)", "top_items_pairs.png", "dl_fig_items")

        st.markdown("**Session-level statistics**")
        st.dataframe(sessions[["session_length", "unique_items", "duration_sec", "avg_gap_sec",
                               "repeated_clicks"]].describe().round(2))
        corr = sessions[["session_length", "unique_items", "duration_sec", "avg_gap_sec",
                         "repeated_clicks"]].corr()
        figure, axis = plt.subplots(figsize=(6, 4.5))
        image = axis.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        axis.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=8)
        axis.set_yticks(range(len(corr)), corr.columns, fontsize=8)
        for i in range(len(corr)):
            for j in range(len(corr)):
                axis.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
        axis.set_title("Session feature correlation")
        figure.colorbar(image, shrink=0.8)
        st.pyplot(figure)
        download_png(figure, "Download figure (PNG)", "session_correlation.png", "dl_fig_corr")
        download_frame(sessions.reset_index(), "Download session features (CSV)", "session_features.csv",
                       "dl_sessions")

    with tabs[2]:
        st.subheader("Preprocessing")
        st.markdown("**Label encoding of items** (1..N, so 0 can stay reserved for padding)")
        st.dataframe(item_map.head(10), hide_index=True)
        download_frame(item_map, "Download item mapping (CSV)", "item_mapping.csv", "dl_item_map")

        st.markdown("**Session features and the chronological split**")
        split_summary = pd.DataFrame({
            "Split": ["Train (70%)", "Validation (15%)", "Test (15%)"],
            "Sessions": [len(split["train"]), len(split["validation"]), len(split["test"])],
            "First session starts": [split["train"]["start_time"].min(), split["validation"]["start_time"].min(),
                                     split["test"]["start_time"].min()],
            "Last session starts": [split["train"]["start_time"].max(), split["validation"]["start_time"].max(),
                                    split["test"]["start_time"].max()],
        })
        st.dataframe(split_summary, hide_index=True)
        overlap = (set(split["train"]["session_id"]) & set(split["test"]["session_id"])) | \
                  (set(split["validation"]["session_id"]) & set(split["test"]["session_id"]))
        st.caption(f"Session overlap between splits: {len(overlap)} (must be 0). Sessions are split "
                   f"chronologically, so the test period is strictly later than training.")

        st.markdown("**Scaling (fit on training sessions only)**")
        scale_columns = ["session_length", "unique_items", "duration_sec", "avg_gap_sec", "repeated_clicks"]
        scaler = StandardScaler().fit(split["train"][scale_columns])
        scaled = scaler.transform(split["train"][scale_columns])
        scale_table = pd.DataFrame({
            "Feature": scale_columns,
            "Train mean": split["train"][scale_columns].mean().values,
            "Train std": split["train"][scale_columns].std().values,
            "Scaled mean": scaled.mean(axis=0),
            "Scaled std": scaled.std(axis=0),
        }).round(3)
        st.dataframe(scale_table, hide_index=True)

        st.markdown("**One-hot encoding of the category column**")
        categories = clicks["category"].value_counts().head(8)
        st.dataframe(pd.DataFrame({"Category": categories.index, "Clicks": categories.values}),
                     hide_index=True)
        onehot = pd.get_dummies(clicks["category"].head(5), prefix="category").astype(int)
        st.dataframe(pd.concat([clicks[["session_id", "item_raw", "category"]].head(5).reset_index(drop=True),
                                onehot.reset_index(drop=True)], axis=1), hide_index=True)

        st.markdown("**Item popularity imbalance (training clicks only)**")
        train_clicks = clicks[clicks["session_id"].isin(set(split["train"]["session_id"]))]
        counts = train_clicks["item_idx"].value_counts()
        top_share = counts.nlargest(max(1, int(len(counts) * 0.01))).sum() / max(1, len(train_clicks)) * 100
        imbalance = pd.DataFrame({
            "Measure": ["Training clicks", "Items in training", "Share of clicks from the top 1% of items",
                        "Items with 5 clicks or fewer"],
            "Value": [fmt_int(len(train_clicks)), fmt_int(len(counts)), f"{top_share:.2f}%",
                      fmt_int(int((counts <= 5).sum()))],
        })
        st.dataframe(imbalance, hide_index=True)
        st.caption("Class weights (1/sqrt(frequency)) are the right tool here; SMOTE would invent item ids "
                   "and break the session order.")
        preprocessed = clicks.merge(sessions.reset_index()[["session_id", "session_length", "unique_items",
                                                           "duration_sec", "repeated_clicks"]],
                                    on="session_id", how="left")
        download_frame(preprocessed.head(200_000), "Download preprocessed clicks (CSV)",
                       "preprocessed_clicks.csv", "dl_pre")

    with tabs[3]:
        st.subheader("One protocol for every method")
        st.caption("All methods rank the same candidates for the same sessions: top-25 training transitions "
                   "from the last prefix item, the items already in the prefix, the top-25 popular training "
                   "items and 100 random training items. The held-out target is never used to build the pool. "
                   "Targets outside the pool count as misses for everyone, and the ceiling is reported.")
        c1, c2, c3 = st.columns(3)
        n_train = c1.number_input("Training sessions sampled", 1_000, 60_000, 15_000, step=1_000)
        n_val = c2.number_input("Validation sessions", 200, 10_000, 3_000, step=500)
        n_test = c3.number_input("Test sessions", 200, 10_000, 3_000, step=500)
        model_names = st.multiselect("Models", [spec[0] for spec in MODEL_SPECS],
                                     default=[spec[0] for spec in MODEL_SPECS])
        gru_available = True
        try:
            import tensorflow  # noqa: F401
        except Exception:
            gru_available = False
        use_gru = st.checkbox("Add GRU4Rec (needs TensorFlow, slower)", value=False, disabled=not gru_available,
                              help="Install with: pip install tensorflow-cpu" if not gru_available else None)

        with st.expander("What each method does"):
            st.markdown("""
- **Baselines** — popularity (most clicked training items), item transition (how often the last item was
  followed by the candidate) and recent-item (prefers items already in the session).
- **Traditional ML rankers** — Logistic Regression, Decision Tree, KNN, Random Forest, Gradient Boosting
  and AdaBoost score each `(session, candidate)` pair from features that are available at prediction time:
  candidate popularity, transition frequency from the last item, whether the item is already in the
  session, its recency, and the session length and elapsed time. Hyperparameters are chosen on validation.
- **PrefixSpan** — mines frequent sequential patterns (up to length 3) from training sessions only and
  scores a candidate by the support of the pattern that predicts it, with a popularity fallback.
- **GRU4Rec** — a small GRU over the item sequence that outputs a softmax over the training vocabulary;
  items never seen in training fall back to popularity. Optional, needs TensorFlow.
""")

        if st.button("Run the comparison", type="primary", key="run_models"):
            progress = st.progress(0.0, text="Starting")
            started = time.time()
            try:
                results = run_comparison(clicks, sessions, split, stats, item_map,
                                         int(n_train), int(n_val), int(n_test), model_names, use_gru,
                                         SEED, progress)
                results["wall_seconds"] = time.time() - started
                st.session_state["rec_results"] = results
                progress.empty()
            except Exception as exc:
                st.error(f"The comparison failed: {exc}")
                progress.empty()

        results = st.session_state.get("rec_results")
        if not results:
            st.info("Press **Run the comparison**. With the default sizes this takes about 1-3 minutes.")
            return

        timings = results["timings"]
        top = st.columns(4)
        top[0].metric("Methods compared", len(results["test"]))
        top[1].metric("Test pool ceiling", f"{100 * timings['test_coverage']:.1f}%")
        top[2].metric("Validation pool coverage", f"{100 * timings['val_coverage']:.1f}%")
        top[3].metric("Run time", f"{results.get('wall_seconds', 0):.0f}s")

        st.markdown("**Validation — used for model selection**")
        st.dataframe(results["validation"].round(4), hide_index=True)
        selected = results["selected_test"]
        if selected:
            st.success(f"Selected on validation Recall@10: **{results['selected_model']}**. On test it reaches "
                       f"Recall@10 = {selected.get('Recall@10', 0):.4f} "
                       f"(in-pool {selected.get('Recall@10 (in-pool)', 0):.4f}), "
                       f"MRR@10 = {selected.get('MRR@10', 0):.4f}, NDCG@10 = {selected.get('NDCG@10', 0):.4f}.")
        st.markdown("**Test — evaluated once under the frozen protocol**")
        st.dataframe(results["test"].round(4), hide_index=True)
        st.markdown("**Candidate pool coverage**")
        st.dataframe(results["coverage"].round(2), hide_index=True)

        plot_table = results["test"].iloc[::-1]
        figure, axes = plt.subplots(2, 2, figsize=(14, 9))
        axes[0, 0].barh(plot_table["Model"], plot_table["Recall@10"], color="#2b6cb0")
        axes[0, 0].axvline(timings["test_coverage"], color="#c53030", linestyle="--", linewidth=1.2,
                           label=f"pool ceiling ({100 * timings['test_coverage']:.1f}%)")
        axes[0, 0].set_title("Test Recall@10 (shared candidate pool)")
        axes[0, 0].legend(fontsize=8, loc="lower right")
        axes[0, 1].barh(plot_table["Model"], plot_table["MRR@10"], color="#319795")
        axes[0, 1].set_title("Test MRR@10")
        axes[1, 0].barh(plot_table["Model"], plot_table["Coverage@10"], color="#805ad5")
        axes[1, 0].set_title("Test catalogue Coverage@10")
        axes[1, 1].barh(plot_table["Model"], plot_table["Training Time (s)"], color="#dd6b20")
        axes[1, 1].set_title("Training time (seconds)")
        for axis in axes.ravel():
            axis.tick_params(axis="y", labelsize=8)
        plt.tight_layout()
        st.pyplot(figure)
        download_png(figure, "Download comparison figure (PNG)", "model_comparison.png", "dl_fig_models")

        st.markdown("**New-item sensitivity** (same protocol, already-seen items excluded for every method)")
        st.caption(f"{100 * timings['repeat_share_test']:.1f}% of the sampled test sessions repeat an item "
                   f"that is already in the prefix; those sessions are left out of this variant instead of "
                   f"being scored as automatic misses.")
        if len(results["sensitivity"]):
            st.dataframe(results["sensitivity"].round(4), hide_index=True)

        if len(results["classification"]):
            st.markdown("**Diagnostic classification metrics** (balanced 1:5 sample, not the evaluation protocol)")
            st.dataframe(results["classification"].drop(columns=["Confusion Matrix"]).round(4),
                         hide_index=True)

        if results["feature_importance"] is not None:
            st.markdown("**What the tree models rely on**")
            importance = results["feature_importance"]
            figure, axis = plt.subplots(figsize=(8, 4))
            axis.barh(importance["Feature"][::-1], importance["Importance"][::-1], color="#38a169")
            axis.set_title("Candidate feature importance")
            st.pyplot(figure)
            download_png(figure, "Download figure (PNG)", "feature_importance.png", "dl_fig_imp")

        st.markdown("**Top-10 lists for three held-out test sessions**")
        st.dataframe(results["examples"], hide_index=True)

        st.markdown("**Inspect one session**")
        test_sessions = list(results["test_targets"].keys())
        chosen = st.selectbox("Test session", test_sessions, format_func=lambda s: f"session {s}",
                              key="inspect_session")
        prefix = results["test_prefixes"][chosen]
        target = results["test_targets"][chosen]
        st.write("Prefix:", " > ".join(str(reverse_items.get(int(i), i)) for i in prefix))
        st.write("Actual next item:", str(reverse_items.get(target, target)))
        rows = []
        for name, scores in results["test_scores"].items():
            recs = rank_from_scores({chosen: scores[chosen]}, results["test_pool"],
                                    {chosen: set(prefix)})
            top_items = [str(reverse_items.get(int(i), i)) for i in recs[chosen]]
            rows.append({"Method": name, "Top-10 recommendation": ", ".join(top_items),
                         "Hit@10": "yes" if target in recs[chosen] else "no"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("The test period was inspected during development of the notebook this app mirrors; treat "
                   "these numbers as a frozen, documented evaluation, not an untouched holdout.")

    with tabs[4]:
        st.subheader("Export")
        results = st.session_state.get("rec_results")
        if results:
            download_frame(results["validation"].round(6), "Validation comparison (CSV)",
                           "validation_comparison.csv", "dl_val")
            download_frame(results["test"].round(6), "Test comparison (CSV)", "test_comparison.csv", "dl_test")
            download_frame(results["coverage"].round(4), "Pool coverage (CSV)", "pool_coverage.csv", "dl_cov")
            download_frame(results["sensitivity"].round(6), "New-item sensitivity (CSV)",
                           "new_item_sensitivity.csv", "dl_sens")
            download_frame(results["examples"], "Top-10 examples (CSV)", "top10_examples.csv", "dl_ex")
            summary = dict(results["timings"])
            summary["selected_model"] = results["selected_model"]
            summary["selected_test_metrics"] = {k: float(v) for k, v in results["selected_test"].items()
                                                if isinstance(v, (int, float))}
            st.download_button("Run summary (JSON)", json.dumps(summary, indent=2, default=str).encode(),
                               file_name="run_summary.json", mime="application/json", key="dl_summary")
            bundle = {"selected_model": results["selected_model"], "scaler": results["scaler"],
                      "models": results["fitted_models"], "timings": results["timings"],
                      "item_map": results["item_map"]}
            st.download_button("Trained models (pickle)", pickle.dumps(bundle),
                               file_name="recommender_models.pkl", key="dl_models")
        else:
            st.info("Run the comparison first to export the result tables.")
        st.markdown("**Data exports**")
        download_frame(clicks, "Cleaned clicks (CSV)", "cleaned_clicks.csv", "dl_exp_clicks")
        download_excel(clicks.head(200_000), "Cleaned clicks (Excel)", "cleaned_clicks.xlsx", "dl_exp_xlsx")
        download_frame(sessions.reset_index(), "Session features (CSV)", "session_features.csv", "dl_exp_sessions")


# --------------------------------------------------------------------------- #
# app: general tabular workflow
# --------------------------------------------------------------------------- #
def general_ui(frame: pd.DataFrame):
    profile = profile_frame(frame)
    tabs = st.tabs(["1 · Overview", "2 · Cleaning", "3 · EDA", "4 · Visualisation",
                    "5 · Preprocessing", "6 · Modelling", "7 · Export"])

    with tabs[0]:
        st.subheader("Dashboard")
        st.caption("Key figures for the file loaded in this session.")
        metrics = st.columns(4)
        metrics[0].metric("Rows", fmt_int(frame.shape[0]))
        metrics[1].metric("Columns", fmt_int(frame.shape[1]))
        metrics[2].metric("Numeric columns", len(profile["numeric"]))
        metrics[3].metric("Categorical columns", len(profile["categorical"]))
        metrics_two = st.columns(2)
        metrics_two[0].metric("Missing cells", f"{100 * frame.isna().to_numpy().mean():.2f}%")
        metrics_two[1].metric("Duplicate rows", fmt_int(int(frame.duplicated().sum())))
        st.markdown("**Columns, types and missing values**")
        st.dataframe(profile["missing"], hide_index=True)
        st.markdown("**First rows**")
        st.dataframe(frame.head(10))
        st.markdown("**Last rows**")
        st.dataframe(frame.tail(5))
        if profile["numeric"]:
            st.markdown("**Descriptive statistics (numeric)**")
            st.dataframe(frame[profile["numeric"]].describe().T.round(3))
        st.markdown("**Categorical summary**")
        summary_rows = []
        for column in profile["categorical"][:30]:
            counts = frame[column].value_counts(dropna=True)
            summary_rows.append({"Column": column, "Unique": int(counts.size),
                                 "Most frequent": str(counts.index[0]) if counts.size else "",
                                 "Top frequency": int(counts.iloc[0]) if counts.size else 0})
        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True)
        download_frame(profile["missing"], "Download data dictionary (CSV)", "data_dictionary.csv", "dl_dict")

    with tabs[1]:
        st.subheader("Cleaning")
        left, right = st.columns(2)
        drop_duplicates = left.checkbox("Remove duplicate rows", value=True)
        drop_constant = left.checkbox("Drop constant columns", value=True)
        strip_text = left.checkbox("Trim text and treat empty strings as missing", value=True)
        outlier_action = right.selectbox("Outlier handling (IQR)", ["keep", "clip", "remove"])
        outlier_factor = right.slider("IQR factor", 1.0, 5.0, 1.5, 0.5)
        outlier_columns = right.multiselect("Outlier columns", profile["numeric"],
                                            default=profile["numeric"][:5])

        st.markdown("**Missing values**")
        missing_columns = [c for c in frame.columns if frame[c].isna().any()][:20]
        strategies = {}
        if missing_columns:
            strategy_columns = st.columns(3)
            for index, column in enumerate(missing_columns):
                options = ["keep", "drop rows", "drop column", "mode", "constant"]
                if pd.api.types.is_numeric_dtype(frame[column]):
                    options = ["keep", "drop rows", "drop column", "mean", "median", "zero"]
                default = "median" if "median" in options else "mode"
                strategies[column] = strategy_columns[index % 3].selectbox(
                    f"{column} ({frame[column].isna().mean() * 100:.1f}% missing)", options,
                    index=options.index(default), key=f"miss_{column}")
        else:
            st.caption("No missing values in the loaded data.")

        if st.button("Apply cleaning", type="primary", key="apply_clean"):
            cleaned, log = clean_frame(frame, drop_duplicates, drop_constant, strip_text, strategies,
                                       outlier_action, outlier_columns, outlier_factor)
            st.session_state["gen_frame"] = cleaned
            st.session_state["gen_log"] = log
        if st.session_state.get("gen_frame") is not None:
            st.success("Cleaning applied.")
            for line in st.session_state.get("gen_log", []):
                st.write(f"- {line}")
            cleaned = st.session_state["gen_frame"]
            st.dataframe(cleaned.head(10))
            download_frame(cleaned, "Download cleaned data (CSV)", "cleaned_data.csv", "dl_gen_clean")
            download_excel(cleaned, "Download cleaned data (Excel)", "cleaned_data.xlsx", "dl_gen_clean_x")

        st.markdown("**Data quality report**")
        st.caption(f"{int(frame.duplicated().sum()):,} duplicate rows in the file as loaded. "
                   "The table below is built from the file as loaded, before any cleaning is applied.")
        if st.button("Build the data quality report", key="build_quality"):
            st.session_state["gen_quality"] = quality_report(frame)
        quality = st.session_state.get("gen_quality")
        if quality is not None:
            st.dataframe(quality, hide_index=True)
            download_frame(quality, "Download data quality report (CSV)", "data_quality_report.csv",
                           "dl_quality")

    working = st.session_state.get("gen_frame")
    working = frame if working is None else working
    working_profile = profile_frame(working)

    with tabs[2]:
        st.subheader("Exploratory data analysis")
        if working_profile["numeric"]:
            st.markdown("**Numeric summary**")
            st.dataframe(working[working_profile["numeric"]].describe().T.round(3))
        st.markdown("**Group by and aggregate**")
        group_column = st.selectbox("Group by", working.columns, key="group_col")
        if working_profile["numeric"]:
            value_column = st.selectbox("Value column", working_profile["numeric"], key="value_col")
            aggregation = st.selectbox("Aggregation", ["mean", "sum", "count", "median", "max", "min"],
                                       key="agg")
            grouped = working.groupby(group_column, dropna=False)[value_column].agg(aggregation)
            grouped = grouped.sort_values(ascending=False).head(20)
            st.dataframe(grouped.rename(f"{aggregation} of {value_column}").reset_index(),
                         hide_index=True)
            figure, axis = plt.subplots(figsize=(10, 4))
            axis.bar(grouped.index.astype(str), grouped.values, color="#2b6cb0")
            axis.set_title(f"{aggregation.title()} of {value_column} by {group_column}")
            axis.tick_params(axis="x", rotation=45, labelsize=8)
            st.pyplot(figure)
            download_png(figure, "Download figure (PNG)", "groupby.png", "dl_fig_group")
        if len(working_profile["numeric"]) >= 2:
            st.markdown("**Correlation**")
            correlation = working[working_profile["numeric"]].corr(numeric_only=True)
            figure, axis = plt.subplots(figsize=(min(12, 0.6 * len(correlation) + 4),
                                                 min(10, 0.6 * len(correlation) + 3)))
            image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
            axis.set_xticks(range(len(correlation)), correlation.columns, rotation=45, ha="right", fontsize=8)
            axis.set_yticks(range(len(correlation)), correlation.columns, fontsize=8)
            axis.set_title("Correlation heatmap")
            figure.colorbar(image, shrink=0.8)
            st.pyplot(figure)
            download_png(figure, "Download figure (PNG)", "correlation.png", "dl_fig_corr_gen")
            download_frame(correlation.round(3).reset_index(), "Download correlation matrix (CSV)",
                           "correlation.csv", "dl_corr")

    with tabs[3]:
        st.subheader("Visualisation builder")
        chart_type = st.selectbox("Chart type", ["Histogram", "Bar chart", "Box plot", "Scatter plot",
                                                 "Line chart", "Pie chart", "Count plot"])
        numeric = working_profile["numeric"]
        categorical = working_profile["categorical"] + working_profile["text"]
        figure, axis = plt.subplots(figsize=(10, 4.5))
        try:
            if chart_type == "Histogram" and numeric:
                column = st.selectbox("Column", numeric, key="viz_hist")
                bins = st.slider("Bins", 5, 100, 30)
                axis.hist(working[column].dropna(), bins=bins, color="#2b6cb0")
                axis.set_title(f"Histogram of {column}")
                axis.set_xlabel(column)
                axis.set_ylabel("Frequency")
            elif chart_type in ("Bar chart", "Count plot"):
                column = st.selectbox("Category column", list(working.columns), key="viz_bar")
                counts = working[column].astype(str).value_counts().head(20)
                axis.bar(counts.index, counts.values, color="#319795")
                axis.set_title(f"Top categories of {column}")
                axis.tick_params(axis="x", rotation=45, labelsize=8)
            elif chart_type == "Box plot" and numeric:
                column = st.selectbox("Numeric column", numeric, key="viz_box")
                group = st.selectbox("Group by (optional)", ["(none)"] + categorical, key="viz_box_group")
                if group == "(none)":
                    axis.boxplot(working[column].dropna())
                    axis.set_title(f"Box plot of {column}")
                else:
                    top_groups = working[group].astype(str).value_counts().head(8).index
                    data = [working.loc[working[group].astype(str) == g, column].dropna() for g in top_groups]
                    axis.boxplot(data, labels=list(top_groups))
                    axis.set_title(f"{column} by {group}")
                    axis.tick_params(axis="x", rotation=45, labelsize=8)
            elif chart_type == "Scatter plot" and len(numeric) >= 2:
                x_column = st.selectbox("X", numeric, key="viz_x")
                y_column = st.selectbox("Y", numeric, index=1, key="viz_y")
                axis.scatter(working[x_column], working[y_column], s=10, alpha=0.6, color="#805ad5")
                axis.set_title(f"{y_column} vs {x_column}")
                axis.set_xlabel(x_column)
                axis.set_ylabel(y_column)
            elif chart_type == "Line chart":
                y_column = st.selectbox("Value column", numeric or list(working.columns), key="viz_line")
                axis.plot(working[y_column].values, color="#dd6b20")
                axis.set_title(f"Line chart of {y_column}")
                axis.set_xlabel("Row index")
            elif chart_type == "Pie chart":
                column = st.selectbox("Category column", list(working.columns), key="viz_pie")
                counts = working[column].astype(str).value_counts().head(8)
                axis.pie(counts.values, labels=counts.index, autopct="%1.1f%%")
                axis.set_title(f"Share of {column}")
            else:
                st.info("Pick a chart that matches the columns in this dataset.")
            st.pyplot(figure)
            download_png(figure, "Download figure (PNG)", "chart.png", "dl_fig_chart")
        except Exception as exc:
            st.error(f"Could not draw that chart: {exc}")

    with tabs[4]:
        st.subheader("Preprocessing and model setup")
        target = st.selectbox("Target column", ["(none)"] + list(working.columns), key="target")
        features_default = [c for c in working.columns if c != target]
        features = st.multiselect("Feature columns", features_default, default=features_default[:12],
                                  key="features")
        high_cardinality = [c for c in features if working[c].nunique(dropna=True) > 50]
        if high_cardinality:
            st.warning("These columns have more than 50 distinct values and are one-hot encoded, which can be "
                       "very slow on a large file: " + ", ".join(map(str, high_cardinality[:6])) + ".")
        selection = st.selectbox("Feature selection", ["None", "SelectKBest"], key="feature_select")
        select_k = len(features)
        if selection == "SelectKBest":
            if len(features) >= 3:
                select_k = st.slider("Keep how many features", 2, len(features),
                                     min(10, len(features)), key="select_k")
            else:
                st.caption("Select at least three features to use SelectKBest.")
        task = "clustering"
        if target != "(none)":
            target_series = working[target].dropna()
            unique = target_series.nunique()
            suggested = "classification" if (unique <= 20 or not pd.api.types.is_numeric_dtype(target_series)) \
                else "regression"
            task = st.radio("Task", ["classification", "regression"], index=0 if suggested == "classification" else 1,
                            horizontal=True, key="task")
        else:
            st.info("No target selected: the modelling tab will run clustering.")
        scale = st.checkbox("Scale numeric features (StandardScaler)", value=True)
        encoding = st.selectbox("Categorical encoding", ["One-hot", "Label"], key="encoding")
        balance = st.checkbox("Balance class weights (classification only)", value=False, key="balance")
        test_size = st.slider("Test size", 0.1, 0.5, 0.2, 0.05)
        st.caption("Categorical features are one-hot encoded, numeric features are median-imputed, and the "
                   "split is stratified for classification when every class has at least two rows.")

        st.markdown("**Automatic feature engineering**")
        st.caption("Adds calendar parts for date columns and ratio and difference columns for the three "
                   "most correlated numeric pairs. Nothing is added to the working data until you apply it.")
        if st.button("Generate features automatically", key="auto_fe"):
            engineered, added = auto_feature_frame(
                working, [target] if target != "(none)" else [])
            st.session_state["gen_engineered"] = engineered
            st.session_state["gen_engineered_added"] = added
        engineered = st.session_state.get("gen_engineered")
        if engineered is not None:
            added = st.session_state.get("gen_engineered_added", [])
            if added:
                st.dataframe(engineered[added].head(10))
                download_frame(engineered[added], "Download generated features (CSV)",
                               "generated_features.csv", "dl_auto_fe")
                if st.button("Use the engineered frame as the working data", key="use_auto_fe"):
                    st.session_state["gen_frame"] = engineered
                    st.success("The engineered frame is now the working data.")
            else:
                st.info("No date columns and no numeric pairs were found to engineer from.")

    with tabs[5]:
        st.subheader("Modelling")
        target = st.session_state.get("target", "(none)")
        features = st.session_state.get("features", [])
        task = st.session_state.get("task", "clustering")
        scale = st.session_state.get("scale", True)
        test_size = st.session_state.get("test_size", 0.2)
        selection = st.session_state.get("feature_select", "None")
        select_k = st.session_state.get("select_k", len(features))
        encoding = st.session_state.get("encoding", "One-hot")
        balance = st.session_state.get("balance", False)
        if not features:
            st.info("Choose the target and features in the Preprocessing tab first.")
        elif target == "(none)":
            algorithm = st.selectbox("Clustering algorithm", ["K-Means", "DBSCAN", "Agglomerative"])
            n_clusters = st.slider("Clusters", 2, 10, 3)
            eps = st.slider("DBSCAN eps", 0.1, 5.0, 0.7, 0.1)
            min_samples = st.slider("DBSCAN min samples", 2, 30, 5)
            numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(working[c])]
            chosen_features = st.multiselect("Numeric features for clustering", numeric_features,
                                             default=numeric_features[:6])
            if st.button("Run clustering", type="primary", key="run_cluster") and len(chosen_features) >= 2:
                result = run_clustering(working, chosen_features, algorithm, n_clusters, eps, min_samples, scale)
                st.metric("Silhouette score", f"{result['silhouette']:.3f}")
                st.metric("Davies-Bouldin index", f"{result['davies']:.3f}")
                st.dataframe(result["counts"].rename("rows").reset_index().rename(columns={"index": "cluster"}),
                             hide_index=True)
                figure, axis = plt.subplots(figsize=(7, 5))
                scatter = axis.scatter(result["x"][:, 0], result["x"][:, 1], c=result["labels"], cmap="tab10", s=14)
                axis.set_title(f"{algorithm} clusters")
                axis.set_xlabel(chosen_features[0])
                axis.set_ylabel(chosen_features[1])
                figure.colorbar(scatter, label="cluster")
                st.pyplot(figure)
                download_png(figure, "Download figure (PNG)", "clusters.png", "dl_fig_cluster")
        else:
            if task == "classification":
                options = ["Logistic Regression", "Decision Tree", "Random Forest", "KNN", "Naive Bayes",
                           "SVM", "Gradient Boosting", "Ensemble: Soft Voting", "Ensemble: Stacking"]
            else:
                options = ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting",
                           "Ensemble: Voting Regressor"]
            chosen_models = st.multiselect("Models", options, default=options[:3])
            tune = st.checkbox("Tune hyperparameters (GridSearchCV, cv=3)", value=False, key="tune_models")
            if tune:
                st.caption("Small grids, three folds, on the training split only. Above 20,000 training rows "
                           "the search runs on a 20,000-row sample of it.")
            if st.button("Train and evaluate", type="primary", key="run_general"):
                with st.spinner("Training ..."):
                    try:
                        outcome = general_model_run(working, target, task, features, chosen_models,
                                                    test_size, scale, selection=selection,
                                                    select_k=select_k, tune=tune, encoding=encoding,
                                                    balance=balance)
                        st.session_state["gen_results"] = outcome
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")
            outcome = st.session_state.get("gen_results")
            if outcome:
                st.markdown("**Model comparison**")
                st.dataframe(outcome["table"].round(4), hide_index=True)
                if outcome.get("best_params"):
                    st.markdown("**Tuned parameters**")
                    st.dataframe(pd.DataFrame([{"Model": key, "Best parameters": str(value)}
                                               for key, value in outcome["best_params"].items()]),
                                 hide_index=True)
                download_frame(outcome["table"].round(6), "Download metrics (CSV)", "model_metrics.csv",
                               "dl_metrics")
                best = outcome["table"].iloc[0]["Model"] if len(outcome["table"]) else None
                if best:
                    st.success(f"Best model on the held-out split by {outcome['metric']}: **{best}**.")
                    predictions = outcome["predictions"][best]
                    y_test = outcome["y_test"]
                    if task == "classification":
                        labels = sorted(pd.Series(y_test).dropna().unique())
                        matrix = confusion_matrix(y_test, predictions, labels=labels)
                        figure, axis = plt.subplots(figsize=(5, 4))
                        image = axis.imshow(matrix, cmap="Blues")
                        axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
                        axis.set_yticks(range(len(labels)), labels, fontsize=8)
                        for i in range(len(labels)):
                            for j in range(len(labels)):
                                axis.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=8)
                        axis.set_title(f"Confusion matrix — {best}")
                        axis.set_xlabel("Predicted")
                        axis.set_ylabel("Actual")
                        figure.colorbar(image, shrink=0.8)
                        st.pyplot(figure)
                        download_png(figure, "Download figure (PNG)", "confusion_matrix.png", "dl_fig_cm")
                        if len(labels) == 2:
                            pipeline = outcome["fitted"][best]
                            probabilities = pipeline.predict_proba(outcome["x_test"])[:, 1]
                            fpr, tpr, _ = roc_curve(pd.factorize(y_test)[0], probabilities)
                            figure, axis = plt.subplots(figsize=(5, 4))
                            axis.plot(fpr, tpr, color="#2b6cb0")
                            axis.plot([0, 1], [0, 1], linestyle="--", color="grey")
                            axis.set_title(f"ROC curve — {best}")
                            axis.set_xlabel("False positive rate")
                            axis.set_ylabel("True positive rate")
                            st.pyplot(figure)
                            download_png(figure, "Download figure (PNG)", "roc_curve.png", "dl_fig_roc")
                    else:
                        figure, axis = plt.subplots(figsize=(6, 5))
                        axis.scatter(y_test, predictions, s=12, alpha=0.6, color="#319795")
                        limits = [min(np.min(y_test), np.min(predictions)), max(np.max(y_test), np.max(predictions))]
                        axis.plot(limits, limits, linestyle="--", color="grey")
                        axis.set_title(f"Predicted vs actual — {best}")
                        axis.set_xlabel("Actual")
                        axis.set_ylabel("Predicted")
                        st.pyplot(figure)
                        download_png(figure, "Download figure (PNG)", "predicted_vs_actual.png", "dl_fig_pva")

                    pipeline = outcome["fitted"][best]
                    final_model = pipeline.named_steps["model"]
                    names = pipeline.named_steps["prep"].get_feature_names_out()
                    if "select" in pipeline.named_steps:
                        names = np.asarray(names)[pipeline.named_steps["select"].get_support()]
                    if hasattr(final_model, "feature_importances_"):
                        importance = pd.DataFrame({"Feature": names,
                                                   "Importance": final_model.feature_importances_}) \
                            .sort_values("Importance", ascending=False).head(15)
                        st.markdown("**Feature importance**")
                        st.dataframe(importance.round(4), hide_index=True)

                    st.markdown("**Predict on new data**")
                    new_file = st.file_uploader("Upload a file with the same feature columns", type=["csv", "xlsx"],
                                                key="predict_upload")
                    if new_file is not None:
                        new_data = cached_read_bytes(new_file.getvalue(), new_file.name, 200_000, "auto")
                        missing_features = [c for c in features if c not in new_data.columns]
                        if missing_features:
                            st.error(f"Missing columns: {', '.join(missing_features)}")
                        else:
                            predictions_new = pipeline.predict(new_data[features])
                            output = new_data.copy()
                            output["prediction"] = predictions_new
                            st.dataframe(output.head(20))
                            download_frame(output, "Download predictions (CSV)", "predictions.csv", "dl_preds")

        st.markdown("**Reuse a pipeline you saved earlier**")
        st.caption("Load a pickle exported from this app, score a new file with it, and skip training entirely.")
        saved_file = st.file_uploader("Saved pipeline (pickle)", type=["pkl", "pickle"], key="load_pickle")
        if saved_file is not None:
            bundle = None
            try:
                bundle = pickle.loads(saved_file.getvalue())
            except Exception as exc:
                st.error(f"Could not read that file: {exc}")
            if isinstance(bundle, dict) and bundle:
                st.success("Loaded " + str(len(bundle)) + " trained pipeline(s): " + ", ".join(map(str, bundle)))
                pick = st.selectbox("Pipeline", list(bundle), key="pick_pipeline")
                reuse_file = st.file_uploader("Data to score", type=["csv", "xlsx"], key="reuse_upload")
                if reuse_file is not None:
                    reuse_data = cached_read_bytes(reuse_file.getvalue(), reuse_file.name, 200_000, "auto")
                    saved_pipeline = bundle[pick]
                    needed = list(getattr(saved_pipeline, "feature_names_in_", []))
                    absent = [c for c in needed if c not in reuse_data.columns]
                    if absent:
                        st.error("Missing columns: " + ", ".join(map(str, absent)))
                    else:
                        try:
                            scored = reuse_data.copy()
                            scored["prediction"] = saved_pipeline.predict(
                                reuse_data[needed] if needed else reuse_data)
                            st.dataframe(scored.head(20))
                            download_frame(scored, "Download predictions (CSV)",
                                           "saved_pipeline_predictions.csv", "dl_saved_preds")
                        except Exception as exc:
                            st.error(f"Prediction failed: {exc}")

    with tabs[6]:
        st.subheader("Export")
        working = st.session_state.get("gen_frame", frame)
        download_frame(working, "Processed data (CSV)", "processed_data.csv", "dl_export_data")
        download_excel(working, "Processed data (Excel)", "processed_data.xlsx", "dl_export_xlsx")
        outcome = st.session_state.get("gen_results")
        if outcome:
            download_frame(outcome["table"].round(6), "Model metrics (CSV)", "model_metrics.csv", "dl_export_metrics")
            st.download_button("Trained pipeline (pickle)", pickle.dumps(outcome["fitted"]),
                               file_name="trained_models.pkl", key="dl_export_models")
        st.markdown("**Reports**")
        st.caption("Built from what this session actually computed: the loaded data, the cleaning log and the "
                   "model comparison. Anything not run in this session is marked as not run.")
        if st.button("Build the analysis report", key="build_report"):
            st.session_state["gen_report"] = build_report_text(
                st.session_state.get("gen_frame", frame), st.session_state.get("gen_results"),
                st.session_state.get("gen_log", []))
        report_text = st.session_state.get("gen_report")
        if report_text:
            st.download_button("Analysis report (Markdown)", report_text.encode("utf-8"),
                               file_name="analysis_report.md", mime="text/markdown", key="dl_report_md")
            st.download_button("Analysis report (PDF)", pdf_report_bytes(report_text, "Analysis report"),
                               file_name="analysis_report.pdf", mime="application/pdf",
                               key="dl_report_pdf")
            with st.expander("Preview the report"):
                st.text(report_text[:4000])
        st.caption("Every figure in this app also has its own PNG download button next to the chart.")


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(page_title="Session-Based Recommender & Data App", page_icon="🛒", layout="wide")
    st.title("Session-based next-item recommendation")
    st.caption("Cleaning, EDA, preprocessing and a fair comparison of 11 recommendation methods on any "
               "click log — plus a general analysis workspace for any tabular dataset.")

    with st.sidebar:
        mode = st.radio("Workflow", ["Session recommendation (click log)", "General tabular analysis"],
                        key="mode")
    frame, label = sidebar_data()

    if frame is None:
        st.markdown("""
**How to use it**

1. Upload a CSV or Excel file, load a file from this computer, or generate the synthetic demo log.
2. *Session recommendation*: map the session, item, timestamp and category columns, build the sessions,
   then run the comparison. Every method is scored on the same candidate pool for the same sessions.
3. *General tabular analysis*: profile, clean, explore, visualise, preprocess, train and export.

Large click logs such as the 1.48 GB YooChoose file should be loaded through **File path on this computer**
with a row cap, so the whole file is never held in memory.
""")
        st.stop()

    st.caption(f"{label} · {frame.shape[0]:,} rows × {frame.shape[1]} columns")
    with st.expander("Preview of the loaded data"):
        st.dataframe(frame.head(20))

    if mode.startswith("Session"):
        recommendation_ui(frame)
    else:
        general_ui(frame)


if __name__ == "__main__":
    main()
