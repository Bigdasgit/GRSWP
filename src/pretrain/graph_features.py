"""Build pressure views and graph features without loading a vision backbone."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.path import (
    ALL_DATA,
    EDGE_PREPROCESSOR_PATH,
    RF_FEATURE_IMPORTANCE_PATH,
    SPEC_COLUMNS,
    TRAIN_DATA,
)


def _elbow_from_similarity(sim_matrix, skip_ratio=0.001, max_pairs=1000000):
    """Rank distinct unordered tire pairs by decreasing similarity.

    Exclude self-pairs and skip the extreme upper tail before applying
    Kneedle. The threshold is the similarity at the knee, not its rank.
    """
    triu_idx = np.triu_indices(sim_matrix.shape[0], k=1)
    vals = sim_matrix[triu_idx]

    order = np.argsort(vals)[::-1]
    vals_sorted = vals[order]

    x_full = np.arange(1, len(vals_sorted) + 1)
    y_full = vals_sorted

    start_idx = int(len(y_full) * skip_ratio)

    x = x_full[start_idx:start_idx + max_pairs]
    y = y_full[start_idx:start_idx + max_pairs]

    if len(y) < 3 or not np.isfinite(y).all() or np.ptp(y) == 0:
        raise ValueError(
            "Elbow detection requires at least three finite pair scores with variation. "
            "Use --threshold with an explicit similarity for this graph."
        )
    from kneed import KneeLocator

    kneedle = KneeLocator(x, y, curve="convex", direction="decreasing")
    threshold = kneedle.knee_y

    if threshold is None or not np.isfinite(threshold):
        raise ValueError("No elbow detected. Set --threshold to an explicit similarity.")

    print(f"[INFO] Elbow index: {kneedle.knee}")
    print(f"[INFO] Elbow threshold: {threshold:.6f}")

    return float(threshold)


def _normalize_importances(importances, n_features):
    weights = np.asarray(importances, dtype=np.float64)
    if weights.shape != (n_features,):
        raise ValueError(f"Expected {n_features} feature weights, got shape {weights.shape}")
    total = weights.sum()
    if not np.isfinite(total) or total <= 0 or (weights < 0).any():
        raise ValueError("RF feature importances must be finite, nonnegative and have a positive sum")
    return weights / total


def compute_elbow_threshold(
    csv_path=ALL_DATA,
    importances=None,
    skip_ratio=0.001,
    max_pairs=1000000,
):
    df = pd.read_csv(csv_path)

    with open(SPEC_COLUMNS, "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]
    feature_cols = num_cols + cat_cols

    edge_pre = joblib.load(EDGE_PREPROCESSOR_PATH)

    # spec_feat is always identical within a GT Spec Name, so transforming one row per spec is enough
    spec_unique = df.drop_duplicates(subset="GT Spec Name")
    X_spec = edge_pre.transform(spec_unique[feature_cols])

    if hasattr(X_spec, "toarray"):
        X_spec = X_spec.toarray()
    else:
        X_spec = np.asarray(X_spec)

    spec_features = X_spec

    n_features = spec_features.shape[1]
    if importances is None:
        importances = np.load(RF_FEATURE_IMPORTANCE_PATH)

    importances = _normalize_importances(importances, n_features)

    X_weighted = spec_features * importances
    sim_matrix = cosine_similarity(X_weighted)

    threshold = _elbow_from_similarity(sim_matrix, skip_ratio=skip_ratio, max_pairs=max_pairs)

    return threshold, importances


def compute_feature_importance():
    """Fit both the graph feature transform and RF using training labels only."""
    df_train = pd.read_csv(TRAIN_DATA)

    with open(SPEC_COLUMNS, "r") as f:
        cols = json.load(f)
    num_cols = cols["numerical_cols"]
    cat_cols = cols["nominal_cols"]
    feature_cols = num_cols + cat_cols

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

    X_train = pre.fit_transform(df_train[feature_cols])

    rf = RandomForestRegressor(criterion='absolute_error',
                               random_state=42, n_jobs=-1)
    rf.fit(X_train, df_train["grip"])

    importances = rf.feature_importances_
    joblib.dump(pre, EDGE_PREPROCESSOR_PATH)
    np.save(RF_FEATURE_IMPORTANCE_PATH, importances)

    return pre, importances


def build_views_per_spec_binned_mean(spec, img_emb):
    """Return low, middle and high pressure views for a single tire spec.

    Split the pressure ranking before filtering missing embeddings. Each view
    averages concatenated image and standardized test-condition features.
    If a bin has no valid images, use the nearest available bin (lower on ties)
    so that a missing view never shifts another view into the anchor slot.
    """
    spec_sorted = spec.sort_values(by='Inflation Pressure').reset_index(drop=True)
    n = len(spec_sorted)

    if n == 0:
        raise ValueError("No valid data for this spec")

    views = [None] * 3

    # Extra rows go to the earlier bins when n is not divisible by three.
    chunks = np.array_split(np.arange(n), 3)

    for bin_id, chunk_indices in enumerate(chunks):
        if len(chunk_indices) == 0:
            continue

        chunk_feats = []
        for idx in chunk_indices:
            row = spec_sorted.iloc[idx]
            img_name = row["image_name"]
            if img_name in img_emb:
                img_feat = np.array(img_emb[img_name])
                cond_feat = np.array(row["cond_feat"])
                chunk_feats.append(np.concatenate([img_feat, cond_feat]))

        # mean aggregation
        if len(chunk_feats) > 0:
            views[bin_id] = np.mean(chunk_feats, axis=0)

    valid = [i for i, view in enumerate(views) if view is not None]
    if not valid:
        raise ValueError("No valid images for this spec")
    return [views[min(valid, key=lambda j: abs(j - i))] for i in range(3)]
