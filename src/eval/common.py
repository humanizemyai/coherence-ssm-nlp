"""Shared evaluation helpers (mirrors surprisal-arc's CV-AUC / nested-F / ΔCV-R² idioms)."""
from __future__ import annotations

import numpy as np


def cv_auc(X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 42) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return round(float(cross_val_score(pipe, X, y, cv=skf, scoring="roc_auc").mean()), 3)


def group_aucs(df, groups: dict, y, folds: int = 5, seed: int = 42) -> dict:
    """groups: {name: [columns]} -> {name: cv_auc}. NaNs/inf cleaned to 0."""
    out = {}
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return {"_skipped": "single_class", "n": int(len(y))}
    for name, cols in groups.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        X = np.nan_to_num(df[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
        out[name] = cv_auc(X, y, folds, seed)
    return out


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return round(float((a.mean() - b.mean()) / sp), 3) if sp > 1e-12 else 0.0


def spearman_cols(df, cols, target) -> dict:
    from scipy.stats import spearmanr
    out = {}
    t = np.asarray(target, float)
    for c in cols:
        if c not in df.columns:
            continue
        x = np.nan_to_num(df[c].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
        if np.std(x) < 1e-12:
            out[c] = 0.0
            continue
        rho, _ = spearmanr(x, t)
        out[c] = round(float(rho), 3)
    return out


def incremental_r2(df, base_cols, extra_cols, target, folds: int = 5, seed: int = 42) -> dict:
    """Does the extra block add over the baseline block? Nested-F + ΔCV-R² (regression target)."""
    import statsmodels.api as sm
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.preprocessing import StandardScaler

    base_cols = [c for c in base_cols if c in df.columns]
    extra_cols = [c for c in extra_cols if c in df.columns]
    y = np.asarray(target, float)

    def clean(cols):
        return np.nan_to_num(df[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)

    Xb = StandardScaler().fit_transform(clean(base_cols))
    Xe = StandardScaler().fit_transform(clean(extra_cols))
    kf = KFold(folds, shuffle=True, random_state=seed)
    r2b = float(cross_val_score(LinearRegression(), Xb, y, cv=kf, scoring="r2").mean())
    r2f = float(cross_val_score(LinearRegression(), np.hstack([Xb, Xe]), y, cv=kf, scoring="r2").mean())
    mb = sm.OLS(y, sm.add_constant(Xb)).fit()
    mf = sm.OLS(y, sm.add_constant(np.hstack([Xb, Xe]))).fit()
    F, p, _ = mf.compare_f_test(mb)
    return {"cv_r2_base": round(r2b, 4), "cv_r2_full": round(r2f, 4),
            "cv_r2_delta": round(r2f - r2b, 4), "F": round(float(F), 3), "p": float(p)}
