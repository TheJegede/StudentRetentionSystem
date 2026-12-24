"""Model utilities for student attrition prediction.

Split strategy: id_student determines train/val/test membership.
Same student cannot appear in both train and test across different course enrollments.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

KEY_COLS = ['code_module', 'code_presentation', 'id_student']


def make_student_splits(
    X: pd.DataFrame,
    y: pd.Series,
    all_ids: np.ndarray,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple:
    """Split by unique id_student so same student never spans train/test splits.

    Returns (X_train, X_val, X_test, y_train, y_val, y_test).
    X must have id_student as column or index level.
    all_ids: every id_student in studentInfo.csv, in file order. Shuffling the full list keeps
    the held-out students the same whichever rows the cohort filter removes.
    """
    X = X.reset_index() if isinstance(X.index, pd.MultiIndex) else X.copy()

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(all_ids)

    n = len(shuffled)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)

    test_ids = set(shuffled[:n_test])
    val_ids = set(shuffled[n_test:n_test + n_val])
    train_ids = set(shuffled[n_test + n_val:])

    train_mask = X['id_student'].isin(train_ids)
    val_mask = X['id_student'].isin(val_ids)
    test_mask = X['id_student'].isin(test_ids)

    feat_cols = [c for c in X.columns if c not in KEY_COLS]

    X_train = X.loc[train_mask, feat_cols].reset_index(drop=True)
    X_val   = X.loc[val_mask,   feat_cols].reset_index(drop=True)
    X_test  = X.loc[test_mask,  feat_cols].reset_index(drop=True)

    y_reset = y.reset_index(drop=True) if not isinstance(y, pd.Series) else y
    if len(y_reset) != len(X):
        y_reset = y.values

    y_train = pd.Series(y_reset).iloc[train_mask.values].reset_index(drop=True)
    y_val   = pd.Series(y_reset).iloc[val_mask.values].reset_index(drop=True)
    y_test  = pd.Series(y_reset).iloc[test_mask.values].reset_index(drop=True)

    print(f'Train: {len(X_train):,} rows ({y_train.mean()*100:.1f}% positive)')
    print(f'Val:   {len(X_val):,}   rows ({y_val.mean()*100:.1f}% positive)')
    print(f'Test:  {len(X_test):,}  rows ({y_test.mean()*100:.1f}% positive)')

    return X_train, X_val, X_test, y_train, y_val, y_test


def outreach_threshold(proba: np.ndarray, share: float) -> float:
    """Risk cut-off that flags the riskiest `share` of students (advisor outreach capacity)."""
    return round(float(np.quantile(proba, 1 - share)), 3)


def evaluate(model, X: pd.DataFrame, y: pd.Series, threshold: float) -> dict:
    """Return evaluation metrics dict at the given risk threshold."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        'f1_minority':  round(float(f1_score(y, pred)), 4),
        'roc_auc':      round(float(roc_auc_score(y, proba)), 4),
        'avg_precision': round(float(average_precision_score(y, proba)), 4),
        'precision':    round(float(precision_score(y, pred, zero_division=0)), 4),
        'recall':       round(float(recall_score(y, pred, zero_division=0)), 4),
        'fpr':          round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0, 4),
        'flagged_share': round(float(pred.mean()), 4),
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
    }


def compute_shap(model, X: pd.DataFrame) -> np.ndarray:
    """SHAP values (log-odds of withdrawal) for an XGBoost model, shape (n_rows, n_features)."""
    return shap.TreeExplainer(model).shap_values(X)


def top_shap_features(shap_values: np.ndarray, feature_names: list, n: int = 3) -> pd.DataFrame:
    """For each row, return top n features by |SHAP value| with direction.

    Returns DataFrame with columns: top_shap_feature_{1..n}, top_shap_value_{1..n}
    """
    rows = []
    for row_sv in shap_values:
        ranked = sorted(zip(feature_names, row_sv), key=lambda x: abs(x[1]), reverse=True)[:n]
        flat = {}
        for i, (feat, val) in enumerate(ranked, 1):
            flat[f'top_shap_feature_{i}'] = feat
            flat[f'top_shap_value_{i}'] = round(float(val), 4)
        rows.append(flat)
    return pd.DataFrame(rows)


def build_predictions_csv(
    model,
    X_full: pd.DataFrame,
    y_full: pd.Series,
    info: pd.DataFrame,
    threshold: float,
    save_path: str | Path = 'data/output/predictions.csv',
) -> pd.DataFrame:
    """Write risk score, labels, top-3 SHAP and demographics for every student-module pair.

    Scores are out-of-fold: each student is scored and explained by a copy of `model` that never
    saw them, so dashboard metrics are not inflated by training rows.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    feat_cols = [c for c in X_full.columns if c not in KEY_COLS]
    X, y = X_full[feat_cols], y_full.to_numpy()
    proba, shap_vals = np.zeros(len(X)), np.zeros(X.shape)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fit_idx, score_idx in folds.split(X, y, groups=X_full['id_student']):
        fold_model = clone(model).fit(X.iloc[fit_idx], y[fit_idx])
        proba[score_idx] = fold_model.predict_proba(X.iloc[score_idx])[:, 1]
        shap_vals[score_idx] = compute_shap(fold_model, X.iloc[score_idx])

    out = X_full[KEY_COLS].reset_index(drop=True)
    out['risk_score'] = (proba * 100).round(1)
    out['predicted_label'] = (out['risk_score'] >= round(threshold * 100, 1)).astype(int)
    out['true_label'] = y
    out = pd.concat([out, top_shap_features(shap_vals, feat_cols)], axis=1)
    out = out.merge(
        info[KEY_COLS + ['gender', 'age_band', 'imd_band', 'final_result']],
        on=KEY_COLS, how='left', validate='one_to_one',
    )

    out.to_csv(save_path, index=False)
    print(f'Saved {len(out):,} predictions to {save_path}')
    return out


def load_model(path: str | Path = 'models/retention_model.pkl'):
    return joblib.load(path)
