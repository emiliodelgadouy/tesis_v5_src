"""Associations with the labels in the project's unit of analysis: always within one device, with the uncertainty of resampling whole studies,
because the two views of a breast share its label and the four images of a study belong to one patient."""

import numpy as np
import pandas as pd


def breasts(base: pd.DataFrame) -> pd.DataFrame:
    """One row per breast (study and laterality): split, device, BI-RADS and density of the breast (CC and MLO share them), age of the study and number of views."""
    return base.groupby(["study_id", "laterality"], as_index=False).agg(
        split=("split", "first"), device=("device", "first"), birads=("birads", "max"), breast_birads=("breast_birads", "max"),
        density=("density", "first"), breast_density=("breast_density", "first"), age=("age", "first"), n_views=("image_id", "size"),
    )


def studies(base: pd.DataFrame) -> pd.DataFrame:
    """One row per study: split, device, highest BI-RADS of its two breasts, highest density and age."""
    return base.groupby("study_id", as_index=False).agg(split=("split", "first"), device=("device", "first"), study_birads=("birads", "max"), study_density=("density", "max"), age=("age", "first"))


def spearman(x: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Spearman ρ of each column of `x` with `y`; NaN when the column or `y` does not vary."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return x.loc[:, x.nunique() > 1].rank().corrwith(y.astype(float).rank()).reindex(x.columns)


def spearman_ci(df: pd.DataFrame, features: list[str], label: str, by: str = "device", min_studies: int = 30, n_boot: int = 200, seed: int = 0, cluster: str = "study_id") -> pd.DataFrame:
    """ρ of each feature with `label` within each value of `by` that has at least `min_studies` studies, and its 95 % percentile interval from
    `n_boot` resamples of whole studies (no interval when 0). The rows of `df` are the unit of the question (image, breast or study); rows without `label` are dropped.
    Long table: feature, group, rho, lo, hi, n (rows) and n_studies."""
    rng = np.random.default_rng(seed)
    out = []
    for group, d in df.dropna(subset=[label]).groupby(by, observed=True):
        codes, uniq = pd.factorize(d[cluster])
        if len(uniq) < min_studies:
            continue
        x, y = d[features].astype(float).reset_index(drop=True), d[label].astype(float).reset_index(drop=True)
        rows_of = [np.flatnonzero(codes == k) for k in range(len(uniq))]
        boots = []
        for _ in range(n_boot):
            idx = np.concatenate([rows_of[k] for k in rng.integers(0, len(uniq), len(uniq))])
            boots.append(spearman(x.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)))
        boots = pd.concat(boots, axis=1) if boots else pd.DataFrame(index=features, columns=[0], dtype=float)
        out.append(pd.DataFrame({
            "feature": features, "group": group, "rho": spearman(x, y).to_numpy(),
            "lo": boots.quantile(0.025, axis=1).to_numpy(), "hi": boots.quantile(0.975, axis=1).to_numpy(),
            "n": len(d), "n_studies": len(uniq),
        }))
    return pd.concat(out, ignore_index=True)
