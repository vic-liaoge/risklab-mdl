"""Regression examples for beginner CSV modeling (synthetic input only)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risklab_mdl.artifacts.layout import resolve_project
from risklab_mdl.artifacts.manifest import read_manifest
from risklab_mdl.data.profile import compute_profile
from risklab_mdl.models.data import load_model_frame
from risklab_mdl.models.labels import encode_labels
from risklab_mdl.tools.feature import feature_analyze
from risklab_mdl.tools.split import dataset_split
from risklab_mdl.tools.dataset import project_init

TARGET = {"column": "y", "task": "binary", "labels": {"1": "bad", "0": "good"}}


def test_numeric_label_with_missing_matches_profile_and_training():
    y = pd.Series([np.nan] + [0.0] * 299 + [1.0] * 100)
    result = compute_profile(pd.DataFrame({"y": y}), target=TARGET, roles={})
    profile = result.target_distribution
    assert (profile["bad_count"], profile["good_count"], profile["missing"]) == (100, 299, 1)
    assert profile["bad_rate"] == pytest.approx(100 / 399, abs=1e-6)
    codes, encoding = encode_labels(y, task="binary", labels=TARGET["labels"])
    assert encoding.bad_class == 1.0
    assert codes.isna().sum() == 1
    assert (codes == 1).sum() == profile["bad_count"]


def test_explicit_numeric_zero_and_distinct_text_codes():
    labels = {"0": "bad", "1": "good"}
    codes, encoding = encode_labels(pd.Series([0.0, 1.0, np.nan]), task="binary", labels=labels)
    assert encoding.bad_class == 0.0
    assert codes.iloc[:2].tolist() == [1.0, 0.0]
    codes, encoding = encode_labels(
        pd.Series(["01", "1", None]), task="binary", labels={"01": "bad", "1": "good"}
    )
    assert encoding.bad_class == "01"
    assert codes.iloc[:2].tolist() == [1.0, 0.0]


def make_split(tmp_path):
    csv = tmp_path / "loan.csv"
    x = np.arange(400)
    data = pd.DataFrame({
        "x": x, "y": (x % 4 == 0).astype(int),
        "category": np.where(x % 3 == 0, "alpha", "beta"),
        "month": np.repeat(["2026-01", "2026-02", "2026-03", "2026-04"], 100),
    })
    data.to_csv(csv, index=False)
    init = project_init(str(csv))
    assert init["status"] == "ok", init
    root = init["data"]["project_dir"]
    split = dataset_split(root, {
        "mode": "field", "target": TARGET,
        "field": {
            "expr_train": "month == '2026-01'",
            "expr_val": "month == '2026-02'",
            "expr_test": "month in ('2026-03', '2026-04')",
        },
    })
    assert split["status"] == "ok", split
    return csv, data, root


def test_selected_feature_keeps_split_columns_and_holdout_cannot_change_woe(tmp_path):
    csv, data, root = make_split(tmp_path)
    def analyze():
        r = feature_analyze(root, {"target": TARGET, "features": ["x"], "fit_scope": "train"})
        assert r["status"] == "ok", r
        assert any("100" in w and "train" in w for w in r["warnings"])
        return (Path(root) / "feature_analysis" / "woe_detail.csv").read_bytes()
    before = analyze()
    data.loc[100:, "y"] = 1 - data.loc[100:, "y"]
    data.to_csv(csv, index=False)
    assert analyze() == before
    p = Path(root) / "split" / "split.json"
    p.write_text("{corrupt", encoding="utf-8")
    r = feature_analyze(root, {"target": TARGET, "features": ["x"], "fit_scope": "train"})
    assert r["status"] == "error" and r["error"]["code"] == "split_unavailable"
    assert (Path(root) / "feature_analysis" / "woe_detail.csv").read_bytes() == before


def test_inline_woe_train_features_unchanged_by_holdout_target(tmp_path):
    csv, data, root = make_split(tmp_path)
    layout = resolve_project(root)
    manifest = read_manifest(root)
    cfg = {"target": TARGET, "preprocess": {"encode": {"category": "woe"}}}
    first = load_model_frame(layout, manifest, cfg).frame.loc[:99, "category"].copy()
    data.loc[100:, "y"] = 1 - data.loc[100:, "y"]
    data.to_csv(csv, index=False)
    second = load_model_frame(layout, manifest, cfg).frame.loc[:99, "category"]
    pd.testing.assert_series_equal(first, second)
