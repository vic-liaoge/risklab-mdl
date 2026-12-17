"""Regression examples for beginner CSV modeling (synthetic input only)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risklab_mdl.artifacts.layout import resolve_project
from risklab_mdl.artifacts.manifest import read_manifest
from risklab_mdl.data.profile import compute_profile
from risklab_mdl.core.utils import label_matches_key
from risklab_mdl.core.package import load_package, predict_proba_matrix, save_package
from risklab_mdl.tools import model as model_tools
from risklab_mdl.tools.model import model_train, model_confirm, model_evaluate, model_tune
from risklab_mdl.tools.score import model_score
from risklab_mdl.models.data import load_model_frame
from risklab_mdl.models.labels import encode_labels
from risklab_mdl.tools.feature import feature_analyze
from risklab_mdl.tools.split import dataset_split
from risklab_mdl.tools.selection import feature_prescreen
from risklab_mdl.preprocess.apply import preprocess_apply
from risklab_mdl.tools.dataset import dataset_load, project_init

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


def make_split(tmp_path, *, exercise_woe_edges=False):
    csv = tmp_path / "loan.csv"
    x = np.arange(400)
    data = pd.DataFrame({
        "x": x, "y": (x % 4 == 0).astype(int),
        "category": np.where(x % 3 == 0, "alpha", "beta"),
        "month": np.repeat(["2026-01", "2026-02", "2026-03", "2026-04"], 100),
    })
    if exercise_woe_edges:
        data.loc[[0, 50, 110], "category"] = None
        data.loc[[150, 399], "category"] = "unseen_in_train"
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


def test_large_numeric_exponent_is_not_a_matching_label():
    assert not label_matches_key(1.0, "1e99999999999999999999999999999")


def test_confirm_uses_exact_subset_and_never_train_fallback(tmp_path):
    csv, _, root = make_split(tmp_path)
    trained = model_train(root, {"algorithm": "lr", "features": ["x"], "target": TARGET})
    assert trained["status"] == "ok", trained
    rid = trained["data"]["run_id"]
    root = Path(root)
    run = root / "runs" / rid
    metrics_path = run / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["psi"] = {"enabled": False, "reason": "test fixture"}
    metrics["train"].update(ks=0.95, auc=0.95)
    metrics["val"] = {"n": 0, "status": "skipped", "ks": None}
    metrics["test"] = {"n": 200, "bad": 50, "good": 150, "ks": 0.8, "auc": 0.2}

    def save_metrics():
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    never_written = root / "final" / "confirm.json"
    save_metrics()
    default = model_confirm(str(root), rid, {"ks_min": 0.0})
    assert default["status"] == "needs_user_input", default
    assert default["data"]["question"]["id"] == "confirmation_holdout_required"
    assert not never_written.exists()
    wrong_direction = model_confirm(str(root), rid, {"ks_min": 0.0, "ks_source": "test"})
    assert wrong_direction["error"]["code"] == "threshold_not_met", wrong_direction
    assert "direction" in wrong_direction["data"]["failed_checks"]
    assert not never_written.exists()

    metrics["test"].update(auc=0.9, gini=0.8)
    save_metrics()
    passed = model_confirm(str(root), rid, {"ks_min": 0.0, "ks_source": "test"})
    assert passed["status"] == "ok", passed
    confirm = json.loads(never_written.read_text(encoding="utf-8"))
    assert confirm["metrics"]["ks_source"] == "test"
    assert confirm["metrics"]["auc"] == 0.9
    assert confirm["metrics"]["n"] == 200
    assert not confirm["independent_validation_verified"]

    model_path = run / "model.pkl"
    package = load_package(model_path)
    package.preprocess_spec = {"processed_path": "preprocess/processed.parquet"}
    save_package(package, model_path)
    result = model_score(str(root), rid, str(csv))
    assert result["error"]["code"] == "raw_score_unverified", result
    assert not (run / "score").exists()


def test_reevaluation_keeps_original_and_rejects_new_split_or_data(tmp_path):
    csv, data, root = make_split(tmp_path)
    trained = model_train(root, {"algorithm": "lr", "features": ["x"], "target": TARGET})
    assert trained["status"] == "ok", trained
    rid = trained["data"]["run_id"]
    directory = Path(root) / "runs" / rid
    metrics = directory / "metrics.json"
    initial = metrics.read_bytes()
    conf = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert len(conf["input_identity"]["subset_sha256"]["train"]) == 64
    assert read_manifest(root)["project"]["source_sha256"] == hashlib.sha256(csv.read_bytes()).hexdigest()

    first = model_evaluate(root, rid)
    second = model_evaluate(root, rid)
    assert first["status"] == second["status"] == "ok", (first, second)
    history = directory / "evaluation_history"
    assert (history / "initial_metrics.json").read_bytes() == initial
    ids = [r["data"]["evaluation_id"] for r in (first, second)]
    assert len(set(ids)) == 2
    for eval_id in ids:
        doc = json.loads((history / f"{eval_id}.json").read_text(encoding="utf-8"))
        assert doc["input_identity_verified"] and doc["sample_sizes"]["train"] == 100
    previous = metrics.read_bytes()

    split = dataset_split(root, {"mode": "random", "ratios": [0.6, 0.2, 0.2], "seed": 75})
    assert split["status"] == "ok", split
    rejected = model_evaluate(root, rid)
    assert rejected["error"]["code"] == "evaluation_inputs_changed", rejected
    assert metrics.read_bytes() == previous
    confirmation = model_confirm(root, rid, {"ks_min": 0.0, "ks_source": "test"})
    assert confirmation["error"]["code"] == "evaluation_inputs_changed", confirmation
    assert len(list(history.glob("*.json"))) == 3

    data["y"] = 1 - data["y"]
    data.to_csv(csv, index=False)
    saved = (Path(root) / "manifest.json").read_bytes()
    for action in (project_init, dataset_load):
        response = action(str(csv))
        assert response["error"]["code"] == "dataset_identity_changed", response
    reevaluate = model_evaluate(root, rid)
    assert reevaluate["error"]["code"] == "dataset_identity_changed", reevaluate
    assert (Path(root) / "manifest.json").read_bytes() == saved
    assert metrics.read_bytes() == previous


def test_evaluation_replays_inline_training_preprocess(tmp_path):
    _csv, _data, root = make_split(tmp_path)
    trained = model_train(root, {
        "algorithm": "lr", "features": ["x", "category"], "target": TARGET,
        "preprocess": {"encode": {"category": "woe"}},
    })
    assert trained["status"] == "ok", trained
    rid = trained["data"]["run_id"]
    result = model_evaluate(root, rid)
    assert result["status"] == "ok", result
    assert result["data"]["sample_sizes"]["train"] == 100
    evaluation = Path(root) / "runs" / rid / "evaluation_history" / f"{result['data']['evaluation_id']}.json"
    assert json.loads(evaluation.read_text(encoding="utf-8"))["input_identity_verified"]


def test_corrupt_existing_split_blocks_prescreen_preprocessing_and_training(tmp_path):
    _csv, _data, root = make_split(tmp_path)
    cfg = {"target": TARGET, "features": ["x"], "fit_scope": "train"}
    analyzed = feature_analyze(root, cfg)
    assert analyzed["status"] == "ok", analyzed
    (Path(root) / "split" / "split.json").write_text("invalid json", encoding="utf-8")

    prescreen = feature_prescreen(root, cfg)
    processed = preprocess_apply(root, {"encode": {"category": "woe"}})
    trained = model_train(root, {"algorithm": "lr", "features": ["x"], "target": TARGET})
    for payload in (prescreen, processed, trained):
        assert payload["status"] == "error", payload
    assert not (Path(root) / "preprocess" / "encode.json").exists()
    assert not list((Path(root) / "runs").glob("*/model.pkl"))


def test_tuning_trials_do_not_predict_holdout_rows(tmp_path, monkeypatch):
    _csv, _data, root = make_split(tmp_path)
    calls = []
    original = model_tools._measure_subsets

    def observed(prepared, package, *, include_holdouts=True):
        measured, warnings = original(prepared, package, include_holdouts=include_holdouts)
        calls.append((include_holdouts, set(measured)))
        return measured, warnings

    monkeypatch.setattr(model_tools, "_measure_subsets", observed)
    tuned = model_tune(root, {
        "algorithm": "lr", "features": ["x"], "target": TARGET, "trials": 2,
        "holdout_policy": "defer",
    }, "execute")
    assert tuned["status"] == "ok", tuned
    assert len(calls) == 3
    assert all(not include and names == {"train", "val"} for include, names in calls)


def test_lr_woe_raw_scoring_replays_all_400_rows_after_reload(tmp_path):
    csv, data, root = make_split(tmp_path, exercise_woe_edges=True)
    cfg = {
        "algorithm": "lr", "features": ["x", "category"], "target": TARGET,
        "preprocess": {"encode": {"category": "woe"}},
    }
    trained = model_train(root, cfg)
    assert trained["status"] == "ok", trained
    rid = trained["data"]["run_id"]
    assert model_evaluate(root, rid)["status"] == "ok"
    package = load_package(Path(root) / "runs" / rid / "model.pkl")
    assert package.preprocess_spec["raw_replay"]["verified_rows"] == 100
    assert package.preprocess_spec["raw_replay"]["sample_scope"] == "train"
    assert "unseen_in_train" not in package.encode_meta["woe_tables"]["category"]["mapping"]

    fitted = load_model_frame(resolve_project(root), read_manifest(root), cfg).frame
    expected, _classes = predict_proba_matrix(fitted, package)
    raw_score = model_score(root, rid, str(csv))
    assert raw_score["status"] == "ok", raw_score
    scored = pd.read_csv(Path(root) / raw_score["data"]["score_csv"])
    assert len(scored) == 400
    np.testing.assert_allclose(
        scored["predict_proba"], expected[:, package.bad_index()], rtol=1e-7, atol=1e-9,
    )
    numeric = tmp_path / "already-encoded.csv"
    data.assign(category=0.1).to_csv(numeric, index=False)
    rejected = model_score(root, rid, str(numeric))
    assert rejected["error"]["code"] == "raw_input_schema_mismatch", rejected
