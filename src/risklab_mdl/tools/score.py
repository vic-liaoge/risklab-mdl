"""交付家族工具（契约 §3.5）：``model_document`` / ``model_score`` / ``model_scorecard``。

★ 三个工具共享同一条 run 定位链
------------------------------
``_resolve_run``：``run_id`` 缺省 → ``manifest.confirmed_run`` → 最新 run；
都没有 ⇒ ``run_not_found``。文档 / 打分 / 评分卡都建立在**已落盘的 run** 上，
不重新训练、不重算训练口径 —— 与 ``model_evaluate`` 同一纪律。

★ 打分与评分卡的纪律
--------------------
* 打分只允许 ``stage ∈ {candidate, confirmed}``（E5 注册表：run entry 新增
  ``stage`` 晋升字段；``stage`` 缺失视为旧 manifest，放行）；
* ``encode_meta`` 非空时对外部原始数据显式 ``apply_encode_meta`` 复现编码，
  缺列 / 新类别当场报错，绝不静默兜底；
* 评分卡只支持 LR + WOE；一致性校验用「评分卡总分 ≡ LR 概率分经 ScoreScale 换算」
  的数学等价关系，容差 1e-6，不一致即 ``scorecard_mismatch``。
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..artifacts.layout import resolve_project
from ..artifacts.manifest import ManifestError, now_iso, read_manifest
from ..core.encode import apply_encode_meta
from ..core.errors import ConfigError, DataError, ModelError
from ..core.metrics import (
    ScoreScale,
    build_scorecard,
    scorecard_factor,
    scorecard_total,
)
from ..core.model_doc import ModelDocInput, build_model_doc_sheets
from ..core.package import (
    ModelPackage,
    ensure_numeric,
    fill_missing,
    predict_proba_matrix,
    predict_score,
)
from ..data.loader import infer_roles, read_csv_auto, write_csv_frame
from ..models.data import load_model_frame
from ..platform.fs import atomic_write_bytes
from ..protocol import (
    result_error,
    result_from_exception,
    result_needs_input,
    result_ok,
)
from ..runs import load_run_package, read_run

__all__ = ["model_document", "model_score", "model_scorecard"]

#: 一致性校验的抽样上限（行数再多也不逐行全查 —— 抽样足以暴露公式错误）。
SCORE_SAMPLE_LIMIT: int = 200

#: 一致性校验容差：评分卡总分与 LR+ScoreScale 分数须逐行一致。
SCORE_MATCH_TOLERANCE: float = 1e-6

#: E5 注册表：允许打分的晋升阶段。
PROMOTED_STAGES: Tuple[str, ...] = ("candidate", "confirmed")

#: WOE 表 mapping 里的缺失档键（``core.encode._as_str_series`` 的口径）。
_MISSING_KEY: str = "__MISSING__"


# --------------------------------------------------------------------------- #
# 公共小工具
# --------------------------------------------------------------------------- #
def _normalize_config(config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """config 规整（非映射 ⇒ ConfigError，由调用方的三态映射接手）。"""
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise ConfigError(f"config 必须是映射，收到 {type(config).__name__}")
    return dict(config)


def _latest_run_id(manifest: Mapping[str, Any]) -> str:
    """最新 run（run_id 形如 YYYYmmddTHHMMSS，字典序即时间序）。"""
    runs = [e for e in (manifest.get("runs") or []) if e.get("run_id")]
    return max((str(e["run_id"]) for e in runs), default="")


def _resolve_run(layout, manifest: Mapping[str, Any], run_id: Optional[str]):
    """定位 run：``(run, None)`` 或 ``(None, error_payload)``。

    缺省链：显式 run_id → ``manifest.confirmed_run`` → 最新 run。
    """
    rid = str(run_id or "").strip()
    if not rid:
        rid = str(manifest.get("confirmed_run") or "")
    if not rid:
        rid = _latest_run_id(manifest)
    if not rid:
        return None, result_error(
            "run_not_found",
            "项目里还没有任何 run：先 model_train 训练一个模型",
            "用 run_list 查看已有 run（当前为空）",
        )
    try:
        return read_run(layout, rid), None
    except ModelError as exc:
        return None, result_error(
            "run_not_found",
            str(getattr(exc, "message", exc) or exc),
            "用 run_list 查可用 run",
        )


def _manifest_entry(manifest: Mapping[str, Any], run_id: str) -> Optional[Dict[str, Any]]:
    """manifest.runs 里的一条 run 记录（找不到 ⇒ None）。"""
    for entry in manifest.get("runs") or []:
        if entry.get("run_id") == run_id:
            return entry
    return None


def _check_promoted_stage(manifest: Mapping[str, Any], run_id: str):
    """E5 注册表闸门：stage 存在且未晋升 ⇒ needs_user_input。"""
    entry = _manifest_entry(manifest, run_id) or {}
    stage = entry.get("stage")
    if stage is None or str(stage) in PROMOTED_STAGES:
        return None
    return result_needs_input(
        question={
            "id": "score_run_not_promoted",
            "text": (
                f"run {run_id} 的 stage={stage!r}，未晋升为 candidate/confirmed，"
                f"暂不允许打分（打分产物会进入交付口径，必须先过晋升闸门）"
            ),
            "options": [
                {"value": "promote_candidate", "label": "晋升为 candidate 后重试打分"},
                {"value": "promote_confirmed", "label": "晋升为 confirmed 后重试打分"},
            ],
            "fields": [],
        },
        context={
            "run_id": run_id,
            "stage": str(stage),
            "status": entry.get("status"),
            "promoted_stages": list(PROMOTED_STAGES),
        },
    )


def _num(value: Any) -> Optional[float]:
    """安全转数值（NaN/None ⇒ None，给 xlsx 留空而不是写 nan）。"""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(out) else out


def _dataframe_rows(frame: pd.DataFrame) -> List[List[Any]]:
    """DataFrame → xlsx 行（表头 + 数据；NaN 统一成 None，sheet 不得留 nan）。"""
    header = [str(col) for col in frame.columns]
    body = frame.astype(object).where(frame.notna(), None)
    return [header] + body.values.tolist()


def _write_xlsx(path: Path, sheets: Mapping[str, List[List[Any]]]) -> None:
    """openpyxl 多 sheet 原子写（风格对齐 tools/artifact.py 的同名实现）。

    每个 sheet：首行加粗、冻结首行；只有表头时补「（无数据）」说明行 ——
    「没算出来」与「不存在」不能混淆。
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font

    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, rows in sheets.items():
        sheet = workbook.create_sheet(title=str(name)[:31])
        for row_index, row in enumerate(rows):
            sheet.append(list(row))
            if row_index == 0 and row:
                for cell in sheet[1]:
                    cell.font = Font(bold=True)
        if len(rows) <= 1:  # 只有表头 ⇒ 补一行说明，sheet 不得为空
            sheet.append(["（无数据）"] + [""] * max(len(rows[0]) - 1 if rows else 0, 0))
        sheet.freeze_panes = "A2"
    buffer = io.BytesIO()
    workbook.save(buffer)
    atomic_write_bytes(path, buffer.getvalue())


def _importance_records(run: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """读 run 的 importance.csv → ModelDocInput.importance 的行形态。

    兼容两种列名口径：适配器 ``feature/importance/share`` 与
    core.train 的 ``特征/gain/split次数/gain占比``。
    """
    path = run.get("importance_path")
    if not path or not Path(path).is_file():
        return []
    try:
        frame = pd.read_csv(path)
    except Exception:  # noqa: BLE001 - 重要性缺失不阻断文档，但必须可见
        return []
    if frame.empty:
        return []
    name_col = next((c for c in ("feature", "特征") if c in frame.columns), None)
    gain_col = next((c for c in ("gain", "importance") if c in frame.columns), None)
    split_col = next((c for c in ("split次数",) if c in frame.columns), None)
    share_col = next((c for c in ("gain占比", "share") if c in frame.columns), None)
    rows: List[Dict[str, Any]] = []
    for _, record in frame.iterrows():
        name = record.get(name_col) if name_col else None
        if name is None or (isinstance(name, float) and np.isnan(name)):
            continue
        rows.append(
            {
                "特征": str(name),
                "gain": _num(record.get(gain_col)) if gain_col else None,
                "split次数": _num(record.get(split_col)) if split_col else None,
                "gain占比": _num(record.get(share_col)) if share_col else None,
            }
        )
    return rows


def _score_detail_files(run_dir: Path) -> List[str]:
    """run 目录下已有的打分明细文件名（供模型文档概览引用）。"""
    score_dir = run_dir / "score"
    if not score_dir.is_dir():
        return []
    return sorted(p.name for p in score_dir.glob("*.csv"))


# --------------------------------------------------------------------------- #
# model_document
# --------------------------------------------------------------------------- #
def model_document(
    project_dir: str,
    run_id: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """生成 6 sheet 模型文档（概览/分月表现/分箱WOE/分组评估/PSI/特征重要性）。

    流程：定位 run → 加载模型包 → 按 run 的数据来源重建数据帧 →
    ``core.model_doc.build_model_doc_sheets`` → 落 ``runs/<run_id>/模型文档.xlsx``。

    ★ 降级必须可见
    --------------
    「分组评估」（无维度列）与「PSI」（未拍板基期月）在 core 层保留为
    带说明的空表；本工具把这些降级原因汇总进 ``warnings``，
    绝不把「sheet 只有占位」包装成「全部算完」。
    """
    try:
        cfg = _normalize_config(config)
        layout = resolve_project(project_dir)
        manifest = read_manifest(layout.project_dir)
        run, error = _resolve_run(layout, manifest, run_id)
        if error is not None:
            return error
        assert run is not None
        rid = str(run["run_id"])

        package = load_run_package(layout, rid)
        target = (manifest.get("project") or {}).get("target") or {}
        label_col = str(target.get("column") or "")
        if not label_col:
            return result_error(
                "config_invalid",
                "项目未确认目标字段，无法生成模型文档（概览的标签口径与指标都需要它）",
                "先 dataset_load 并确认 config.target.column",
            )
        roles = (manifest.get("project") or {}).get("roles") or {}
        month_col = str(cfg.get("month_column") or roles.get("time") or "")
        split_col = str(cfg.get("split_column") or roles.get("split") or "")
        dimensions = [str(c) for c in (cfg.get("dimensions") or []) if str(c).strip()]

        model_frame = load_model_frame(layout, manifest, cfg)
        frame = model_frame.frame
        warnings: List[str] = list(model_frame.warnings)

        # ★ 角色列缺失时推断一次，再回落 core 层默认（ModelDocInput 的
        #   month_col="month" / split_col="split"）—— 传空串给 core 会让
        #   _work_frame 把 "" 当缺失列报 ['', '']，掩盖真实原因。
        if (not month_col or month_col not in frame.columns) or (
            not split_col or split_col not in frame.columns
        ):
            inferred, _ = infer_roles(frame)
            if not month_col or month_col not in frame.columns:
                month_col = str(inferred.get("time") or "month")
            if not split_col or split_col not in frame.columns:
                split_col = str(inferred.get("split") or "split")

        # ---- 必需口径列（缺列不做静默跳过 —— 报告会少一整块却没有异常信号） ----
        needed = [c for c in (label_col, month_col, split_col) if c]
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            return result_error(
                "analysis_failed",
                f"数据缺少模型文档必需的口径列：{missing}（标签/时间/划分）",
                "确认 manifest 的 roles.time / roles.split，或检查预处理是否删除了这些列",
            )
        dim_missing = [c for c in dimensions if c not in frame.columns]
        if dim_missing:
            return result_error(
                "analysis_failed",
                f"维度列在数据中不存在：{dim_missing}",
                "核对 config.dimensions 的列名（维度列须存在于当前数据）",
            )

        # ---- 降级说明（core 层空表的原因，工具层必须复述一遍） ----
        if not dimensions:
            warnings.append(
                "「分组评估」sheet 降级为带说明的空表：未声明维度列"
                "（config.dimensions 可指定分组维度类列）"
            )
        if not (cfg.get("base_months") or []):
            warnings.append(
                "「PSI」sheet 降级：未拍板基期月（config.base_months 可指定，可多月合并）"
            )
        importance_rows = _importance_records(run)
        if not importance_rows:
            warnings.append("「特征重要性」sheet 无数据行（run 缺 importance.csv）")

        split_desc = f"数据来源：{model_frame.source}"
        split_doc = layout.subdir("split") / "split.json"
        if split_doc.is_file():
            split_desc += "；划分：split/split.json"

        score_files = _score_detail_files(Path(run["run_dir"]))
        doc_input = ModelDocInput(
            frame=frame,
            package=package,
            label_col=label_col,
            month_col=month_col,
            split_col=split_col,
            dimensions=dimensions,
            base_months=[str(m) for m in (cfg.get("base_months") or [])],
            iv_values=dict(getattr(package, "feature_iv", None) or {}),
            iv_bins=dict(getattr(package, "feature_iv_bins", None) or {}),
            psi_metrics=dict(getattr(package, "feature_psi", None) or {}),
            importance=importance_rows,
            split_desc=split_desc,
            score_files=score_files,
            score_n_rows=sum(len(pd.read_csv(Path(run["run_dir"]) / "score" / name)) - 1
                             for name in score_files),
        )
        sheets = build_model_doc_sheets(doc_input)

        xlsx_path = Path(run["run_dir"]) / "模型文档.xlsx"
        _write_xlsx(xlsx_path, {name: _dataframe_rows(frame_) for name, frame_ in sheets.items()})

        data = {
            "run_id": rid,
            "algorithm": package.algorithm,
            "task": package.task,
            "document": layout.rel(xlsx_path),
            "sheets": {name: len(rows) for name, rows in sheets.items()},
            "n_runs": len(manifest.get("runs") or []),
            "confirmed_run": manifest.get("confirmed_run"),
            "dimensions": dimensions,
            "base_months": [str(m) for m in (cfg.get("base_months") or [])],
            "generated_at": now_iso(),
        }
        warnings.append(f"已写入 {layout.rel(xlsx_path)}（6 sheet）")
        return result_ok(data, artifacts=[layout.rel(xlsx_path)], warnings=warnings)
    except ConfigError as exc:
        return result_error("config_invalid", exc.message, "检查 config 字段名与取值")
    except ManifestError as exc:
        return result_from_exception(exc)
    except (DataError, ModelError) as exc:
        return result_error(
            "analysis_failed",
            str(getattr(exc, "message", exc) or exc),
            "检查 run 产物完整性、数据口径列（标签/时间/划分）与维度列",
        )
    except Exception as exc:  # noqa: BLE001
        return result_from_exception(exc)


# --------------------------------------------------------------------------- #
# model_score
# --------------------------------------------------------------------------- #
def model_score(
    project_dir: str,
    run_id: Optional[str] = None,
    data_path: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """对已落盘 run 的模型包打分（外部数据 CSV → predict_proba + fico_score）。

    ★ 晋升闸门（E5 注册表）
    ----------------------
    run entry 的 ``stage`` 存在且不在 ``{candidate, confirmed}`` ⇒
    ``needs_user_input``（说明该 run 未晋升为 candidate/confirmed）。
    ``stage`` 缺失（旧 manifest）放行 —— 兼容升级前项目。

    ★ 编码复现
    ----------
    ``encode_meta`` 非空时对原始数据显式 ``apply_encode_meta``：缺列 /
    ordinal/onehot 的训练期未见取值**当场报错**，绝不静默填 0 或丢列。
    """
    try:
        cfg = _normalize_config(config)
        layout = resolve_project(project_dir)
        manifest = read_manifest(layout.project_dir)
        run, error = _resolve_run(layout, manifest, run_id)
        if error is not None:
            return error
        assert run is not None
        rid = str(run["run_id"])

        stage_error = _check_promoted_stage(manifest, rid)
        if stage_error is not None:
            return stage_error

        resolved_path = str(data_path or cfg.get("data_path") or "").strip()
        if not resolved_path:
            return result_error(
                "config_invalid",
                "data_path 必填（外部数据 CSV 路径）",
                "传入待打分的原始数据 CSV（须与训练同源口径）",
            )

        package = load_run_package(layout, rid)
        preprocess = package.preprocess_spec or {}
        source = str(preprocess.get("source") or "")
        replay = preprocess.get("raw_replay") or {}
        meta = getattr(package, "encode_meta", None) or {}
        proven = (
            isinstance(replay, Mapping)
            and replay.get("schema") == "risklab-mdl.raw-woe-replay/1"
            and bool(replay.get("verified_rows"))
            and replay.get("sample_scope") == "train"
            and meta.get("strategy") == "woe"
            and bool(meta.get("applied"))
            and all(name in (meta.get("woe_tables") or {}) for name in meta["applied"])
            and package.algorithm == "lr"
            and preprocess.get("processed_path") is None
        )
        if (preprocess.get("processed_path") or "config.preprocess" in source) and not proven:
            return result_error(
                "raw_score_unverified",
                "训练使用了预处理，但模型包未证明能从原始输入完整复现训练变换，已阻止打分。",
                "请先校验原始样本的训练/推理变换一致性，再使用支持完整回放的新交付包。",
            )
        read = read_csv_auto(resolved_path)
        frame = read.frame
        warnings: List[str] = list(read.warnings)
        if frame.empty:
            return result_error(
                "analysis_failed",
                f"打分数据为空：{resolved_path}",
                "检查 CSV 是否有数据行",
            )

        if proven:
            for name in meta["applied"]:
                if name in frame and not frame[name].dropna().map(lambda value: isinstance(value, str)).all():
                    return result_error(
                        "raw_input_schema_mismatch",
                        f"列 {name!r} 需要未编码的文本类别，拒绝把数值当作类别或 WOE 加工值。",
                        "请提供与训练同口径的原始 CSV。",
                    )
        if meta:
            # 复现训练期编码（策略/取值清单/WOE 表全部来自模型包落盘规格）
            frame = apply_encode_meta(frame, meta)

        scored = predict_score(frame, package)

        score_dir = Path(run["run_dir"]) / "score"
        score_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        csv_path = score_dir / f"打分明细_{stamp}.csv"
        write_csv_frame(scored, csv_path)

        data = {
            "run_id": rid,
            "algorithm": package.algorithm,
            "task": package.task,
            "classes": list(package.classes),
            "bad_class": package.bad_class,
            "n_rows": int(len(scored)),
            "columns": [str(c) for c in scored.columns],
            "score_csv": layout.rel(csv_path),
            "encode_strategy": str(meta.get("strategy") or "") or None,
        }
        warnings.append(
            f"已写入 {layout.rel(csv_path)}（{len(scored)} 行；"
            f"列：{', '.join(str(c) for c in scored.columns)}）"
        )
        return result_ok(data, artifacts=[layout.rel(csv_path)], warnings=warnings)
    except ConfigError as exc:
        return result_error("config_invalid", exc.message, "检查 config 字段名与取值")
    except ManifestError as exc:
        return result_from_exception(exc)
    except (DataError, ModelError) as exc:
        message = str(getattr(exc, "message", exc) or exc)
        code = "analysis_failed"
        hint = "检查打分数据的列名与取值口径（须与训练同源）"
        detail = getattr(exc, "detail", None)
        if isinstance(detail, Mapping) and detail.get("tool_code") == "dependency_missing":
            code = "dependency_missing"
            hint = f"执行：{detail.get('install', 'pip install ...')} 后重试"
        return result_error(code, message, hint)
    except Exception as exc:  # noqa: BLE001
        return result_from_exception(exc)


# --------------------------------------------------------------------------- #
# model_scorecard
# --------------------------------------------------------------------------- #
def _lr_coefficients(package: ModelPackage):
    """取 LR 系数与截距。

    ★ 属性名确认（models/adapters/sklearn_adapters.py）
    --------------------------------------------------
    模型包里 ``package.model`` 是**适配器**（``LRAdapter``），
    真正的 ``LogisticRegression`` 在 ``adapter.model``；系数 ``coef_``、
    截距 ``intercept_`` 都在 estimator 上。schema 1.0 旧包里 ``package.model``
    可能直接就是 estimator —— 两条路径都取，取不到即报错。
    """
    estimator = getattr(package.model, "model", None)
    if estimator is None:
        estimator = package.model
    coef = getattr(estimator, "coef_", None)
    intercept = getattr(estimator, "intercept_", None)
    if coef is None:
        coef = getattr(package.model, "coef_", None)
    if intercept is None:
        intercept = getattr(package.model, "intercept_", None)
    return coef, intercept


def _woe_tables_for_scorecard(
    woe_tables: Mapping[str, Mapping],
    features: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """encode_meta 的 WOE 表 → build_scorecard 的入参形态。

    ``CategoryWoeTable.to_dict()`` 的 ``mapping`` 键 = 箱标签（含缺失档
    ``__MISSING__``）；build_scorecard 的 ``missing_bin`` 是独立字段，
    故把缺失档从 bins 里拆出来。只保留入模特征（编码列 ⊆ 入模特征）。
    """
    tables: Dict[str, Dict[str, Any]] = {}
    for column, raw in (woe_tables or {}).items():
        if column not in features:
            continue
        mapping = {str(k): float(v) for k, v in (raw.get("mapping") or {}).items()}
        bins: List[Dict[str, Any]] = []
        missing_bin: Optional[Dict[str, Any]] = None
        for label, woe in mapping.items():
            if label == _MISSING_KEY:
                missing_bin = {"woe": woe}
            else:
                bins.append({"bin": label, "woe": woe})
        tables[column] = {
            "bins": bins,
            "missing_bin": missing_bin,
            "_mapping": mapping,  # 校验时按取值查 WOE（保留原始精度）
        }
    return tables


def _woe_of(table: Mapping[str, Any], value: Any) -> float:
    """样本取值 → WOE（缺失走 missing_bin；训练期未见取值走 unknown 档）。"""
    mapping: Dict[str, float] = table.get("_mapping") or {}
    key = _MISSING_KEY if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    if key in mapping:
        return float(mapping[key])
    missing_bin = table.get("missing_bin")
    if key == _MISSING_KEY and isinstance(missing_bin, Mapping):
        return float(missing_bin.get("woe", 0.0) or 0.0)
    raw = table.get("missing_bin")
    unknown = raw.get("unknown") if isinstance(raw, Mapping) else None
    return float(unknown) if unknown is not None else 0.0


def _consistency_check(
    layout,
    manifest: Mapping[str, Any],
    cfg: Mapping[str, Any],
    package: ModelPackage,
    tables: Mapping[str, Mapping[str, Any]],
    weights: Mapping[str, float],
    numeric_features: Sequence[str],
    coef_row: np.ndarray,
    intercept_bad: float,
    base_point: float,
    pdo: float,
    base_odds: float,
) -> Tuple[Dict[str, Any], List[str], List[Dict[str, Any]]]:
    """一致性校验：评分卡总分 ≡ LR 概率分经 ScoreScale 换算。

    数学：``logit(p) = β₀ + Σβᵢ·xᵢ``（xᵢ = WOE 值或数值特征值）⇒
    ``fico = A − B·logit(p)``；评分卡总分
    ``= offset_total + (−factor·β₀) + Σ(−factor·xᵢ·βᵢ)``。
    默认 ``base_odds=1`` 时两者逐行相等（浮点误差 ≪ 1e-6）。

    ★ 为什么用未 round 的 points 行
    ------------------------------
    ``build_scorecard`` 的 points 按 4 位小数落表（呈现口径）；
    加总后再 round 会让 1e-6 容差必然误挂。校验要的是「公式本身对不对」，
    用同一公式未 round 重算；round 后的表只进 xlsx 展示。

    ★ 数值特征（无 WOE 表）按行内连续值逐行计分
    --------------------------------------------
    评分卡表（静态分箱）只覆盖 WOE 类别特征；数值特征没有静态箱，
    其贡献 ``−factor·βⱼ·xᵱ`` 随行变化，故在校验里逐行累加 ——
    否则「模型含数值特征」时总分系统性偏低，校验必挂。
    """
    warnings: List[str] = []
    details: List[Dict[str, Any]] = []
    model_frame = load_model_frame(layout, manifest, cfg)
    frame = model_frame.frame
    warnings.extend(model_frame.warnings)
    if frame.empty:
        return (
            {"n_checked": 0, "max_abs_diff": None, "passed": None},
            warnings + ["原始数据为空：一致性校验跳过（不伪造通过）"],
            details,
        )

    meta = getattr(package, "encode_meta", None) or {}
    applied = set(meta.get("applied") or [])
    # 检测「喂的是原始数据」：已编码列仍是字符串，或入模特征缺列
    looks_raw = any(
        col in applied and col in frame.columns
        and not pd.api.types.is_numeric_dtype(frame[col])
        for col in package.features
    ) or any(col not in frame.columns for col in package.features)
    sample = frame
    if looks_raw and meta:
        sample = apply_encode_meta(frame, meta)

    n_sample = min(SCORE_SAMPLE_LIMIT, len(sample))
    if len(sample) > n_sample:
        sample = sample.sample(n_sample, random_state=int(cfg.get("seed") or 42))

    features = list(package.features)
    X = sample[features]
    X = fill_missing(X, package)
    X = ensure_numeric(X)
    matrix, _classes = predict_proba_matrix(sample, package)
    bad_index = int(package.bad_index())
    bad_prob = matrix[:, bad_index] if matrix.ndim == 2 and matrix.shape[1] > bad_index else matrix.ravel()
    fico = package.score_scale.prob_to_score(bad_prob)

    factor = scorecard_factor(base_point=base_point, pdo=pdo, base_odds=base_odds)
    offset_total = base_point - factor * np.log(base_odds)
    intercept_points = -factor * float(intercept_bad)

    coef_index = {name: i for i, name in enumerate(features)}
    diffs: List[float] = []
    for row in range(n_sample):
        points_rows: List[Dict[str, Any]] = []
        for column, table in tables.items():
            value = sample[column].iloc[row]
            woe = _woe_of(table, value)
            points_rows.append({"points": -factor * woe * float(weights[column])})
        for column in numeric_features:
            x = float(X[column].iloc[row])
            points_rows.append({"points": -factor * x * float(coef_row[coef_index[column]])})
        total = scorecard_total(points_rows, offset_total=offset_total, intercept_points=intercept_points)
        diff = abs(float(total) - float(fico[row]))
        diffs.append(diff)
        details.append(
            {
                "行": row + 1,
                "LR_fico_score": float(fico[row]),
                "scorecard_total": float(total),
                "abs_diff": diff,
            }
        )
    max_diff = max(diffs) if diffs else 0.0
    passed = bool(diffs) and max_diff <= SCORE_MATCH_TOLERANCE
    summary = {
        "n_checked": int(n_sample),
        "max_abs_diff": max_diff,
        "tolerance": SCORE_MATCH_TOLERANCE,
        "passed": passed,
    }
    if not passed:
        warnings.append(
            f"一致性校验未通过：抽样 {n_sample} 行，"
            f"最大偏差 {max_diff:.3e} > 容差 {SCORE_MATCH_TOLERANCE:.0e}"
        )
    else:
        warnings.append(
            f"一致性校验通过：抽样 {n_sample} 行，"
            f"最大偏差 {max_diff:.3e} ≤ 容差 {SCORE_MATCH_TOLERANCE:.0e}"
        )
    return summary, warnings, details


def model_scorecard(
    project_dir: str,
    run_id: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """构建标准评分卡（LR + WOE），落 ``runs/<run_id>/scorecard.xlsx``。

    ★ 前置条件（不满足 ⇒ needs_user_input，说明缺什么）
    ------------------------------------------------------
    * ``algorithm == "lr"``；
    * ``encode_meta.strategy == "woe"``（或 ``woe_tables`` 非空）。

    ★ 产物
    ------
    sheet「评分卡」：标尺参数 + 分箱分值表（特征/箱/WOE/权重/分值）；
    sheet「一致性校验」：抽样 ≤200 行的 LR 分数 vs 评分卡总分与偏差。

    ★ 校验失败的处置
    ----------------
    总分与 LR+ScoreScale 分数不一致 ⇒ ``result_error(code="scorecard_mismatch")``
    —— 评分卡是「公式可审计」的产物，对不上就是公式或口径错了，不能带着
    错误分值表交付。
    """
    try:
        cfg = _normalize_config(config)
        layout = resolve_project(project_dir)
        manifest = read_manifest(layout.project_dir)
        run, error = _resolve_run(layout, manifest, run_id)
        if error is not None:
            return error
        assert run is not None
        rid = str(run["run_id"])

        package = load_run_package(layout, rid)
        meta = getattr(package, "encode_meta", None) or {}
        strategy = str(meta.get("strategy") or "")
        woe_tables = meta.get("woe_tables") or {}

        missing: List[str] = []
        if package.algorithm != "lr":
            missing.append(f"algorithm 必须是 lr（当前 {package.algorithm!r}）")
        if not (strategy == "woe" or woe_tables):
            missing.append(
                "encode_meta.strategy 必须是 woe（或 woe_tables 非空）—— "
                "评分卡分值 = −factor·WOE·LR系数，没有 WOE 表就没有分值"
            )
        if missing:
            return result_needs_input(
                question={
                    "id": "scorecard_precondition",
                    "text": "评分卡仅支持 LR + WOE 编码模型：" + "；".join(missing),
                    "options": [],
                    "fields": [],
                },
                context={
                    "run_id": rid,
                    "algorithm": package.algorithm,
                    "strategy": strategy or None,
                    "n_woe_tables": len(woe_tables),
                },
            )

        coef, intercept = _lr_coefficients(package)
        if coef is None:
            return result_error(
                "analysis_failed",
                "模型包里找不到 LR 系数（coef_），无法构建评分卡",
                "重跑 model_train（algorithm=lr）",
            )
        coef_arr = np.asarray(coef, dtype=float)
        bad_index = int(package.bad_index())
        if coef_arr.ndim == 2:
            if coef_arr.shape[0] <= bad_index:
                return result_error(
                    "analysis_failed",
                    f"LR 系数行数 {coef_arr.shape[0]} 与坏类序号 {bad_index} 不匹配",
                    "核对模型包的 classes / bad_class",
                )
            coef_row = coef_arr[bad_index]
        else:
            coef_row = coef_arr
        intercept_arr = np.asarray(intercept, dtype=float).ravel()
        intercept_bad = float(intercept_arr[bad_index]) if intercept_arr.size > bad_index else float(intercept_arr[0]) if intercept_arr.size else 0.0

        features = list(package.features)
        tables = _woe_tables_for_scorecard(woe_tables, features)
        if not tables:
            return result_error(
                "analysis_failed",
                "encode_meta.woe_tables 里没有任何入模特征的 WOE 表",
                "核对训练时编码策略是否为 woe，且类别列已入模",
            )
        weights = {column: float(coef_row[features.index(column)]) for column in tables}

        base_point = float(cfg.get("base_point") or 600.0)
        pdo = float(cfg.get("pdo") or 40.0)
        base_odds = float(cfg.get("base_odds") or 1.0)
        card = build_scorecard(
            tables,
            weights,
            base_point=base_point,
            pdo=pdo,
            base_odds=base_odds,
        )
        factor = scorecard_factor(base_point=base_point, pdo=pdo, base_odds=base_odds)
        offset_total = base_point - factor * np.log(base_odds)
        intercept_points_used = -factor * float(intercept_bad)

        numeric_features = [f for f in features if f not in tables]

        consistency, consistency_warnings, check_details = _consistency_check(
            layout,
            manifest,
            cfg,
            package,
            tables,
            weights,
            numeric_features,
            coef_row,
            intercept_bad,
            base_point,
            pdo,
            base_odds,
        )

        # ---- 落 xlsx：评分卡表 + 一致性校验 sheet ----
        param_rows = [
            ["参数", "取值"],
            ["factor（pdo/ln2）", card.get("factor")],
            ["base_point", base_point],
            ["pdo", pdo],
            ["base_odds", base_odds],
            ["offset_total", card.get("offset_total")],
            ["截距贡献（−factor·β₀）", round(float(intercept_points_used), 4)],
            ["总分公式", "offset_total + 截距贡献 + Σ(−factor·WOE·LR系数)"],
            ["分数区间", card.get("score_range")],
            ["覆盖 WOE 特征数", len(tables)],
            ["数值特征", "、".join(numeric_features) if numeric_features else "（无）"],
            ["数值特征计分", "按行内连续值逐行累加（−factor·β·x），不进静态分箱表" if numeric_features else "—"],
            ["run_id", rid],
            ["生成时间", now_iso()],
        ]
        card_table_rows: List[List[Any]] = [
            ["特征", "箱", "WOE", "权重(LR系数)", "分值"],
            *[
                [row.get("feature"), row.get("bin"), row.get("woe"), row.get("weight"), row.get("points")]
                for row in card.get("points_table") or []
            ],
        ]
        if missing_rows:
            card_table_rows.append(["（缺失档）", "", "", "", ""])
            card_table_rows.extend(missing_rows)
        scorecard_sheet = param_rows + [[]] + card_table_rows

        check_header = ["行", "LR_fico_score", "scorecard_total", "abs_diff"]
        consistency_sheet: List[List[Any]] = [
            ["项", "值"],
            ["校验方法", "原始数据 → apply_encode_meta → LR predict_proba → ScoreScale 换算 fico_score；评分卡按同公式加总"],
            ["抽样行数", consistency.get("n_checked")],
            ["容差", consistency.get("tolerance")],
            ["最大偏差", consistency.get("max_abs_diff")],
            ["结论", "通过" if consistency.get("passed") else "不一致（scorecard_mismatch）"],
        ]
        if check_details:
            consistency_sheet.append([], check_header, *check_details[:50])
        else:
            consistency_sheet.append(["（无抽样数据）"])

        xlsx_path = Path(run["run_dir"]) / "scorecard.xlsx"
        _write_xlsx(xlsx_path, {"评分卡": scorecard_sheet, "一致性校验": consistency_sheet})

        warnings = consistency_warnings
        data = {
            "run_id": rid,
            "algorithm": package.algorithm,
            "scorecard": {
                "factor": card.get("factor"),
                "base_point": base_point,
                "pdo": pdo,
                "base_odds": base_odds,
                "offset_total": card.get("offset_total"),
                "intercept_points": round(float(intercept_points_used), 4),
                "n_woe_features": len(tables),
                "n_bins": len(card.get("points_table") or []),
                "n_missing_bins": len(card.get("missing_points_table") or []),
                "score_range": card.get("score_range"),
                "numeric_features": numeric_features,
            },
            "consistency": consistency,
            "scorecard_xlsx": layout.rel(xlsx_path),
        }
        if consistency.get("passed") is False:
            # ★ 校验失败仍留产物（可追溯），但结果必须是 error —— 不能带着
            #   错误分值表静默交付
            return result_error(
                "scorecard_mismatch",
                (
                    f"评分卡总分与 LR+ScoreScale 分数不一致：抽样 "
                    f"{consistency.get('n_checked')} 行，最大偏差 "
                    f"{consistency.get('max_abs_diff'):.3e} > 容差 "
                    f"{SCORE_MATCH_TOLERANCE:.0e}"
                ),
                "核对 LR 系数取的是否为坏类行、WOE 表与训练口径是否同源、标尺参数是否被覆盖",
                data=data,
                artifacts=[layout.rel(xlsx_path)],
                warnings=warnings,
            )
        if consistency.get("passed") is None:
            warnings.append("一致性校验跳过（原始数据不可读）：评分卡已生成，但未验证总分等价性")
        else:
            warnings.append(f"已写入 {layout.rel(xlsx_path)}（评分卡 + 一致性校验）")
        return result_ok(data, artifacts=[layout.rel(xlsx_path)], warnings=warnings)
    except ConfigError as exc:
        return result_error("config_invalid", exc.message, "检查 config.base_point / pdo / base_odds")
    except ManifestError as exc:
        return result_from_exception(exc)
    except (DataError, ModelError) as exc:
        return result_error(
            "analysis_failed",
            str(getattr(exc, "message", exc) or exc),
            "检查 run 产物、LR 系数与 WOE 表口径",
        )
    except Exception as exc:  # noqa: BLE001
        return result_from_exception(exc)
