# Changelog

## [3.0.0] — 2026-12-09

V3 迭代版本：在 V2「计算层 MCP + skill 编排」基础上补齐信贷建模交付面与治理面。

### 新增能力（M 系列 · 信贷建模专家视角）

- **M1 结构化 OOT（时间外）验证**：`dataset_split` 新增第四段 `oot`
  （`field.expr_oot` 或 `oot_months` 月份列表），`split.json` 含 oot 掩码与指纹；
  `model_evaluate` 输出 oot 子集指标；`model_confirm` 可选
  `thresholds.ks_source="oot"` 按时间外 KS 确认。**oot 只进评估、结构性不进
  训练与调参**（`tune_on=oot` 仍被 `config_invalid` 拒绝）。
- **M2 LR + WOE 标准评分卡**：新工具 `model_scorecard`（仅 lr + WOE 编码 run 可用），
  由 LR 系数与 WOE 表推导逐特征逐箱分值（`score = A − B·logit`，factor=pdo/ln2，
  与 ScoreScale 同源口径）；落 `runs/<id>/scorecard.xlsx`（评分卡表 + 一致性校验 sheet）；
  **硬校验**逐客户加总分 ≡ `predict_score` 的 fico_score（容差 1e-6），不一致报
  `scorecard_mismatch`。
- **M4 类别不平衡处理**：`model_train`/`model_tune` 新增 `config.class_weight`
  （lgb/xgb → `scale_pos_weight`；sklearn 栈 → `class_weight="balanced"` 或显式映射）；
  启用事实记入 metrics.json 与模型包；坏率 <5% 时 skill 引导用户决策。

### 治理与工程（E 系列）

- **E1 `journal.jsonl` 调用审计**：14 个实质变更类工具自动落审计行
  （ts/tool/args_digest/result/run_id/artifact_paths）；只读工具不记；
  `report_build` 概览含操作时间线 —— v1「拍板留痕」以工程化方式回归。
- **E5 模型注册表**：run 条目新增 `stage`（experiment→candidate→confirmed→retired）；
  `model_evaluate` 通过 ⇒ candidate；`model_confirm` 通过 ⇒ confirmed；
  `model_score`/`model_scorecard` 仅放行 stage ∈ {candidate, confirmed}。

### P0 修复（V2 深化分析发现的泄漏路径）

- **预处理统计量 train 限定拟合**：`preprocess_apply` 读 `split/split.json` 复算
  train mask，缺失填充值（mean/median/mode）、quantile 盖帽分位点、onehot 取值清单、
  ordinal 映射**只在 train 行上拟合**（对齐 WOE 编码已有做法）；无 split 时维持全量
  拟合但 warnings 明示泄漏风险。修复过程中顺带修掉两个真 bug：mode 填充对字符串列
  的 `float()` 崩溃；drop/as_bin 条目未进 plan（缩进错误）。
- **`feature_analyze` 新增 `config.fit_scope`**（默认有 split 时 train；显式 `all`
  才全量）——初筛候选与 IV 表不再含 val/test 分布信息。
- **`auc_significance` 接线**：`model_evaluate` 每子集按 z 检验区分「噪声方向反转
  （z<1.96）」与「模型学反（z≥1.96 且 AUC<0.5）」，告警文案可区分。

### 交付面补齐

- **新工具 `model_document`**：读 run 产物生成固定 6 sheet 模型文档
  （概览/分月表现/分箱WOE/分组评估/PSI/特征重要性）落 `runs/<id>/模型文档.xlsx`。
- **新工具 `model_score`**：仅 candidate/confirmed run 可对**外部数据**出逐客户
  打分明细（predict_proba + fico_score + 多分类逐类概率），落 `runs/<id>/score/`。

### 工程

- 工具 20 → **23**；`tests/test_skill_contract.py` 与冒烟测试同步断言。
- `tests/conftest.py`：剔除 editable v2 的 sys.path 注入 + 固化
  `--import-mode=importlib`（解决双包双载导致的 pickle/断言随机失败）。
- 版本元数据：`risklab-mdl-v3` / `3.0.0`（server name / pyproject / `__version__`）。
- skill `SKILL.md`：工具集合表、环节 7 OOT 口径、环节 8 class_weight、
  环节 9 ks_source 与三个交付工具话术；`references/tools.md` 补三段。

### 测试

536 passed + 15 subtests（全量 `--import-mode=importlib` 一次通过）。
新增覆盖：OOT 四段划分与向后兼容、评分卡加总一致性、class_weight 全栈注入、
journal 落盘、stage 晋升闸门、预处理 train 限定逐位一致、学反告警两类文案。
