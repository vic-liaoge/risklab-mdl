# 新人验收：用已有标签的 CSV 做一个可核对的基线

这是一条本地、信贷二分类的练习路径。只使用允许建模且在决策时点可取得的字段，先确认样本单位、标签与时间口径。这里不从 Excel 或事件记录生成标签，也不把通过阈值当作独立审批。

## 数据与准备

准备一个 CSV：一行一笔申请，示例字段为 x（申请时可取得的数值特征）、y（0 好、1 坏）和 month（YYYY-MM）。至少三个批次，每段都有好、坏样本。不要把贷后更新字段、客户身份或结果指标送进模型。仅当样本及表现期已成熟时才可把 y=0 解释为好；未知结果留空，再解释排除分母。下面的月份与阈值仅供合成验收，不是业务默认值。

| 次序 | MCP 操作 | 应看到的可核查结果 |
|---|---|---|
| 1 | dataset_load，本地 CSV 路径 | 返回项目目录和列推断。确认标签与坏类，不接受自动猜测 |
| 2 | dataset_profile，config.target 为 {"column":"y","task":"binary","labels":{"0":"good","1":"bad"}} | 画像显示好、坏、缺失分别有多少；核对 total = good + bad + missing |
| 3 | dataset_split，按事先决定的月份固定开发与留出 | 样本分组和指纹记录在 split/split.json；不要根据留出表现改划分 |
| 4 | feature_analyze，config.features=["x"]，config.fit_scope="train" | 特征分析只在 train 子集拟合。划分不可复算时停止，不改全量 |
| 5 | model_train，config={"algorithm":"lr","features":["x"],"holdout_policy":"defer"} | 保存候选 run 和拟合口径；此时只看训练与开发验证，不展示 test/OOT 指标 |
| 6 | 选定候选后调用 model_evaluate，传 run_id | 第一次查看留出表现；返回 evaluation_id，记录具体样本数、指标及评价版本 |
| 7 | model_confirm，传 run_id，thresholds.ks_source="test" 或 "oot"（按事先的业务规则） | 无有效留出评价不确认。确认的 KS/AUC 与分母来自指定子集；不代表独立复核或上线 |
| 8 | report_build，传项目目录 | 生成 reports/结果汇总.xlsx、reports/过程报告.md；同时保留审计日志与评价 JSON |

在第 3 步，月份表达式示例：

~~~json
{
  "mode": "field",
  "field": {
    "expr_train": "month == '2026-01'",
    "expr_val": "month == '2026-02'",
    "expr_test": "month == '2026-03'"
  }
}
~~~

如果存储标识也在输入表中，避免将其作为普通特征。正式采用前应由独立复核人检查重复实体、样本成熟情况、特征可获得时间，以及留出数据是否曾被用于挑模型。时间列存在时输出的 PSI 是单独的跨期稳定性证据，不和单一子集的 KS/AUC 混写为一个统计口径。

## 续做、复评和不能继续时

- 换一个聊天时，把项目目录和 run_id 给新聊天，以 manifest.json 和 run 产物为准。对话本身不是审计记录。
- 如果修改了划分成员或模型输入，不能用新口径覆盖旧 run。恢复原输入，或在新口径上重新训练。若原始 CSV 同名换内容，另存新文件名，再建立项目。
- metrics.json 和 evaluation/ 是最新兼容视图；原指标和每次评价的指标 JSON 在 runs/<run_id>/evaluation_history/，不是原始数据或图表的完整快照。
- 数据不齐、没有评价证据或模型未达标准时，记录具体缺项和受影响环节，不把未知结果写成差或好。
- 含预处理的包只有在有原始输入回放证明时才能打分。当前只支持已有划分、内存处理、纯文本 WOE 的 LR 窄路径；训练样本逐行对照通过方可发布回放元数据。混合变换和已落盘的加工数据继续阻断。原始评分请调用 model_score，不要传预编码列。

## 可自动验证的合成用例

~~~sh
python -m pytest -q tests/test_server_smoke.py -k beginner
~~~

该测试会启动真实 MCP stdio 服务，使用合成数据从 CSV 导入走到报告。不代表真实信贷数据能直接投入生产。

