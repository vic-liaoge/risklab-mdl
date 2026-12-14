"""pytest 全局夹具：确保所有测试 import 的是本仓库 ``src/`` 的代码。

★ 为什么需要它
----------------
本机 site-packages 里装着 editable 的 ``risklab-mdl-v2``，其 ``.pth`` 会在解释器
启动时把旧项目的 src 注入 ``sys.path``。不处理的话，同一进程里可能出现两份
``risklab_mdl`` 模块对象 —— pickle 报 ``not the same object``、类身份比较随机失败。

conftest 在**收集阶段**先于任何测试模块执行：把本仓库 src 放到 sys.path 最前。
配合 pytest 的 ``--import-mode=importlib``（见 pyproject 的 pytest addopts 说明），
测试模块的导入互不污染。
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

# 剔除指向其他 risklab_mdl 副本的 sys.path 条目（editable install 的 .pth 注入）
sys.path[:] = [
    entry
    for entry in sys.path
    if entry not in ("", ".") and "risklab-mdl-v2" not in entry.replace("\\", "/")
]

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
