"""对目标 Data-Juicer 的选项能力做启动时探测，避免维护无法预知合入版本的键映射表。"""

from __future__ import annotations

import re
import subprocess

# 框架在 load_suite 中注入 recipe 的顶层选项键；这些开关随 DJ 版本增删，需按目标 DJ 实际接受情况裁剪。
INJECTED_OPTION_KEYS = (
    "auto_op_parallelism",
    "adaptive_batch_size",
    "use_cache",
    "debug",
    "skip_op_error",
    "op_fusion",
    "open_tracer",
    "open_insight_mining",
    "use_checkpoint",
    "elastic_juicer_adaptive_batching",
    "open_monitor",
    "use_dag",
    "event_logging",
    "keep_stats_in_res_ds",
    "keep_hashes_in_res_ds",
)

_CACHE: dict[tuple, frozenset | None] = {}


def accepted_options(command, timeout_s=120):
    """运行 DJ 入口的 --help 并解析其接受的顶层选项名；探测失败返回 None 表示未知。"""
    key = tuple(str(part) for part in command)
    if key not in _CACHE:
        try:
            done = subprocess.run(
                list(key) + ["--help"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            text = (done.stdout or "") + (done.stderr or "")
            names = {m.group(1).split(".")[0] for m in re.finditer(r"^\s*ARG:\s+--([\w.-]+)", text, re.M)}
            _CACHE[key] = frozenset(names) if names else None
        except (OSError, subprocess.SubprocessError):
            _CACHE[key] = None
    return _CACHE[key]


def prune_injected_options(recipe, command):
    """裁剪目标 DJ 不接受的框架注入键；探测不可用时保守保留全部。

    只处理框架注入的键：用户在 recipe 中显式写的键由用户自行负责。
    返回 (dropped_keys, probe_source)。
    """
    accepted = accepted_options(command)
    if accepted is None:
        return [], None
    dropped = [key for key in INJECTED_OPTION_KEYS if key in recipe and key not in accepted]
    for key in dropped:
        recipe.pop(key)
    return dropped, "process_data --help"
