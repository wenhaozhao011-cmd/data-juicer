"""配置只做静态展开；预览不会导入算子、连接集群或创建运行目录。"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import yaml


class ConfigError(ValueError):
    pass


class DiskCapacityShortfall(RuntimeError):
    """磁盘空闲不足或校验 SQLite 空间耗尽；不是可见性延迟，不进入可见性重试。"""


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    loader.flatten_mapping(node)
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ConfigError("YAML 配置键必须为字符串")
        if key in result:
            raise ConfigError(f"重复的 YAML 键：{key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            value = yaml.load(stream, Loader=UniqueLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"无法读取 YAML {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"{path} 必须是 YAML 字典")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def merge(base, override):
    if not isinstance(base, dict) or not isinstance(override, dict):
        raise ConfigError("配置合并两侧必须为字典")
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _keys(value, allowed, label):
    if not isinstance(value, dict):
        raise ConfigError(f"{label} 必须为字典")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ConfigError(f"{label} 未知字段：{', '.join(sorted(unknown))}")


def _number(value, label, minimum=0, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{label} 必须为有限数值")
    if value < minimum or (integer and not isinstance(value, int)):
        raise ConfigError(f"{label} 必须{'为整数且' if integer else ''}不小于 {minimum}")
    return value


def deadline_timestamp(value):
    if value is None:
        return None
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ConfigError("deadline 必须为包含时区的 ISO 8601 时间") from exc
    if stamp.utcoffset() is None:
        raise ConfigError("deadline 必须显式包含时区，例如 +08:00")
    return stamp.timestamp()


def _absolute(value, base):
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return str((base / path).resolve()) if not path.is_absolute() else str(path.resolve())


def _recipe(value, base):
    if isinstance(value, str):
        path = Path(_absolute(value, base))
        result = read_yaml(path)
        origin = path.parent
    elif isinstance(value, dict):
        result, origin = copy.deepcopy(value), base
    else:
        raise ConfigError("recipe 必须为配置文件路径或内嵌字典")
    if result.get("dataset_path") and "://" not in result["dataset_path"]:
        result["dataset_path"] = _absolute(result["dataset_path"], origin)
    if "num_proc" in result:
        if "np" in result and result["np"] != result["num_proc"]:
            raise ConfigError("recipe.np 与 num_proc 冲突")
        result["np"] = result.pop("num_proc")
    for op in result.get("process", []) or []:
        if not isinstance(op, dict):
            continue
        for params in op.values():
            if not isinstance(params, dict):
                continue
            for key, value in params.items():
                path_parameter = key.endswith(("_path", "_dir", "_file")) or key.startswith("hf_") or "model" in key
                if not isinstance(value, str) or not path_parameter or key == "save_dir":
                    continue
                expanded = os.path.expandvars(os.path.expanduser(value))
                if "${" in expanded:
                    params[key] = expanded
                    continue
                local = expanded.startswith(("/", "./", "../")) or (origin / expanded).exists()
                params[key] = _absolute(expanded, origin) if local else expanded
    return result


def set_path(config, path, value):
    if not isinstance(path, str):
        raise ConfigError("矩阵参数路径必须为字符串")
    if path == "num_proc":
        path = "np"
    if path == "concurrency":
        _number(value, path, 1, True)
        config["np"] = value
        for op in config.get("process", []):
            next(iter(op.values()))["num_proc"] = value
        return
    if path == "batch_size":
        _number(value, path, 1, True)
        for op in config.get("process", []):
            next(iter(op.values()))["batch_size"] = value
        return
    parts = path.split(".")
    if not all(parts):
        raise ConfigError(f"非法参数路径：{path}")
    current = config
    try:
        for part in parts[:-1]:
            if isinstance(current, list):
                current = current[int(part)]
            else:
                current = current.setdefault(part, {})
        if isinstance(current, list):
            current[int(parts[-1])] = copy.deepcopy(value)
        else:
            current[parts[-1]] = copy.deepcopy(value)
    except (IndexError, ValueError, AttributeError, TypeError) as exc:
        raise ConfigError(f"参数路径不存在或类型错误：{path}") from exc


def _process(recipe):
    ops = recipe.setdefault("process", [])
    if not isinstance(ops, list):
        raise ConfigError("recipe.process 必须为列表")
    for op in ops:
        if not isinstance(op, dict) or len(op) != 1:
            raise ConfigError("每个 process 条目必须恰好包含一个算子")
        name, params = next(iter(op.items()))
        if not isinstance(name, str):
            raise ConfigError("算子名必须为字符串")
        if params is None:
            op[name] = {}
        elif not isinstance(params, dict):
            raise ConfigError(f"算子 {name} 参数必须为字典")


def load_suite(path, overrides=None):
    path = Path(path).resolve()
    raw = merge(read_yaml(path), overrides or {})
    _keys(
        raw,
        {
            "schema_version",
            "name",
            "output_dir",
            "recipe",
            "cases",
            "matrix",
            "execution",
            "validation",
            "workload",
            "environment",
            "statistics",
            "level",
            "datasets",
            "fault",
        },
        "suite",
    )
    if raw.get("schema_version", 1) not in (1, "1.0"):
        raise ConfigError("不支持的 schema_version")
    base = path.parent
    execution = merge(
        {
            "backend": "local",
            "command": [sys.executable, "-m", "data_juicer.tools.process_data"],
            "warmups": 1,
            "repeats": 5,
            "timeout_s": 1800,
            "deadline": None,
            "cleanup_grace_s": 3,
            "sample_interval_s": 0.5,
            "output_visibility_timeout_s": 0,
            "output_visibility_poll_s": 2,
            "gpu": True,
            "offline": True,
            "retries": 0,
            "fail_fast": False,
            "max_runs": 10000,
            "shuffle": False,
            "seed": 42,
            "soak_duration_s": 0,
            "resident_duration_s": 0,
            "cleanup_success": "scratch",
            "env": {},
            "cwd": str(base),
            "before_run": [],
            "page_cache_state": "uncontrolled",
            "model_probe_command": [],
            "ray_topology_address": None,
            "temp_root": "/tmp" if sys.platform == "darwin" else tempfile.gettempdir(),
            "min_free_bytes": 0,
            "ray_jobs": {},
        },
        raw.get("execution", {}),
    )
    _keys(
        execution,
        {
            "backend",
            "command",
            "warmups",
            "repeats",
            "timeout_s",
            "deadline",
            "cleanup_grace_s",
            "sample_interval_s",
            "output_visibility_timeout_s",
            "output_visibility_poll_s",
            "gpu",
            "offline",
            "retries",
            "fail_fast",
            "max_runs",
            "shuffle",
            "seed",
            "env",
            "cwd",
            "before_run",
            "page_cache_state",
            "ray_jobs",
            "model_probe_command",
            "ray_topology_address",
            "temp_root",
            "min_free_bytes",
            "soak_duration_s",
            "resident_duration_s",
            "cleanup_success",
        },
        "execution",
    )
    if execution["backend"] not in ("local", "ray_jobs"):
        raise ConfigError("execution.backend 仅支持 local / ray_jobs")
    if execution["cleanup_success"] not in ("none", "scratch", "scratch_and_artifacts"):
        raise ConfigError("cleanup_success 仅支持 none / scratch / scratch_and_artifacts；失败运行始终保留")
    for key in ("warmups", "retries", "seed", "min_free_bytes"):
        _number(execution[key], key, 0, True)
    for key in ("repeats", "max_runs"):
        _number(execution[key], key, 1, True)
    for key in ("timeout_s", "sample_interval_s", "cleanup_grace_s", "output_visibility_poll_s"):
        _number(execution[key], key, 0.01)
    _number(execution["output_visibility_timeout_s"], "output_visibility_timeout_s", 0)
    _number(execution["soak_duration_s"], "soak_duration_s", 0)
    _number(execution["resident_duration_s"], "resident_duration_s", 0)
    if execution["soak_duration_s"] and execution["resident_duration_s"]:
        raise ConfigError("soak_duration_s（多轮独立进程）与 resident_duration_s（单进程常驻）请分开套件")
    if execution["resident_duration_s"] and execution["resident_duration_s"] >= execution["timeout_s"]:
        raise ConfigError("resident_duration_s 必须小于 timeout_s，并为启动与导出留出余量")
    deadline_timestamp(execution["deadline"])
    if execution["deadline"] is not None:
        execution["deadline"] = str(execution["deadline"])
    for key in ("command", "before_run", "model_probe_command"):
        value = execution[key]
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise ConfigError(f"execution.{key} 必须为参数列表，不接受 shell 字符串")
    if not execution["command"]:
        raise ConfigError("execution.command 不能为空")
    for key in ("gpu", "offline", "fail_fast", "shuffle"):
        if not isinstance(execution[key], bool):
            raise ConfigError(f"execution.{key} 必须为布尔值")
    if not isinstance(execution["env"], dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in execution["env"].items()
    ):
        raise ConfigError("execution.env 必须为字符串字典")
    execution["cwd"] = _absolute(execution["cwd"], base)
    execution["temp_root"] = _absolute(execution["temp_root"], base)
    if os.name == "posix" and len(os.fsencode(execution["temp_root"])) > 60:
        raise ConfigError("execution.temp_root 过长，需使用短路径以容纳多进程 Unix socket，例如 /tmp")
    if execution["page_cache_state"] not in ("uncontrolled", "warm", "cold"):
        raise ConfigError("page_cache_state 仅支持 uncontrolled / warm / cold")
    if execution["page_cache_state"] == "cold" and not execution["before_run"]:
        raise ConfigError("冷页缓存必须显式提供 before_run；框架不自动提权清理系统缓存")
    ray = execution["ray_jobs"]
    _keys(
        ray,
        {
            "address",
            "runtime_env",
            "headers_env",
            "request_timeout_s",
            "entrypoint_num_cpus",
            "entrypoint_num_gpus",
            "entrypoint_resources",
            "python",
            "shared_root",
        },
        "ray_jobs",
    )
    if "request_timeout_s" in ray:
        _number(ray["request_timeout_s"], "ray_jobs.request_timeout_s", 0.01)
    for key in ("entrypoint_num_cpus", "entrypoint_num_gpus"):
        if key in ray:
            _number(ray[key], f"ray_jobs.{key}", 0)
    for key in ("runtime_env", "headers_env", "entrypoint_resources"):
        if key in ray and not isinstance(ray[key], dict):
            raise ConfigError(f"ray_jobs.{key} 必须为字典")
    if execution["ray_topology_address"] and not str(execution["ray_topology_address"]).startswith(
        ("http://", "https://")
    ):
        raise ConfigError("ray_topology_address 必须为 Ray Dashboard HTTP(S) 地址")
    if execution["backend"] == "ray_jobs":
        if not str(ray.get("address", "")).startswith(("http://", "https://")):
            raise ConfigError("ray_jobs.address 必须为 Ray Dashboard HTTP(S) 地址")
        if not ray.get("shared_root"):
            raise ConfigError("ray_jobs 必须设置 shared_root，且本机和远端以同一绝对路径挂载")
        ray["shared_root"] = _absolute(ray["shared_root"], base)
    stats = merge(
        {
            "min_op_time_s": 30,
            "min_repeats": 5,
            "max_cv": 0.05,
            "rerun_high_cv": True,
            "regression_threshold": 0.05,
            "bootstrap_samples": 2000,
            "stability_max_throughput_drop": 0.1,
            "stability_max_rss_growth": 0.25,
            "stability_max_handle_growth": 64,
            "stability_max_thread_growth": 16,
        },
        raw.get("statistics", {}),
    )
    _keys(
        stats,
        {
            "min_op_time_s",
            "min_repeats",
            "max_cv",
            "rerun_high_cv",
            "regression_threshold",
            "bootstrap_samples",
            "stability_max_throughput_drop",
            "stability_max_rss_growth",
            "stability_max_handle_growth",
            "stability_max_thread_growth",
        },
        "statistics",
    )
    for key in (
        "min_op_time_s",
        "max_cv",
        "regression_threshold",
        "stability_max_throughput_drop",
        "stability_max_rss_growth",
        "stability_max_handle_growth",
        "stability_max_thread_growth",
    ):
        _number(stats[key], key, 0)
    for key in ("min_repeats", "bootstrap_samples"):
        _number(stats[key], key, 1, True)
    if not isinstance(stats["rerun_high_cv"], bool):
        raise ConfigError("rerun_high_cv 必须为布尔值")
    root_recipe = _recipe(raw.get("recipe", {}), base)
    cases = raw.get("cases", [{"name": "default"}])
    if not isinstance(cases, list) or not cases:
        raise ConfigError("cases 必须为非空列表")
    datasets = raw.get("datasets", [{}])
    if not isinstance(datasets, list) or not datasets or not all(isinstance(x, dict) for x in datasets):
        raise ConfigError("datasets 必须为字典列表")
    dataset_names = set()
    for dataset in datasets:
        _keys(dataset, {"name", "path", "manifest", "workload", "validation"}, "dataset")
        name = dataset.get("name")
        if name is not None:
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in dataset_names:
                raise ConfigError("dataset.name 必须唯一且只含字母、数字、点、下划线或横线")
            dataset_names.add(name)
    groups, names = [], set()
    for case in cases:
        _keys(case, {"name", "recipe", "matrix", "validation", "workload", "level", "environment", "fault"}, "case")
        name = case.get("name", "default")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in names:
            raise ConfigError(f"case.name 必须唯一且只含字母、数字、点、下划线或横线：{name}")
        names.add(name)
        recipe = merge(root_recipe, _recipe(case.get("recipe", {}), base))
        _process(recipe)
        matrix = merge(raw.get("matrix", {}), case.get("matrix", {}))
        if not isinstance(matrix, dict) or not all(isinstance(v, list) and v for v in matrix.values()):
            raise ConfigError("matrix 的每个参数必须为非空列表")
        top_aliases = set(matrix) & {"np", "num_proc", "concurrency"}
        if len(top_aliases) > 1:
            raise ConfigError("matrix 的 np / num_proc / concurrency 不能同时设置")
        if "concurrency" in matrix and any(key.startswith("process.") and key.endswith(".num_proc") for key in matrix):
            raise ConfigError("concurrency 与逐算子 num_proc 矩阵不能同时设置")
        if "batch_size" in matrix and any(key.startswith("process.") and key.endswith(".batch_size") for key in matrix):
            raise ConfigError("batch_size 与逐算子 batch_size 矩阵不能同时设置")
        combinations = math.prod(len(v) for v in matrix.values()) * len(datasets)
        if combinations > execution["max_runs"]:
            raise ConfigError("参数矩阵超过 max_runs 限制")
        if "dataset_path" in matrix and "datasets" in raw:
            raise ConfigError("datasets 与 dataset_path 矩阵不能混用，以免输入与校验参考错配")
        fault = merge(raw.get("fault", {}), case.get("fault", {}))
        if not isinstance(fault, dict):
            raise ConfigError("fault 必须为字典")
        if fault:
            _keys(fault, {"signal", "after_s", "require_checkpoint_resume"}, "fault")
            fault = {"signal": "SIGKILL", "require_checkpoint_resume": False, **fault}
            if fault["signal"] not in ("SIGINT", "SIGTERM", "SIGKILL"):
                raise ConfigError("fault.signal 仅支持 SIGINT / SIGTERM / SIGKILL")
            if "after_s" not in fault:
                raise ConfigError("fault.after_s 必须显式设置注入时刻")
            _number(fault["after_s"], "fault.after_s", 0.01)
            if fault["after_s"] >= execution["timeout_s"]:
                raise ConfigError("fault.after_s 必须小于 execution.timeout_s")
            if not isinstance(fault["require_checkpoint_resume"], bool):
                raise ConfigError("fault.require_checkpoint_resume 必须为布尔值")
            if fault["require_checkpoint_resume"] and fault["signal"] != "SIGINT":
                raise ConfigError("Data-Juicer 仅在 Python 异常退出路径写检查点；续跑验证须使用 SIGINT")
            if execution["backend"] != "local" or os.name != "posix":
                raise ConfigError("故障注入目前仅支持 POSIX 本机后端")
            if execution["soak_duration_s"]:
                raise ConfigError("fault 与 soak_duration_s 不能同时设置：故障轮会切断连续长稳时长")
            if execution["resident_duration_s"]:
                raise ConfigError("fault 与 resident_duration_s 不能同时设置：故障会终止常驻进程")
        for dataset, values in itertools.product(datasets, itertools.product(*matrix.values())):
            resolved = copy.deepcopy(recipe)
            parameters = dict(zip(matrix, values))
            if dataset.get("path"):
                resolved["dataset_path"] = _absolute(dataset["path"], base)
            for key, value in parameters.items():
                set_path(resolved, key, value)
            if "dataset_path" in parameters:
                resolved["dataset_path"] = _absolute(resolved["dataset_path"], base)
            resolved = _recipe(resolved, base)
            _process(resolved)
            mode = resolved.setdefault("executor_type", "default")
            if mode == "local":
                mode = resolved["executor_type"] = "default"
            if mode not in ("default", "ray"):
                raise ConfigError("性能框架目前支持 default/local 和 ray 普通执行器")
            resolved.setdefault("np", 1)
            _number(resolved["np"], "np", 1, True)
            resolved.setdefault("auto_op_parallelism", False)
            resolved.setdefault("adaptive_batch_size", False)
            resolved.setdefault("use_cache", False)
            # external-v3 测量合同前提：debug 供生效并发核验，keep_stats/keep_hashes 供正确性校验。
            # 勿单独改动默认值：会改变 suite_hash 与历史基线口径；若必须改须 bump external-v4 并以 comparison_identity 区分。
            resolved.setdefault("debug", True)
            resolved.setdefault("skip_op_error", False)
            resolved.setdefault("op_fusion", False)
            resolved.setdefault("open_tracer", False)
            resolved.setdefault("open_insight_mining", False)
            resolved.setdefault("use_checkpoint", False)
            resolved.setdefault("elastic_juicer_adaptive_batching", False)
            resolved.setdefault("open_monitor", False)
            resolved.setdefault("use_dag", mode == "ray")
            resolved.setdefault("event_logging", {"enabled": True})
            resolved.setdefault("export_type", "jsonl")
            # 同上：偏离 DJ 导出默认（false）是校验需要，改动须 bump external-v4。
            resolved.setdefault("keep_stats_in_res_ds", True)
            resolved.setdefault("keep_hashes_in_res_ds", True)
            controlled = any(k.split(".")[-1] in ("np", "num_proc", "concurrency", "batch_size") for k in matrix)
            if controlled and (
                resolved["auto_op_parallelism"]
                or resolved["adaptive_batch_size"]
                or resolved["elastic_juicer_adaptive_batching"]
            ):
                raise ConfigError("并发/批大小矩阵必须关闭自动并发及所有自适应批处理开关")
            for key in (
                "auto_op_parallelism",
                "adaptive_batch_size",
                "debug",
                "skip_op_error",
                "use_cache",
                "op_fusion",
                "open_tracer",
                "open_insight_mining",
                "use_checkpoint",
                "open_monitor",
                "use_dag",
                "elastic_juicer_adaptive_batching",
            ):
                if not isinstance(resolved[key], bool):
                    raise ConfigError(f"recipe.{key} 必须为布尔值")
            for op in resolved["process"]:
                params = next(iter(op.values()))
                params.setdefault("num_proc", resolved["np"])
                if controlled and (params.get("auto_op_parallelism") or params.get("adaptive_batching")):
                    raise ConfigError("受控矩阵不允许逐算子开启自动并发或自适应批处理")
                for option in ("auto_op_parallelism", "adaptive_batching", "skip_op_error"):
                    if option in params and not isinstance(params[option], bool):
                        raise ConfigError(f"算子 {option} 必须为布尔值")
                if params.get("runtime_env") is not None:
                    if not isinstance(params["runtime_env"], dict):
                        raise ConfigError("算子 runtime_env 必须为字典")
                    variables = params["runtime_env"].get("env_vars", {})
                    if not isinstance(variables, dict) or not all(
                        isinstance(k, str) and isinstance(v, str) for k, v in variables.items()
                    ):
                        raise ConfigError("runtime_env.env_vars 必须为字符串字典")
                _number(params["num_proc"], "算子 num_proc", 1, True)
                if "batch_size" in params:
                    _number(params["batch_size"], "算子 batch_size", 1, True)
            if resolved.get("export_shard_size", 0) or resolved.get("encrypt_before_export"):
                raise ConfigError("基准校验要求未加密 JSONL，请关闭显式分片与加密导出")
            if mode == "ray" and resolved.get("use_checkpoint"):
                raise ConfigError("普通 RayExecutor 不支持 checkpoint；不能以该参数宣称远端恢复")
            level = case.get("level", raw.get("level", "L1"))
            if level not in ("L0", "L1", "L2", "L3", "L4"):
                raise ConfigError("level 必须为 L0–L4")
            if (execution["soak_duration_s"] or execution["resident_duration_s"]) and level != "L4":
                raise ConfigError("soak_duration_s / resident_duration_s 仅用于 L4 持续负载")
            if level in ("L1", "L2") and len(resolved["process"]) != 1:
                raise ConfigError("L1/L2 必须恰好包含一个算子；空列表用 L0，流水线用 L3")
            if fault:
                if level != "L4" or mode != "default":
                    raise ConfigError("fault 仅用于 L4 的本机 DefaultExecutor；Ray 远端任务无法在此证明清理")
                if fault["require_checkpoint_resume"] and not resolved["use_checkpoint"]:
                    raise ConfigError("require_checkpoint_resume 需要 recipe.use_checkpoint: true")
            workload = merge(merge(raw.get("workload", {}), case.get("workload", {})), dataset.get("workload", {}))
            if dataset.get("manifest"):
                workload["manifest"] = _absolute(dataset["manifest"], base)
            if workload.get("manifest"):
                workload["manifest"] = _absolute(workload["manifest"], base)
            _keys(
                workload,
                {
                    "manifest",
                    "media_keys",
                    "input_tokens",
                    "input_pixels",
                    "input_images",
                    "input_media_seconds",
                    "metadata",
                    "probe_media",
                    "tokenizer",
                    "media_root",
                },
                "workload",
            )
            if "media_keys" in workload:
                _keys(workload["media_keys"], {"image", "audio", "video"}, "workload.media_keys")
                if any(
                    not isinstance(v, list) or not v or not all(isinstance(k, str) and k for k in v)
                    for v in workload["media_keys"].values()
                ):
                    raise ConfigError("media_keys 的值必须为非空字段名列表")
            if "metadata" in workload and not isinstance(workload["metadata"], dict):
                raise ConfigError("workload.metadata 必须为字典")
            for key in ("input_tokens", "input_pixels", "input_images", "input_media_seconds"):
                if key in workload:
                    _number(workload[key], f"workload.{key}", 0)
            if "probe_media" in workload and not isinstance(workload["probe_media"], bool):
                raise ConfigError("workload.probe_media 必须为布尔值")
            for key in ("tokenizer", "media_root"):
                if workload.get(key):
                    workload[key] = _absolute(workload[key], base)
            validation = merge(
                merge(raw.get("validation", {}), case.get("validation", {})), dataset.get("validation", {})
            )
            from .data import validate_rules

            validate_rules(validation)
            for key in ("golden", "filter_reference", "duplicate_pairs"):
                if validation.get(key):
                    validation[key] = _absolute(validation[key], base)
            environment = merge(raw.get("environment", {}), case.get("environment", {}))
            for key in ("model_files", "model_revisions"):
                if key in environment and not isinstance(environment[key], dict):
                    raise ConfigError(f"environment.{key} 必须为字典")
            if "expected_ray_nodes" in environment:
                _number(environment["expected_ray_nodes"], "expected_ray_nodes", 1, True)
            if environment.get("model_files"):
                if any(
                    not isinstance(k, str)
                    or not k
                    or (v is not None and (not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v)))
                    for k, v in environment["model_files"].items()
                ):
                    raise ConfigError("model_files 必须为文件路径到 SHA-256（或 null 实测）的映射")
                environment["model_files"] = {_absolute(k, base): v for k, v in environment["model_files"].items()}
            if any(
                not isinstance(k, str) or not isinstance(v, str) or not v
                for k, v in environment.get("model_revisions", {}).items()
            ):
                raise ConfigError("model_revisions 必须为非空版本字符串字典")
            group = {
                "name": name,
                "dataset_name": dataset.get("name"),
                "level": level,
                "recipe": resolved,
                "parameters": parameters,
                "validation": validation,
                "workload": workload,
                "environment": environment,
            }
            if fault:
                group["fault"] = copy.deepcopy(fault)
            group["group_id"] = fingerprint(group)[:20]
            groups.append(group)
    if len({g["group_id"] for g in groups}) != len(groups):
        raise ConfigError("矩阵包含重复组合")
    expected_runs = (execution["warmups"] + execution["repeats"]) * (execution["retries"] + 1)
    if stats["rerun_high_cv"]:
        expected_runs += execution["repeats"]
    if len(groups) * expected_runs > execution["max_runs"]:
        raise ConfigError("展开后的运行次数超过 max_runs")
    output = _absolute(raw.get("output_dir", "benchmark_results"), base)
    for group in groups:
        source = group["recipe"].get("dataset_path")
        if source and "://" not in source:
            source = Path(source).resolve()
            if source == Path(output) or (source.is_dir() and Path(output).is_relative_to(source)):
                raise ConfigError("结果目录不能位于输入数据目录内")
    if execution["backend"] == "ray_jobs" and not Path(output).is_relative_to(ray["shared_root"]):
        raise ConfigError("Ray Jobs output_dir 必须位于 shared_root 下")
    result = {
        "schema_version": "1.0",
        "name": raw.get("name", path.stem),
        "source": str(path),
        "output_dir": output,
        "execution": execution,
        "statistics": stats,
        "groups": groups,
    }
    identity = copy.deepcopy(result)
    identity["execution"].pop("deadline", None)
    result["suite_hash"] = fingerprint(identity)
    return result


def render_recipe(group, run_dir, temp_dir=None):
    run_dir = Path(run_dir).resolve()
    recipe = copy.deepcopy(group["recipe"])

    def substitute(value):
        if isinstance(value, str):
            return value.replace("${RUN_DIR}", str(run_dir)).replace("${ARTIFACTS_DIR}", str(run_dir / "artifacts"))
        if isinstance(value, dict):
            return {k: substitute(v) for k, v in value.items()}
        if isinstance(value, list):
            return [substitute(v) for v in value]
        return value

    recipe = substitute(recipe)
    work_dir = run_dir / "work" / run_dir.name
    recipe.update(
        {
            "work_dir": str(work_dir),
            "job_id": run_dir.name,
            "export_path": str(run_dir / "output" / "data.jsonl"),
            "export_type": "jsonl",
            "ds_cache_dir": str(run_dir / "cache"),
            "temp_dir": str(temp_dir or run_dir / "tmp"),
            "event_log_dir": str(work_dir / "logs"),
            "checkpoint_dir": str(work_dir / "checkpoint"),
            "partition_dir": str(work_dir / "partitions"),
        }
    )
    for index, op in enumerate(recipe["process"]):
        name, params = next(iter(op.items()))
        if "save_dir" in params:
            params["save_dir"] = str(run_dir / "artifacts" / f"{index}-{name}")
        if "stats_export_path" in params:
            params["stats_export_path"] = str(run_dir / "output" / f"{index}-{name}-stats.jsonl")
        if "work_dir" in params:
            params["work_dir"] = str(work_dir / f"{index}-{name}")
    return recipe
