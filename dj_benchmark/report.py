"""排除预热/无效测量的统计、扩展性和非参数版本回归报告。"""

from __future__ import annotations

import csv
import html
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .config import canonical, fingerprint
from .execution import atomic_json

RESIDENT_REQUIRED_METRICS = ("memory_change_ratio", "handle_growth", "thread_growth")


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * fraction
    left, right = math.floor(index), math.ceil(index)
    return values[left] + (values[right] - values[left]) * (index - left)


def distribution(values):
    values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    if not values:
        return {
            "n": 0,
            "median": None,
            "min": None,
            "max": None,
            "iqr": None,
            "cv": None,
            "mean": None,
            "stdev": None,
            "p95": None,
            "values": [],
        }
    mean = statistics.mean(values)
    deviation = statistics.stdev(values) if len(values) > 1 else None
    return {
        "n": len(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "iqr": percentile(values, 0.75) - percentile(values, 0.25),
        "mean": mean,
        "stdev": deviation,
        "cv": deviation / mean if deviation is not None and mean > 0 else None,
        "p95": percentile(values, 0.95),
        "values": values,
    }


def bootstrap_median_ci(values, samples=2000, seed=42, check=lambda: None):
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    medians = []
    for _ in range(samples):
        check()
        medians.append(statistics.median(rng.choices(values, k=len(values))))
    return [percentile(medians, 0.025), percentile(medians, 0.975)]


def compare(baseline, current, threshold=0.05, samples=2000, check=lambda: None):
    before, after = distribution(baseline), distribution(current)
    result = {
        "status": "insufficient_samples",
        "change_ratio": None,
        "baseline_ci95": None,
        "current_ci95": None,
        "method": "independent_bootstrap_median_95ci_nonoverlap",
        "regression": False,
    }
    if min(before["n"], after["n"]) < 5 or before["median"] <= 0:
        return result
    result["change_ratio"] = after["median"] / before["median"] - 1
    left = result["baseline_ci95"] = bootstrap_median_ci(before["values"], samples, 42, check)
    right = result["current_ci95"] = bootstrap_median_ci(after["values"], samples, 43, check)
    result["regression"] = result["change_ratio"] > threshold and right[0] > left[1]
    result["status"] = "regression" if result["regression"] else "no_significant_regression"
    return result


def _metric(result, key):
    if key in result:
        return result[key]
    if key.startswith("resource."):
        return (result.get("resources") or {}).get(key.split(".", 1)[1])
    if key.startswith("e2e."):
        return (result.get("end_to_end_throughput") or {}).get(key.split(".", 1)[1])
    if key.startswith("cleanup."):
        return (result.get("directory_cleanup") or {}).get(key.split(".", 1)[1])
    return result.get("throughput", {}).get(key)


def comparison_identity(result, scaling=False):
    recipe = json.loads(json.dumps(result.get("recipe", {})))
    for key in (
        "work_dir",
        "job_id",
        "export_path",
        "ds_cache_dir",
        "temp_dir",
        "dataset_path",
        "event_log_dir",
        "checkpoint_dir",
        "partition_dir",
    ):
        recipe.pop(key, None)
    for op in recipe.get("process", []):
        params = next(iter(op.values()))
        for key in ("save_dir", "stats_export_path", "work_dir"):
            params.pop(key, None)
        if scaling:
            params.pop("num_proc", None)
    if scaling:
        recipe.pop("np", None)
    environment = result.get("environment", {})
    hardware = {
        key: environment.get(key)
        for key in (
            "instance_type",
            "cpu_model",
            "physical_cores",
            "logical_cores",
            "memory_bytes",
            "architecture",
            "platform",
            "python",
            "page_cache_state",
            "cpu_governor",
            "numa",
            "disk_type",
            "filesystem",
            "image_digest",
        )
    }
    hardware["packages"] = {k: v for k, v in environment.get("packages", {}).items() if k != "py-data-juicer"}
    media_libraries = (environment.get("native_libraries") or {}).get("media_libraries") or {}
    if media_libraries:
        # 只按库名与内容 Hash 判定可比，机器相关的绝对路径不参与；未显式指定时保持旧身份不变。
        hardware["media_libraries"] = {name: item.get("sha256") for name, item in sorted(media_libraries.items())}
    hardware["gpu"] = [
        {k: gpu.get(k) for k in ("name", "driver")} for gpu in (result.get("resources") or {}).get("gpu") or []
    ]
    topology = result.get("ray_topology", {})
    hardware["ray_nodes"] = topology.get("alive_node_count")
    from .execution import ray_node_state

    # 只取稳定的容量字段；可用内存和节点 IP 资源随运行变化，不参与可比身份。
    hardware["ray_node_resources"] = sorted(
        [
            canonical(
                {
                    "cpus": n.get("cpus"),
                    "mem_total": (n.get("mem") or [None])[0],
                    "gpus": [gpu.get("name") for gpu in n.get("gpus") or [] if isinstance(gpu, dict)],
                    "resources": {
                        k: v
                        for k, v in (
                            n.get("resourcesTotal") or (n.get("raylet") or {}).get("resourcesTotal") or {}
                        ).items()
                        if not k.startswith("node:")
                    },
                }
            )
            for n in topology.get("nodes", [])
            if ray_node_state(n) == "ALIVE"
        ]
    )
    identity = {
        "name": result.get("name"),
        "recipe": recipe,
        "dataset": result.get("dataset_sha256"),
        "models": sorted((result.get("model_hashes") or {}).values()),
        "model_revisions": environment.get("model_revisions"),
        "environment": hardware,
        "level": result.get("level"),
        "backend": result.get("backend"),
        "workload": {
            k: result.get(k)
            for k in ("input_records", "input_bytes", "input_tokens", "input_pixels", "input_media_seconds")
        },
        "validation_identity": result.get("validation_identity"),
        "measurement_contract": result.get("measurement_contract", "external-v2"),
    }
    if result.get("fault"):
        # 故障组与同配方的正常组不可混为一组；无故障时不加键，保持旧身份。
        identity["fault"] = {k: result["fault"].get(k) for k in ("signal", "after_s")}
    return fingerprint(identity)


def measurement_identity(result):
    """同组重复必须来自同一源码；跨版本回归仍使用 comparison_identity。"""
    environment = result.get("environment", {})
    version = {
        key: environment.get(key) for key in ("git_commit", "git_dirty", "source_sha256", "lockfiles", "dj_version")
    }
    version["packages"] = environment.get("packages", {})
    return fingerprint({"comparison": comparison_identity(result), "version": version})


def equivalence_identity(result):
    """只忽略执行资源与已知映射差异，业务阈值仍参与身份。"""
    from .catalog import RAY_MAPPING

    reverse = {value: key for key, value in RAY_MAPPING.items()}
    operations = []
    tuning = {
        "num_proc",
        "batch_size",
        "num_cpus",
        "num_gpus",
        "accelerator",
        "memory",
        "runtime_env",
        "save_dir",
        "work_dir",
        "stats_export_path",
        "backend",
        "dedup_set_num",
        "union_find_parallel_num",
        "minhash_batch_size",
    }
    for op in result.get("recipe", {}).get("process", []):
        name, params = next(iter(op.items()))
        operations.append({reverse.get(name, name): {k: v for k, v in params.items() if k not in tuning}})
    return fingerprint(
        {
            "operations": operations,
            "dataset": result.get("dataset_sha256"),
            "validation": result.get("validation_identity"),
            "models": sorted((result.get("model_hashes") or {}).values()),
            "model_revisions": result.get("environment", {}).get("model_revisions"),
        }
    )


def overhead_identity(result):
    reference = json.loads(json.dumps(result))
    reference.update(name="L0-reference", level="L0", validation_identity=None)
    recipe = reference.setdefault("recipe", {})
    recipe["process"] = []
    recipe["op_fusion"] = False
    return comparison_identity(reference)


def stability_summary(rows, target_s):
    """只累计同一会话内连续成功轮次；跨恢复与失败前后的时长不能拼成一次长稳。"""
    sessions = defaultdict(list)
    for row in sorted(rows, key=lambda r: r.get("started_at", "")):
        if row.get("session_id") and not row.get("is_warmup"):
            sessions[row["session_id"]].append(row)
    segments = []
    for session_id, values in sessions.items():
        current = []
        for row in values:
            if row.get("valid") and row.get("status") == "success" and row.get("wall_time_s", 0) > 0:
                current.append(row)
            else:
                if current:
                    segments.append((session_id, current))
                current = []
        if current:
            segments.append((session_id, current))
    session_id, best = max(segments, key=lambda item: sum(r["wall_time_s"] for r in item[1]), default=(None, []))
    active = sum(row["wall_time_s"] for row in best)
    points = [
        {
            "run_id": row["run_id"],
            "wall_time_s": row["wall_time_s"],
            "records_per_s": (
                row.get("input_records", 0) / row["wall_time_s"] if row.get("input_records") is not None else None
            ),
            "rss_peak_bytes": (row.get("resources") or {}).get("proc_tree_rss_peak_bytes"),
        }
        for row in best
    ]
    span = None
    if best and best[0].get("started_at") and best[-1].get("finished_at"):
        from datetime import datetime

        span = (
            datetime.fromisoformat(best[-1]["finished_at"]) - datetime.fromisoformat(best[0]["started_at"])
        ).total_seconds()

    def change(key):
        if len(points) < 6:
            return None
        width = max(2, len(points) // 3)
        first = [p[key] for p in points[:width] if p[key] is not None]
        last = [p[key] for p in points[-width:] if p[key] is not None]
        if len(first) != width or len(last) != width or statistics.median(first) <= 0:
            return None
        return statistics.median(last) / statistics.median(first) - 1

    return {
        "target_processing_s": target_s,
        "successful_processing_s": active,
        "duration_achieved": bool(target_s > 0 and active >= target_s),
        "session_id": session_id,
        "cycles": len(best),
        "session_count": len(sessions),
        "span_s": span,
        "duty_cycle": active / span if span and span >= active else None,
        "throughput_change_ratio": change("records_per_s"),
        "rss_peak_change_ratio": change("rss_peak_bytes"),
        "points": points,
        "scope": (
            "consecutive_independent_process_cycles_not_single_worker_lifetime; "
            "gaps_excluded; failures_split_segments"
        ),
    }


def resident_summary(valid, target_s):
    """单进程常驻：取稳态观测最长的有效轮判定时长，漂移按所有完整轮的最坏值判定。"""
    trends = [
        {"run_id": row["run_id"], **trend}
        for row in valid
        if (trend := (row.get("resources") or {}).get("in_run_trend"))
    ]
    complete = [trend for trend in trends if trend.get("complete")]
    longest = max(trends, key=lambda trend: trend.get("steady_duration_s") or 0, default=None)

    def worst(key):
        values = [trend[key] for trend in complete if trend.get(key) is not None]
        return max(values) if values else None

    # 最坏值只用于超限判断；任一有效轮缺少必需漂移指标都算观测不完整。
    observed = {trend["run_id"]: trend for trend in complete}
    unobserved = [
        row["run_id"]
        for row in valid
        if row["run_id"] not in observed
        or any(observed[row["run_id"]].get(key) is None for key in RESIDENT_REQUIRED_METRICS)
    ]

    return {
        "target_steady_s": target_s,
        "longest_steady_s": longest.get("steady_duration_s") if longest else None,
        "longest_run_id": longest.get("run_id") if longest else None,
        "duration_achieved": bool(
            target_s > 0 and longest and longest.get("complete") and longest["steady_duration_s"] >= target_s
        ),
        "complete_runs": len(complete),
        "unobserved_runs": unobserved,
        "memory_metrics": sorted({trend.get("memory_metric") for trend in complete if trend.get("memory_metric")}),
        "windows": sorted({trend.get("window") for trend in trends if trend.get("window")}),
        "memory_change_ratio_max": worst("memory_change_ratio"),
        "memory_slope_bytes_per_hour_max": worst("memory_slope_bytes_per_hour"),
        "rss_change_ratio_max": worst("rss_change_ratio"),
        "handle_growth_max": worst("handle_growth"),
        "thread_growth_max": worst("thread_growth"),
        "runs": trends,
        "scope": (
            "single_process_lifetime; local_process_tree_only; startup_and_tail_excluded; " "ray_workers_not_included"
        ),
    }


def fault_summary(group, attempts, valid):
    """按正式尝试统计注入、清理与恢复；恢复耗时只取校验通过的轮次。"""
    trials = [row.get("fault") or {} for row in attempts]
    return {
        **group["fault"],
        "trials": len(attempts),
        "injected": sum(trial.get("fault_injected_at_s") is not None for trial in trials),
        "fault_cleanup_confirmed": sum(trial.get("cleanup_confirmed") is True for trial in trials),
        "recovered_valid": len(valid),
        "checkpoint_written": sum(bool(trial.get("checkpoint_ops")) for trial in trials),
        "checkpoint_resumed": sum(bool(trial.get("checkpoint_resumed")) for trial in trials),
        "recovery_wall_time_s": distribution([(row.get("fault") or {}).get("recovery_wall_time_s") for row in valid]),
        "total_with_fault_s": distribution([(row.get("fault") or {}).get("total_with_fault_s") for row in valid]),
        "scope": "local_process_group_signal; recovery_is_fresh_process_same_work_dir; not_ray_or_node_failure",
    }


def implementation_summary(recipe):
    """使用版本化目录标注实现，不把 Ray 对应实现视为同一算法。"""
    from .catalog import catalog

    entries = catalog()
    by_name = {entry["name"]: entry for entry in entries}
    by_ray = {entry["ray_name"]: entry for entry in entries if entry["ray_name"]}
    ray = recipe.get("executor_type") == "ray"
    result = []
    for operation in recipe.get("process", []):
        name = next(iter(operation))
        entry = (by_ray if ray else by_name).get(name)
        result.append(
            {
                "name": name,
                "reference_name": entry["name"] if entry else None,
                "status": entry["ray_status" if ray else "status"] if entry else "未登记",
                "different_implementation": bool(entry and entry["name"] != name),
                "notes": entry["notes"] if entry else "自定义或未登记算子，需要独立核验实现与支持状态",
            }
        )
    return result


def aggregate(results, suite, check=lambda: None):
    grouped = defaultdict(list)
    for result in results:
        grouped[result["group_id"]].append(result)
    aggregates = []
    settings = suite.get("statistics", {"min_repeats": 5, "max_cv": 0.05})
    metrics = [
        "wall_time_s",
        "op_time_s",
        "pipeline_time_s",
        "load_interval_s",
        "export_interval_s",
        "records_per_s",
        "mb_per_s",
        "tokens_per_s",
        "images_per_s",
        "mpixels_per_s",
        "media_hours_per_wall_hour",
        "e2e.records_per_s",
        "e2e.mb_per_s",
        "retention_ratio",
        "model_load_probe_s",
        "resource.proc_tree_rss_peak_bytes",
        "resource.proc_tree_cpu_seconds",
        "resource.host_cpu_util_avg",
        "resource.host_mem_peak_bytes",
        "resource.proc_tree_read_bytes",
        "resource.proc_tree_write_bytes",
        "resource.disk_free_min_bytes",
        "resource.disk_free_change_bytes",
        "resource.sample_count",
        "cleanup.bytes_removed",
    ]
    for group in suite.get("groups", []):
        check()
        rows = grouped[group["group_id"]]
        slots = {}
        for row in sorted(rows, key=lambda r: r.get("finished_at", "")):
            if row.get("valid") and row.get("status") == "success" and not row.get("is_warmup"):
                slots[row["repeat_index"]] = row
        valid = list(slots.values())
        attempts = [row for row in rows if not row.get("is_warmup")]
        failed_attempts = sum(not row.get("valid") or row.get("status") != "success" for row in attempts)
        stats = {key: distribution([_metric(row, key) for row in valid]) for key in metrics}
        devices = defaultdict(list)
        for row in valid:
            seen = set()
            for gpu in (row.get("resources") or {}).get("gpu") or []:
                uuid = gpu.get("uuid")
                if uuid and uuid not in seen:
                    devices[uuid].append(gpu)
                    seen.add(uuid)
        gpu_metrics = [
            {
                "uuid": uuid,
                "names": sorted({g["name"] for g in values if g.get("name")}),
                "drivers": sorted({g["driver"] for g in values if g.get("driver")}),
                "runs_observed": len(values),
                "runs_expected": len(valid),
                "metrics": {
                    key: distribution([g.get(key) for g in values])
                    for key in ("util_avg", "memory_peak_bytes", "sample_count")
                },
                "scope": "per_uuid_whole_device; missing_runs_not_zero; not_process_attributed",
            }
            for uuid, values in sorted(devices.items())
        ]
        primary = "op_time_s" if group["level"] in ("L1", "L2") else "wall_time_s"
        exclusions = sorted({reason for row in valid for reason in row.get("baseline_exclusion_reasons", [])})
        if suite.get("_identity_drift") or any(
            row.get("status") == "identity_drift" or row.get("source_environment_unchanged") is False for row in rows
        ):
            exclusions.append("套件已检测到源码或环境漂移，禁止正式聚合和回归比较")
        planned_repeats = suite.get("execution", {}).get("repeats", settings["min_repeats"])
        planned_warmups = suite.get("execution", {}).get("warmups", 1)
        valid_warmups = {
            r["repeat_index"] for r in rows if r.get("valid") and r.get("status") == "success" and r.get("is_warmup")
        }
        if set(range(planned_repeats)) - slots.keys():
            exclusions.append("计划内正式槽位缺失，追加复测不能替代")
        if planned_warmups < 1 or set(range(planned_warmups)) - valid_warmups:
            exclusions.append("未完成计划预热")
        if len(valid) < max(5, settings["min_repeats"]):
            exclusions.append("正式有效重复数不足")
        if (
            stats[primary]["n"] != len(valid)
            or stats[primary]["n"] < max(5, settings["min_repeats"])
            or any(value <= 0 for value in stats[primary]["values"])
        ):
            exclusions.append("主指标缺失、非正数或有效测量样本数不足")
        if any(not r.get("baseline_eligible") for r in valid):
            exclusions.append("存在不具备正式基线资格的有效运行")
        cv = stats[primary]["cv"]
        if cv is None or cv > settings["max_cv"]:
            exclusions.append("高波动或样本不足，CV 门未通过")
        if not valid:
            exclusions.append("没有有效正式结果")
        hashes = {row.get("output_hash") for row in valid}
        if len(hashes) > 1:
            exclusions.append("同组重复输出不一致")
        if valid and (None in hashes or any(r.get("semantic_verified") is not True for r in valid)):
            exclusions.append("缺少输出 Hash 或语义证据")
        identities = {measurement_identity(row) for row in valid}
        if len(identities) > 1:
            exclusions.append("同组运行的源码版本、输入、环境或测量身份不一致")
        stability = (
            stability_summary(rows, suite.get("execution", {}).get("soak_duration_s", 0))
            if group["level"] == "L4"
            and not group.get("fault")
            and not suite.get("execution", {}).get("resident_duration_s")
            else None
        )
        fault = fault_summary(group, attempts, valid) if group.get("fault") else None
        resident = (
            resident_summary(valid, suite.get("execution", {}).get("resident_duration_s", 0))
            if group["level"] == "L4" and not group.get("fault")
            else None
        )
        if resident is not None:
            if resident["target_steady_s"] and not resident["duration_achieved"]:
                exclusions.append("L4 单进程常驻未达到目标稳态时长（数据量不足或运行中断）")
            if resident["target_steady_s"] and resident["unobserved_runs"]:
                exclusions.append("L4 单进程常驻漂移观测不完整（有效轮缺少稳态采样或内存/句柄/线程指标）")
            file_backed = "rss_including_file_backed" in resident["memory_metrics"]
            limits = (
                (
                    "memory_change_ratio_max",
                    "stability_max_rss_growth",
                    0.25,
                    "内存稳态增长",
                    "疑似内存泄漏" + ("（指标含文件映射页，需复核）" if file_backed else ""),
                ),
                ("handle_growth_max", "stability_max_handle_growth", 64, "句柄数增长", "疑似句柄泄漏"),
                ("thread_growth_max", "stability_max_thread_growth", 16, "线程数增长", "疑似线程泄漏"),
            )
            for key, setting, default, label, hint in limits:
                if resident[key] is not None and resident[key] > settings.get(setting, default):
                    exclusions.append(f"L4 单进程内{label}超过阈值，{hint}")
        if fault is not None and "故障注入组用于恢复验证，不作为性能基线" not in exclusions:
            exclusions.append("故障注入组用于恢复验证，不作为性能基线")
        if stability is not None:
            if not stability["duration_achieved"]:
                exclusions.append("L4 未达到同一会话连续成功处理目标时长")
            if stability["throughput_change_ratio"] is not None and stability[
                "throughput_change_ratio"
            ] < -settings.get("stability_max_throughput_drop", 0.1):
                exclusions.append("L4 首末窗口吞吐衰减超过阈值")
            if stability["rss_peak_change_ratio"] is not None and stability["rss_peak_change_ratio"] > settings.get(
                "stability_max_rss_growth", 0.25
            ):
                exclusions.append("L4 跨轮峰值 RSS 增长超过阈值，需排查但不能据此断言单进程泄漏")
        reference = valid[-1] if valid else (rows[-1] if rows else {})
        stats[primary]["ci95"] = bootstrap_median_ci(
            stats[primary]["values"], settings.get("bootstrap_samples", 2000), check=check
        )
        op_times = defaultdict(list)
        for row in valid:
            for index, op in enumerate(row.get("operations", [])):
                op_times[f"{index + 1}:{op.get('name', 'unknown')}"].append(op.get("op_time_s"))
        aggregates.append(
            {
                "group_id": group["group_id"],
                "name": group["name"],
                "dataset_name": group.get("dataset_name"),
                "level": group["level"],
                "parameters": group["parameters"],
                "executor_type": group["recipe"]["executor_type"],
                "n_valid": len(valid),
                "n_warmup": sum(bool(r.get("is_warmup")) for r in rows),
                "n_failed_or_invalid": sum(not r.get("valid") or r.get("status") != "success" for r in rows),
                "formal_attempts": len(attempts),
                "failed_formal_attempts": failed_attempts,
                "failure_or_invalid_rate": failed_attempts / len(attempts) if attempts else None,
                "failure_rate_scope": "all_nonwarmup_attempts_including_retries; not_per_record_error_rate",
                "implementations": implementation_summary(group["recipe"]),
                "metrics": stats,
                "gpu_metrics": gpu_metrics,
                "resource_scopes": [
                    json.loads(value)
                    for value in sorted({canonical((r.get("resources") or {}).get("scope", {})) for r in valid})
                ],
                "primary_metric": primary,
                "baseline_eligible": not exclusions,
                "exclusion_reasons": exclusions,
                "run_ids": [r["run_id"] for r in valid],
                "effective_np": reference.get("effective_np"),
                "requested_np": reference.get("requested_np"),
                "comparison_key": comparison_identity(reference),
                "scaling_key": comparison_identity(reference, True),
                "dataset_sha256": reference.get("dataset_sha256"),
                "regression": None,
                "equivalence_key": equivalence_identity(reference),
                "overhead_key": overhead_identity(reference),
                "validation_identity": reference.get("validation_identity"),
                "model_hashes": reference.get("model_hashes", {}),
                "all_run_ids": [r["run_id"] for r in rows],
                "error_reasons": sorted({reason for r in rows for reason in r.get("invalid_reasons", [])}),
                "operations": {name: distribution(values) for name, values in op_times.items()},
                "environment": reference.get("environment", {}),
                "recipe": group["recipe"],
                "warnings": sorted(
                    {w for r in rows for w in r.get("warnings", []) + (r.get("resources") or {}).get("warnings", [])}
                ),
                "output_hashes": sorted(h for h in hashes if h),
                "stability": stability,
                "resident": resident,
                "fault": fault,
                "input_records": reference.get("input_records"),
                "input_bytes": reference.get("input_bytes"),
                "input_tokens": reference.get("input_tokens"),
                "input_pixels": reference.get("input_pixels"),
                "input_media_seconds": reference.get("input_media_seconds"),
            }
        )
    return aggregates


def scaling_curves(groups):
    partitions = defaultdict(list)
    for group in groups:
        if group.get("fault"):
            # 故障组耗时只含恢复阶段（续跑时还只含剩余算子），不能作并发扩展点。
            continue
        p = group.get("effective_np")
        median = group["metrics"][group["primary_metric"]]["median"]
        if isinstance(p, int) and not isinstance(p, bool) and p > 0 and median and group["n_valid"]:
            partitions[group["scaling_key"]].append(group)
    curves = []
    for key, values in partitions.items():
        base = next((g for g in values if g["effective_np"] == 1), None)
        if not base:
            continue
        t1 = base["metrics"][base["primary_metric"]]["median"]
        points = []
        for g in sorted(values, key=lambda item: item["effective_np"]):
            elapsed = g["metrics"][g["primary_metric"]]["median"]
            p = g["effective_np"]
            points.append(
                {
                    "group_id": g["group_id"],
                    "p": p,
                    "speedup": t1 / elapsed,
                    "efficiency": t1 / elapsed / p,
                    "time_s": elapsed,
                    "baseline_eligible": g["baseline_eligible"],
                }
            )
        peak = max(point["speedup"] for point in points)
        best = min(point["p"] for point in points if point["speedup"] >= peak * 0.95)
        curves.append(
            {
                "scaling_key": key,
                "name": base["name"],
                "points": points,
                "smallest_concurrency_within_95pct_peak": best,
                "scope": "measured_points_only_not_extrapolated_capacity",
            }
        )
    return curves


def annotate_comparisons(groups):
    partitions = defaultdict(list)
    for group in groups:
        if group.get("dataset_sha256") and group.get("validation_identity"):
            partitions[group["equivalence_key"]].append(group)
    equivalence = []
    for values in partitions.values():
        if len(values) < 2:
            continue
        evidence = all(g["n_valid"] and len(g["output_hashes"]) == 1 for g in values)
        hashes = {h for g in values for h in g["output_hashes"]}
        status = "equal" if evidence and len(hashes) == 1 else "mismatch" if evidence else "unverified"
        equivalence.append(
            {
                "group_ids": [g["group_id"] for g in values],
                "status": status,
                "scope": "normalized_output_and_artifacts_not_algorithm_identity",
            }
        )
        if status == "mismatch":
            for group in values:
                group["baseline_eligible"] = False
                group["exclusion_reasons"].append("等价配置的输出 Hash 不一致（并发、融合或执行器对照）")
    noops = defaultdict(list)
    for group in groups:
        if group["level"] == "L0" and not group["recipe"].get("process") and group["n_valid"]:
            noops[group["overhead_key"]].append(group)
    for group in groups:
        candidates = noops.get(group["overhead_key"], [])
        elapsed = group["metrics"]["wall_time_s"]["median"]
        group["framework_reference"] = {"status": "missing_matching_L0"}
        if group["level"] != "L0" and len(candidates) == 1 and elapsed:
            base = candidates[0]
            overhead = base["metrics"]["wall_time_s"]["median"]
            group["framework_reference"] = {
                "status": "available",
                "group_id": base["group_id"],
                "wall_time_ratio": overhead / elapsed,
                "e2e_net_estimate_s": elapsed - overhead,
                "framework_dominated_e2e": elapsed < overhead * 1.2,
                "scope": "empty_process_e2e_reference_not_parallel_map_or_net_op_time",
            }
    return equivalence


def _read_results(root, check=lambda: None):
    results, errors = [], []
    for path in sorted((root / "runs").glob("*/result.json")):
        check()
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
    return results, errors


def _read_suite(root):
    suite = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    drift_path = root / "identity_drift.json"
    if drift_path.exists():
        try:
            suite["_identity_drift"] = json.loads(drift_path.read_text(encoding="utf-8")) or {"detected": True}
        except (OSError, ValueError):
            suite["_identity_drift"] = {"error": "漂移标记不可读；不能当作无漂移"}
    return suite


def _coverage_source(rows):
    """源码束不跨源码 Hash 范围或测量合同；环境可不同，但不据此进行性能比较。"""
    identities = []
    for row in rows:
        env = row.get("environment") or {}
        if not isinstance(env, dict):
            return None
        sha = env.get("source_sha256")
        if (
            not isinstance(sha, str)
            or len(sha) != 64
            or any(char not in "0123456789abcdef" for char in sha)
            or not isinstance(env.get("git_commit"), str)
            or not env["git_commit"]
            or env.get("git_dirty") is not False
            or not isinstance(env.get("source_hash_scope"), str)
            or not env["source_hash_scope"]
            or not isinstance(row.get("measurement_contract", "external-v2"), str)
            or not row.get("measurement_contract", "external-v2")
            or not isinstance(env.get("lockfiles"), dict)
            or any(
                not isinstance(key, str)
                or not key
                or (
                    value is not None
                    and (
                        not isinstance(value, str)
                        or len(value) != 64
                        or any(char not in "0123456789abcdef" for char in value)
                    )
                )
                for key, value in env.get("lockfiles", {}).items()
            )
        ):
            return None
        identities.append(
            {
                **{key: env.get(key) for key in ("git_commit", "source_sha256", "source_hash_scope", "lockfiles")},
                "measurement_contract": row.get("measurement_contract", "external-v2"),
            }
        )
    if not identities or len({canonical(identity) for identity in identities}) != 1:
        return None
    return identities[0]


def operator_coverage(suites, selection="all", executor="both", check=lambda: None):
    """按实际配方审计已保存证据；不拼接套件重复，也不把覆盖存在性当成完整压测验收。"""
    from .catalog import catalog

    if selection not in ("all", "phase1", "mvp") or executor not in ("default", "ray", "both"):
        raise ValueError("coverage 集合须为 all/phase1/mvp，执行器须为 default/ray/both")
    entries = [
        entry
        for entry in catalog()
        if selection == "all" or (entry["phase"] == 1 if selection == "phase1" else entry["mvp"])
    ]
    required = ("default", "ray") if executor == "both" else (executor,)
    lookup = {
        mode: {
            entry["name" if mode == "default" else "ray_name"]: entry["name"]
            for entry in entries
            if entry["name" if mode == "default" else "ray_name"]
        }
        for mode in ("default", "ray")
    }
    evidence, bundles, read_errors, references = [], {}, [], []
    slots = {(entry["name"], mode) for entry in entries for mode in required}
    for saved in suites:
        check()
        root, suite, rows = saved["root"], saved["suite"], saved["results"]
        errors = saved.get("read_errors", [])
        read_errors.extend(errors)
        grouped = defaultdict(list)
        for row in rows:
            check()
            grouped[row["group_id"]].append(row)
        drift = bool(suite.get("_identity_drift")) or any(
            row.get("status") == "identity_drift" or row.get("source_environment_unchanged") is False for row in rows
        )
        known_sources = {canonical(source) for row in rows if (source := _coverage_source([row])) is not None}
        if len(known_sources) > 1:
            drift = True
        if drift:
            read_errors.append({"path": root, "error": "套件身份漂移或全部运行中存在已知来源冲突"})
        for group in saved["groups"]:
            check()
            recipe = group["recipe"]
            mode = recipe["executor_type"]
            actual = [next(iter(operation)) for operation in recipe.get("process", [])]
            role = (
                "fault"
                if group.get("fault")
                else (
                    "l0_reference"
                    if group["level"] == "L0"
                    else (
                        "resident"
                        if (group.get("resident") or {}).get("target_steady_s")
                        else (
                            "sustained_load"
                            if group["level"] == "L4"
                            else (
                                "pipeline"
                                if group["level"] == "L3"
                                else (
                                    "single_operator"
                                    if group["level"] in ("L1", "L2") and len(actual) == 1
                                    else "multi_operator"
                                )
                            )
                        )
                    )
                )
            )
            group_rows = grouped[group["group_id"]]
            verified_rows = [row for row in group_rows if row.get("status") == "success" and row.get("valid")]
            # 失败/预热不参加耗时统计，但不能隐藏它们保存的来源冲突或来源缺失。
            source = _coverage_source(group_rows)
            source_key = fingerprint(source) if source else None
            reasons = list(group["exclusion_reasons"])
            if errors:
                reasons.append("套件存在不可读或不一致证据，不能计入合格覆盖")
            if drift:
                reasons.append("套件检测到身份漂移，不能计入合格覆盖")
            if source is None:
                reasons.append("干净源码 Hash、来源范围或测量合同缺失/不一致")
            formal = group["baseline_eligible"] and not reasons
            item = {
                "evidence_id": fingerprint([root, group["group_id"]]),
                "results_root": root,
                "suite_hash": suite.get("suite_hash"),
                "group_id": group["group_id"],
                "group_name": group["name"],
                "level": group["level"],
                "role": role,
                "executor_type": mode,
                "actual_operators": actual,
                "parameters": group["parameters"],
                "dataset_name": group.get("dataset_name"),
                "dataset_sha256": group.get("dataset_sha256"),
                "all_run_ids": group["all_run_ids"],
                "valid_run_ids": group["run_ids"],
                "n_valid": group["n_valid"],
                "formal_group_qualified": bool(formal),
                "qualified_single_operator": bool(formal and role == "single_operator"),
                "exclusion_reasons": sorted(set(reasons)),
                "source": source,
                "source_key": source_key,
                "measurement_identities": sorted({measurement_identity(row) for row in verified_rows}),
                "primary_metric": group["primary_metric"],
                "primary_distribution": group["metrics"][group["primary_metric"]],
                "state": "valid_observation" if group["n_valid"] else "attempted" if group_rows else "planned",
            }
            evidence.append(item)
            if not actual:
                references.append(item["evidence_id"])
            if source_key is not None:
                bundle = bundles.setdefault(source_key, {"source": source, "evidence_ids": [], "slots": set()})
                bundle["evidence_ids"].append(item["evidence_id"])
                if item["qualified_single_operator"] and actual[0] in lookup[mode]:
                    bundle["slots"].add((lookup[mode][actual[0]], mode))
    operators = []
    for entry in entries:
        check()
        modes = {}
        for mode in ("default", "ray"):
            name = entry["name" if mode == "default" else "ray_name"]
            observed = [item for item in evidence if item["executor_type"] == mode and name in item["actual_operators"]]
            qualified = [item for item in observed if item["qualified_single_operator"]]
            modes[mode] = {
                "actual_name": name,
                "catalog_status": entry["status" if mode == "default" else "ray_status"],
                "different_implementation": bool(name and name != entry["name"]),
                "required": mode in required,
                "state": (
                    "qualified_single_operator"
                    if qualified
                    else (
                        "valid_observation"
                        if any(item["n_valid"] for item in observed)
                        else (
                            "attempted"
                            if any(item["all_run_ids"] for item in observed)
                            else "planned" if observed else "missing"
                        )
                    )
                ),
                "evidence_ids": [item["evidence_id"] for item in observed],
                "qualified_evidence_ids": [item["evidence_id"] for item in qualified],
                "reason": (
                    "目录不提供已确认的 Ray 模板，仍为未满足槽位"
                    if name is None
                    else "目录状态不是实测状态；对应实现的输出等价性和算法身份需单独核验"
                ),
            }
        operators.append(
            {
                "name": entry["name"],
                "modality": entry["modality"],
                "phase": entry["phase"],
                "resource": entry["resource"],
                "executors": modes,
            }
        )
    sources = [
        {
            "source_key": key,
            "source": value["source"],
            "evidence_ids": value["evidence_ids"],
            "qualified_slots": [{"name": name, "executor_type": mode} for name, mode in sorted(value["slots"] & slots)],
            "missing_slots": [{"name": name, "executor_type": mode} for name, mode in sorted(slots - value["slots"])],
            "selected_operator_presence_passed": bool(slots) and not (slots - value["slots"]),
        }
        for key, value in sorted(bundles.items())
    ]
    union = set().union(*(value["slots"] for value in bundles.values())) & slots
    return {
        "schema_version": "1.0",
        "scope": "saved_group_qualification_read_only_not_output_revalidation_or_complete_stress_plan",
        "selection": selection,
        "required_executors": list(required),
        "passed": not read_errors and any(source["selected_operator_presence_passed"] for source in sources),
        "passed_meaning": "同一源码束在每个所选算子/执行器至少有一个独立合格组；不代表完整参数矩阵、长稳、GPU或多节点验收",
        "totals": {
            "operators": len(entries),
            "required_slots": len(slots),
            "evidence_groups": len(evidence),
            "qualified_slots_any_source": len(union),
            "qualified_slots_same_source_max": max(
                (len(value["slots"] & slots) for value in bundles.values()), default=0
            ),
        },
        "missing_slots_any_source": [{"name": name, "executor_type": mode} for name, mode in sorted(slots - union)],
        "operators": operators,
        "evidence": evidence,
        "l0_reference_evidence_ids": references,
        "source_bundles": sources,
        "read_errors": read_errors,
        "limitations": [
            "按实际 process 标识匹配，不按组名猜测；Pipeline（包括单算子 L3）、L4 和故障组不能补单算子覆盖",
            "每套件独立重聚合重复槽位、预热和 CV；跨套件不拼接样本，跨源码束不拼接通过结论",
            "只检查保存的结果和原门禁，不重跑算子、不重扫输入/输出；不独立证明产物未被事后改变",
            "不同硬件/环境可以分别登记，measurement_identities 保留；不能据覆盖计数直接比较性能",
            "只读边界快照复核不是文件系统事务或持续监控；建议在测量结束后审计",
        ],
    }


def _coverage_snapshot_check(root, snapshots, paths, check):
    """在全部目录读取/聚合后统一复核，避免后续目录处理期间漏掉先前目录变化。"""
    from .config import ConfigError

    for path, (expected_stat, content) in snapshots.items():
        check()
        stat = path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if signature != expected_stat:
            raise ConfigError(f"审计期间证据变化：{path}")
        actual = path.read_bytes()
        stat = path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if actual != content or signature != expected_stat:
            raise ConfigError(f"审计期间证据内容变化：{path}")
    if paths != sorted((root / "runs").glob("*/result.json")):
        raise ConfigError("审计期间结果文件集合变化；请在测量结束后重查")


def read_operator_coverage(roots, selection="all", executor="both", check=lambda: None):
    """跨目录只读重聚合；读取期间内容或结果集合变化使该套件 fail-closed。"""
    from .config import ConfigError

    saved, seen = [], set()
    for value in roots:
        check()
        root = Path(value).expanduser().resolve()
        if root in seen:
            continue
        seen.add(root)
        suite, rows, groups, errors, snapshots, paths = {}, [], [], [], {}, []

        def signature(stat):
            return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

        def operations(recipe):
            process = recipe["process"]
            if not isinstance(process, list) or any(
                not isinstance(op, dict)
                or len(op) != 1
                or not isinstance(next(iter(op)), str)
                or not next(iter(op))
                or not isinstance(next(iter(op.values())), dict)
                for op in process
            ):
                raise ConfigError("process 格式损坏")
            return [next(iter(op)) for op in process]

        def read(path):
            check()
            before = path.stat()
            content = path.read_bytes()
            after = path.stat()
            if signature(before) != signature(after):
                raise ConfigError(f"读取期间证据变化：{path}")
            snapshots[path] = (signature(after), content)
            return json.loads(content)

        try:
            suite = read(root / "suite.json")
            if not isinstance(suite, dict) or not isinstance(suite.get("groups"), list):
                raise ConfigError("suite 必须含 groups 列表")
            planned = {}
            for group in suite["groups"]:
                recipe = group["recipe"]
                if not isinstance(group["group_id"], str) or group["group_id"] in planned:
                    raise ConfigError("suite group_id 缺失或重复")
                if recipe["executor_type"] not in ("default", "ray"):
                    raise ConfigError("suite executor_type 未支持")
                operations(recipe)
                planned[group["group_id"]] = group
            paths = sorted((root / "runs").glob("*/result.json"))
            for path in paths:
                check()
                try:
                    row = read(path)
                    if not isinstance(row, dict) or row.get("run_id") != path.parent.name:
                        raise ConfigError("result 必须为对象且 run_id 须匹配目录")
                    group = planned[row["group_id"]]
                    if (
                        not isinstance(row["is_warmup"], bool)
                        or type(row["repeat_index"]) is not int
                        or row["repeat_index"] < 0
                        or not isinstance(row.get("valid"), bool)
                        or ("baseline_eligible" in row and not isinstance(row["baseline_eligible"], bool))
                        or (
                            "source_environment_unchanged" in row
                            and not isinstance(row["source_environment_unchanged"], (bool, type(None)))
                        )
                        or row.get("level") != group["level"]
                        or row["recipe"]["executor_type"] != group["recipe"]["executor_type"]
                        or operations(row["recipe"]) != operations(group["recipe"])
                    ):
                        raise ConfigError("result 槽位或实际算子与 suite 不一致")
                    rows.append(row)
                except (OSError, ValueError, TypeError, KeyError, AttributeError, StopIteration) as exc:
                    errors.append({"path": str(path), "error": str(exc)})
            if (root / "identity_drift.json").exists():
                suite["_identity_drift"] = {"detected": True}
            groups = aggregate(rows, suite, check)
            annotate_comparisons(groups)
            _coverage_snapshot_check(root, snapshots, paths, check)
            if (root / "identity_drift.json").exists():
                suite["_identity_drift"] = {"detected": True}
        except (OSError, ValueError, TypeError, KeyError, AttributeError, StopIteration) as exc:
            errors.append({"path": str(root), "error": str(exc)})
        saved.append(
            {
                "root": str(root),
                "suite": suite if isinstance(suite, dict) else {},
                "results": rows,
                "groups": groups,
                "read_errors": errors,
                "_snapshots": snapshots,
                "_paths": paths,
            }
        )
    for item in saved:
        check()
        root = Path(item["root"])
        try:
            _coverage_snapshot_check(root, item["_snapshots"], item["_paths"], check)
            if (root / "identity_drift.json").exists() or (root / "identity_drift.json").is_symlink():
                item["suite"]["_identity_drift"] = {"detected": True}
        except (OSError, ValueError) as exc:
            item["read_errors"].append({"path": str(root), "error": str(exc)})
    return operator_coverage(saved, selection, executor, check)


def write_reports(root, baseline=None, check=lambda: None):
    check()
    root = Path(root)
    suite = _read_suite(root)
    results, errors = _read_results(root, check)
    groups = aggregate(results, suite, check)
    equivalence = annotate_comparisons(groups)
    if baseline:
        baseline_root = Path(baseline)
        old_results, baseline_errors = _read_results(baseline_root, check)
        errors.extend(baseline_errors)
        old_suite = _read_suite(baseline_root)
        old_groups = aggregate(old_results, old_suite, check)
        annotate_comparisons(old_groups)
        old = defaultdict(list)
        for previous in old_groups:
            old[previous["comparison_key"]].append(previous)
        for group in groups:
            matches = old.get(group["comparison_key"], [])
            previous = matches[0] if len(matches) == 1 else None
            if previous and previous["baseline_eligible"] and group["baseline_eligible"]:
                metric = group["primary_metric"]
                group["regression"] = compare(
                    previous["metrics"][metric]["values"],
                    group["metrics"][metric]["values"],
                    suite["statistics"]["regression_threshold"],
                    suite["statistics"]["bootstrap_samples"],
                    check,
                )
            else:
                group["regression"] = {"status": "incomparable_or_ineligible", "regression": False}
    states = Counter(row.get("status", "unknown") for row in results)
    planned_slots = {
        (g["group_id"], warmup, i)
        for g in suite["groups"]
        for warmup, count in ((True, suite["execution"]["warmups"]), (False, suite["execution"]["repeats"]))
        for i in range(count)
    }
    completed_slots = {
        (r["group_id"], r["is_warmup"], r["repeat_index"])
        for r in results
        if r.get("valid") and r.get("status") == "success"
    }
    missing = len(planned_slots - completed_slots)
    incomparable = sum(
        g.get("regression", {}).get("status") in ("incomparable_or_ineligible", "insufficient_samples")
        for g in groups
        if g.get("regression")
    )
    regressions = sum(bool(g.get("regression", {}) and g["regression"].get("regression")) for g in groups)
    report = {
        "schema_version": "1.0",
        "suite_hash": suite["suite_hash"],
        "groups": groups,
        "scaling": scaling_curves(groups),
        "equivalence": equivalence,
        "read_errors": errors,
        "identity_drift": suite.get("_identity_drift"),
        "operator_coverage": read_operator_coverage([root], check=check),
        "totals": {
            "runs": len(results),
            "groups": len(groups),
            "statuses": dict(states),
            "missing_valid_slots": missing,
            "baseline_groups": sum(g["baseline_eligible"] for g in groups),
            "regressions": regressions,
            "incomparable_groups": incomparable,
        },
        "passed": bool(groups)
        and all(g["baseline_eligible"] for g in groups)
        and not regressions
        and not missing
        and not errors
        and not incomparable,
        "limitations": [
            "wall_time_s 包含进程启动和退出；load/export_interval_s 仅为日志区间，不是纯阶段耗时",
            "Default effective_np 为运行参数返回值，不是实时进程数；Ray 缺少实测并发时保持 null",
            "预热只改善磁盘/页缓存，独立进程中的模型仍然需要初始化",
            "资源为采样的本机进程树/整机/整卡，远端 Ray worker 不在本机进程树内；Ray worker 资源另见 ray_worker_resources（远端节点受 Dashboard 上报周期限制）",
            "GPU 按 UUID 分卡聚合；缺失采样不补零；整卡利用率不是算子独占利用率",
            "磁盘为结果所在文件系统；空闲空间变化是末次减首次，不能归因为本轮写出量；清理字节数是逻辑大小",
            "运行失败/无效率含正式重试，不是记录级错误率；Ray Beta 对应算子可能采用不同算法，输出等价性须单独验证",
            "记录级错误数、未预计算的 token/像素/媒体时长保持 null",
            "源码/环境漂移检查位于套件逐轮及受测运行边界，不是持续监控；第三方包绑定版本，媒体库只 Hash 显式搜索路径，无法保证发现边界间改变后又恢复的瞬态漂移",
            "单进程常驻漂移只覆盖本机受测进程树；有日志阶段标记时只取算子处理窗口，否则去掉前 20%/后 10%；"
            "内存优先用不含文件映射页的私有内存（macOS phys_footprint / Linux RSS-shared）",
        ],
    }
    check()
    atomic_json(root / "summary.json", {"schema_version": "1.0", "runs": results, "read_errors": errors})
    atomic_json(root / "aggregate.json", report)
    columns = [
        "run_id",
        "group_id",
        "name",
        "is_warmup",
        "repeat_index",
        "attempt",
        "status",
        "valid",
        "baseline_eligible",
        "source_environment_unchanged",
        "requested_np",
        "effective_np",
        "wall_time_s",
        "op_time_s",
        "input_records",
        "output_records",
        "dataset_sha256",
        "output_hash",
        "correctness_passed",
        "invalid_reasons",
    ]
    with (root / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in results:
            check()
            writer.writerow(
                {
                    key: canonical(row[key]) if isinstance(row.get(key), (dict, list)) else row.get(key)
                    for key in columns
                }
            )
    check()
    (root / "report.html").write_text(render_html(suite, report, results, check), encoding="utf-8")
    return report


def _text(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, indent=2)
    return html.escape(str(value), quote=True)


def _table(headers, rows):
    return (
        "<div class='table-scroll'><table><thead><tr>"
        + "".join(f"<th>{_text(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{_text(v)}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def distribution_chart(groups):
    values = [(g, g["metrics"][g["primary_metric"]]) for g in groups]
    maximum = max((d["max"] for _, d in values if d["n"]), default=0)
    if not maximum:
        return "<p class='empty'>尚无有效耗时，不绘制估算值。</p>"
    height = len(values) * 44 + 40
    chart = [
        f"<svg viewBox='0 0 960 {height}' role='img' aria-label='耗时分布图：线为范围，方框为四分位距，点为中位数'>"
    ]
    for index, (g, d) in enumerate(values):
        y = 26 + index * 44
        title = f"{g['name']} · {g['executor_type']} · {g['parameters']}"
        chart.append(f"<text x='0' y='{y + 4}'>{_text(title[:42])}</text>")
        if d["n"]:

            def x(value):
                return 350 + 470 * value / maximum

            a, b = percentile(d["values"], 0.25), percentile(d["values"], 0.75)
            color = "#177d64" if g["baseline_eligible"] else "#aa6518"
            chart.append(
                f"<g><title>{_text(title)}；中位数 {d['median']:.5g}s；n={d['n']}</title>"
                f"<line x1='{x(d['min'])}' x2='{x(d['max'])}' y1='{y}' y2='{y}' stroke='{color}'/>"
                f"<rect x='{x(a)}' y='{y - 8}' width='{max(2, x(b) - x(a))}' height='16' fill='{color}' opacity='.3'/>"
                f"<circle cx='{x(d['median'])}' cy='{y}' r='4' fill='{color}'/>"
                f"<text x='840' y='{y + 4}'>{d['median']:.5g} s</text></g>"
            )
    return "".join(chart) + "</svg>"


def scaling_chart(curve):
    points = curve["points"]
    max_p = max(p["p"] for p in points)
    maximum = max(max(p["speedup"] for p in points), 1)

    def x(p):
        return 40 + 680 * (p - 1) / max(1, max_p - 1)

    def y(s):
        return 170 - 130 * s / maximum

    path = " ".join(f"{x(p['p'])},{y(p['speedup'])}" for p in points)
    elements = [
        "<svg viewBox='0 0 780 210' role='img' aria-label='实测并发加速比'>",
        "<path d='M40 20 V170 H740' fill='none' stroke='#b4becb'/>",
        f"<polyline points='{path}' fill='none' stroke='#2563b4' stroke-width='2'/>",
    ]
    for point in points:
        elements.append(
            f"<circle cx='{x(point['p'])}' cy='{y(point['speedup'])}' r='4' fill='#2563b4'>"
            f"<title>p={point['p']}；加速比={point['speedup']:.3f}；效率={point['efficiency']:.1%}</title></circle>"
            f"<text x='{x(point['p'])}' y='192' text-anchor='middle'>{point['p']}</text>"
            f"<text x='{x(point['p'])}' y='{y(point['speedup']) - 10}' text-anchor='middle'>"
            f"{point['speedup']:.2f}×</text>"
        )
    return "".join(elements) + "</svg>"


def pipeline_chart(group):
    timings = [(name, d["median"]) for name, d in group["operations"].items() if d["median"] is not None]
    total = sum(value for _, value in timings)
    if not total:
        return "<p class='empty'>没有可靠的逐算子耗时；Ray 物化组不均分到算子。</p>"
    colors = ["#2563b4", "#177d64", "#b58120", "#7853a6", "#c36458", "#437f91"]
    chart = ["<div class='stack' role='img' aria-label='算子或融合组耗时构成'>"]
    for i, (name, value) in enumerate(timings):
        chart.append(
            f"<span style='width:{value / total * 100:.4f}%;background:{colors[i % len(colors)]}' "
            f"title='{_text(name)}：{value:.5g}s'></span>"
        )
    return (
        "".join(chart)
        + "</div>"
        + _table(
            ["算子 / 融合组", "中位数 (s)", "组时间占比"],
            [(name, value, f"{value / total:.1%}") for name, value in timings],
        )
    )


def render_html(suite, report, results, check=lambda: None):
    totals = report["totals"]
    css = """
:root{color-scheme:light;--ink:#203146;--muted:#617084;--line:#dce3ec}*{box-sizing:border-box}
body{margin:0;background:#f3f6fa;color:var(--ink);font:14px/1.6 system-ui,-apple-system,sans-serif}
header{background:#132c48;color:white;padding:30px max(24px,calc((100vw - 1200px)/2));border-bottom:4px solid #32b49c}
h1{font-size:27px;margin:5px 0}h2{font-size:20px;margin:8px 0 18px}h3{overflow-wrap:anywhere}a{color:#2164a8}
header a{color:#b8e3ff}main{max-width:1248px;margin:auto;padding:24px}
.eyebrow{font-size:12px;letter-spacing:2px;color:#96c5e5}
section,.card{background:white;border:1px solid var(--line);border-radius:10px;padding:22px;margin-bottom:20px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:20px}
.kpi{background:white;padding:18px;border:1px solid var(--line);border-radius:9px}
.kpi strong{display:block;font-size:28px}
.badge{display:inline-block;padding:3px 10px;border-radius:20px;background:#fff0d6;color:#885111;font-size:12px}
.good{background:#d9f2e8;color:#12654f}
.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:20px;
position:sticky;top:0;background:#f3f6fa;padding:12px 0;z-index:2}
input,select{font:inherit;padding:9px 12px;border:1px solid #b7c4d3;border-radius:6px}input{min-width:240px;flex:1}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:9px 11px;border-bottom:1px solid var(--line);
vertical-align:top;white-space:pre-wrap;overflow-wrap:anywhere}th{background:#f5f8fb}
.table-scroll{overflow-x:auto}svg{width:100%;max-height:1100px}svg text{font:12px system-ui;fill:#34465e}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f8fb;padding:14px;max-height:420px;overflow:auto}
summary{cursor:pointer;color:#2164a8;padding:8px 0}details{margin-top:10px}
.muted,.empty{color:var(--muted)}
.stack{display:flex;height:27px;border-radius:5px;overflow:hidden;margin:12px 0}.stack span{display:block}
.card-head{display:flex;justify-content:space-between;gap:16px;align-items:flex-start}.card h3{margin:0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:18px}
[hidden]{display:none!important}footer{padding:20px;color:var(--muted)}
@media(max-width:720px){.kpis,.two{grid-template-columns:1fr 1fr}main{padding:14px}
.card-head{display:block}.two{grid-template-columns:1fr}header{padding:20px}h1{font-size:22px}}
"""
    page = [
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>{_text(suite['name'])} · Data-Juicer 性能报告</title><style>{css}</style></head><body>",
        "<header><div class='eyebrow'>DATA-JUICER / BENCHMARK</div>",
        f"<h1>{_text(suite['name'])}</h1>",
        "<p>隔离运行 · 输入工作量吞吐 · 正确性绑定 · 可追溯的性能证据</p>",
        f"<span class='badge {'good' if report['passed'] else ''}'>"
        f"{'正式基线门通过' if report['passed'] else '未通过正式基线门，不可作为容量承诺'}</span>",
        "<p><a href='aggregate.json'>聚合 JSON</a> · <a href='summary.json'>原始结果</a> · "
        "<a href='summary.csv'>下载 CSV</a> · <a href='suite.json'>展开配置</a></p></header><main><div class='kpis'>",
    ]
    if report.get("identity_drift"):
        page.append(
            "</div><section><h2>源码 / 环境身份异常：套件已停止</h2>"
            "<p>保留原始测量，但整个套件禁止正式聚合、恢复及回归比较。请使用新结果目录重新运行。</p>"
            "<p><a href='identity_drift.json'>异常标记</a> · "
            "<a href='identity_checks.jsonl'>协调端逐轮身份检查</a></p><pre>"
            + _text(report["identity_drift"])
            + "</pre></section><div class='kpis'>"
        )
    for label, value in [
        ("参数组合", totals["groups"]),
        ("运行次数（含预热）", totals["runs"]),
        ("具备基线资格", totals["baseline_groups"]),
        ("缺失有效槽位", totals["missing_valid_slots"]),
    ]:
        page.append(f"<div class='kpi'><span class='muted'>{label}</span><strong>{value}</strong></div>")
    page.append("</div>")
    if coverage := report.get("operator_coverage"):
        labels = {
            "qualified_single_operator": "单算子合格组",
            "valid_observation": "仅有效观察",
            "attempted": "已尝试，未有效",
            "planned": "仅计划/模板",
            "missing": "缺证据",
        }
        counts = coverage["totals"]
        page.append(
            "<section id='operator-coverage'><h2>42 算子实测覆盖</h2>"
            "<p>独立于本套件基线门：覆盖存在性不代表完整压力测试验收。Pipeline、L4、故障与预热不能补单算子覆盖。</p>"
            f"<p>同一源码束的合格单算子/执行器槽位最多 {counts['qualified_slots_same_source_max']} / "
            f"{counts['required_slots']}；跨源码零散槽位 {counts['qualified_slots_any_source']}，不合并通过结论。</p>"
            "<details><summary>查看算子清单（Default / Ray 分列）</summary>"
        )
        page.append(
            _table(
                ["算子", "模态", "Default 实测状态", "Ray 实测状态", "Ray 目录状态"],
                [
                    (
                        op["name"],
                        op["modality"],
                        labels[op["executors"]["default"]["state"]],
                        labels[op["executors"]["ray"]["state"]],
                        op["executors"]["ray"]["catalog_status"],
                    )
                    for op in coverage["operators"]
                ],
            )
        )
        page.append(
            "</details><details><summary>源码束与缺失槽位</summary><pre>"
            + _text(coverage["source_bundles"])
            + "</pre></details>"
            "<p class='muted'>详细 group_id、run_ids、参数、源码及排除原因见聚合 JSON 的 operator_coverage；"
            "此处只审计已保存门禁，不重读产物验证内容。</p></section>"
        )
    page.append(
        "<section><h2>耗时分布</h2><p class='muted'>L1/L2 为算子时间，其余为端到端时间。点：中位数；框：IQR；线：最小—最大。琥珀色为探索性数据，不具备正式基线资格。</p>"
    )
    page.append(distribution_chart(report["groups"]) + "</section>")
    if report["scaling"]:
        page.append(
            "<section><h2>并发扩展与容量参考</h2><p class='muted'>仅连接已测点；生效并发来自运行日志，非操作系统实时进程数。不外推节点或数据规模。</p>"
        )
        for curve in report["scaling"]:
            page.append(f"<h3>{_text(curve['name'])}</h3>" + scaling_chart(curve))
            page.append(
                _table(
                    ["生效并发", "加速比", "效率", "耗时 (s)", "基线资格"],
                    [
                        (p["p"], p["speedup"], f"{p['efficiency']:.1%}", p["time_s"], p["baseline_eligible"])
                        for p in curve["points"]
                    ],
                )
            )
            page.append(
                f"<p>已测峰值 95% 内最小并发：{curve['smallest_concurrency_within_95pct_peak']}；不等于未测范围的饱和点。</p>"
            )
        page.append("</section>")
    page.append(
        "<section><h2>输出等价性 / 融合与执行模式</h2>"
        + _table(
            ["组合 ID", "结果", "口径"],
            [
                (e["group_ids"], e["status"], "相同输入与校验规则下的规范化记录及媒体 Hash")
                for e in report["equivalence"]
            ],
        )
        + "<p class='muted'>equal 只证明本次输出相同，不证明不同算法实现相同或性能可直接比较。没有配对证据时不推断等价。</p></section>"
    )
    page.append(
        "<div class='toolbar'><label for='search'>筛选算子</label>"
        "<input id='search' type='search' placeholder='算子、数据集、用例、参数、执行器或门禁原因'>"
        "<label for='status'>资格</label><select id='status'><option value='all'>全部</option>"
        "<option value='eligible'>可入基线</option><option value='excluded'>未通过门禁</option></select>"
        "<span id='visible-count' aria-live='polite'></span></div><div id='cards'>"
    )
    by_run = {r["run_id"]: r for r in results}
    for group in report["groups"]:
        check()
        status = "eligible" if group["baseline_eligible"] else "excluded"
        search = _text(
            " ".join(
                [
                    group["name"],
                    str(group.get("dataset_name") or ""),
                    group["executor_type"],
                    canonical(group["parameters"]),
                    *group["exclusion_reasons"],
                    *(name for op in group["recipe"].get("process", []) for name in op),
                ]
            ).lower()
        )
        page.append(
            f"<article class='card' data-status='{status}' data-search='{search}'><div class='card-head'>"
            f"<div><h3>{_text(group['name'])}</h3><p class='muted'>{group['level']} / {group['executor_type']} / "
            f"{_text(group['group_id'])}</p></div><span class='badge {'good' if group['baseline_eligible'] else ''}'>"
            f"{'可入基线' if group['baseline_eligible'] else '未通过门禁'}</span></div>"
        )
        page.append(
            _table(
                ["参数", "请求 / 生效并发", "正式有效 / 失败或无效", "输出保留率"],
                [
                    (
                        group["parameters"],
                        f"{group['requested_np']} / {group['effective_np']}",
                        f"{group['n_valid']} / {group['n_failed_or_invalid']}",
                        group["metrics"]["retention_ratio"]["median"],
                    )
                ],
            )
        )
        page.append(
            _table(
                ["实际算子", "Default 参考名", "目录状态", "不同实现", "限制"],
                [
                    (op["name"], op["reference_name"], op["status"], op["different_implementation"], op["notes"])
                    for op in group.get("implementations", [])
                ],
            )
        )
        page.append(
            f"<p>正式尝试（含重试）：{group.get('formal_attempts', 0)}；失败或无效：{group.get('failed_formal_attempts', 0)}；"
            f"失败/无效率：{_text(group.get('failure_or_invalid_rate'))}（0–1，非记录级错误率）。</p>"
        )
        page.append(
            _table(
                ["指标", "n", "中位数", "最小值", "IQR", "CV", "95% CI"],
                [
                    (key, d["n"], d["median"], d["min"], d["iqr"], d["cv"], d.get("ci95"))
                    for key, d in group["metrics"].items()
                    if d["n"]
                ],
            )
        )
        if group.get("gpu_metrics"):
            page.append(
                "<h4>GPU 逐设备资源</h4><p class='muted'>利用率为 0–1；显存单位为字节。整卡口径，不归因到单个进程；n 为有实测值的正式轮数。</p>"
            )
            for device in group["gpu_metrics"]:
                page.append(
                    f"<p>{_text(device['uuid'])} · {_text(device['names'])} · "
                    f"观测轮数 {device['runs_observed']}/{device['runs_expected']}</p>"
                )
                page.append(
                    _table(
                        ["指标", "n", "中位数", "最小值", "最大值", "IQR"],
                        [
                            (key, d["n"], d["median"], d["min"], d["max"], d["iqr"])
                            for key, d in device["metrics"].items()
                        ],
                    )
                )
        page.append(
            "<details><summary>资源采样口径</summary><pre>"
            + _text(group.get("resource_scopes", []))
            + "</pre></details>"
        )
        page.append("<p><strong>门禁：</strong>" + _text("；".join(group["exclusion_reasons"]) or "通过") + "</p>")
        if group["error_reasons"]:
            page.append("<p><strong>失败原因：</strong>" + _text("；".join(group["error_reasons"])) + "</p>")
        if group.get("stability"):
            stability = group["stability"]
            page.append(
                "<h4>持续负载证据</h4>"
                + _table(
                    ["目标处理秒数", "同会话连续成功处理秒数", "成功轮数", "实际时长达标", "吞吐变化", "峰值 RSS 变化"],
                    [
                        (
                            stability["target_processing_s"],
                            stability["successful_processing_s"],
                            stability["cycles"],
                            stability["duration_achieved"],
                            stability["throughput_change_ratio"],
                            stability["rss_peak_change_ratio"],
                        )
                    ],
                )
            )
            page.append(
                "<p class='muted'>每轮独立进程；跨恢复和失败不拼接时长。轮间校验与准备间隙不计入处理时长。跨轮峰值增长不能直接证明单个 worker 的内存泄漏。</p>"
            )
        if group.get("resident") and group["resident"]["runs"]:
            resident = group["resident"]
            page.append(
                "<h4>单进程常驻漂移</h4>"
                + _table(
                    ["目标稳态秒数", "最长稳态秒数", "时长达标", "完整轮数", "观测不完整轮", "内存指标", "窗口"]
                    + ["内存变化(最坏)", "内存斜率(字节/小时)", "RSS 变化(含文件页)", "句柄增长", "线程增长"],
                    [
                        (
                            resident["target_steady_s"],
                            resident["longest_steady_s"],
                            resident["duration_achieved"],
                            resident["complete_runs"],
                            ", ".join(resident.get("unobserved_runs") or []) or "无",
                            ", ".join(resident["memory_metrics"]),
                            ", ".join(resident["windows"]),
                            resident["memory_change_ratio_max"],
                            resident["memory_slope_bytes_per_hour_max"],
                            resident["rss_change_ratio_max"],
                            resident["handle_growth_max"],
                            resident["thread_growth_max"],
                        )
                    ],
                )
            )
        if group.get("fault"):
            fault = group["fault"]
            page.append(
                "<h4>故障注入与恢复</h4>"
                + _table(
                    ["信号", "注入时刻(s)", "正式尝试", "已注入", "故障清理确认", "恢复并校验通过"]
                    + ["写入检查点", "从检查点续跑", "恢复耗时中位数(s)", "含故障总耗时中位数(s)"],
                    [
                        (
                            fault["signal"],
                            fault["after_s"],
                            fault["trials"],
                            fault["injected"],
                            fault["fault_cleanup_confirmed"],
                            fault["recovered_valid"],
                            fault["checkpoint_written"],
                            fault["checkpoint_resumed"],
                            fault["recovery_wall_time_s"]["median"],
                            fault["total_with_fault_s"]["median"],
                        )
                    ],
                )
            )
            page.append(
                "<p class='muted'>本机进程组信号注入；故障阶段日志与部分输出归档在 fault_phase/，恢复为同一工作目录中的新进程。"
                "SIGKILL/SIGTERM 不会触发 Data-Juicer 检查点写入；不代表 Ray 或节点级故障。</p>"
            )
        if group["level"] == "L3":
            page.append(
                "<h4>算子 / 融合组时间构成</h4><p class='muted'>各组中位数占比，不代表 wall time 占比；不拼接重叠的 load/export 日志区间。</p>"
                + pipeline_chart(group)
            )
        page.append("<details><summary>版本、工作量、模型与运行配置</summary><div class='two'>")
        page.append(
            "<div><h4>身份与硬件</h4><pre>"
            + _text(
                {
                    k: group.get(k)
                    for k in (
                        "environment",
                        "dataset_sha256",
                        "validation_identity",
                        "model_hashes",
                        "input_records",
                        "input_bytes",
                        "input_tokens",
                        "input_pixels",
                        "input_media_seconds",
                    )
                }
            )
            + "</pre></div>"
        )
        page.append(
            "<div><h4>配置与 L0 参照</h4><pre>"
            + _text({k: group[k] for k in ("recipe", "framework_reference", "regression", "warnings")})
            + "</pre></div></div></details>"
        )
        page.append("<details><summary>逐次运行与原始日志</summary><ul>")
        from urllib.parse import quote

        for run_id in group["all_run_ids"]:
            row = by_run[run_id]
            prefix = "runs/" + quote(run_id, safe="")
            page.append(
                f"<li>{_text(run_id)} · {_text(row.get('status'))} · {'预热' if row.get('is_warmup') else '正式'} · "
                f"<a href='{prefix}/result.json'>结果</a> · <a href='{prefix}/console.log'>日志</a> · "
                f"<a href='{prefix}/resources.jsonl'>资源采样</a></li>"
            )
            if row.get("identity_checks_path"):
                page.append(
                    f"<li><a href='{prefix}/identity_checks.jsonl'>受测运行身份检查</a> · "
                    f"源码 / 环境边界验证：{_text(row.get('source_environment_unchanged'))}</li>"
                )
            if row.get("directory_cleanup"):
                cleanup = row["directory_cleanup"]
                page.append(
                    f"<li>目录清理：{_text(cleanup.get('state'))} / {_text(cleanup.get('policy'))} · "
                    f"删除逻辑字节数 {_text(cleanup.get('bytes_removed'))}；原始导出与日志保留。</li>"
                )
            if row.get("ray_task_trace"):
                trace = row["ray_task_trace"]
                usage = row.get("ray_worker_resources") or {}
                stages = "；".join(
                    f"{_text(stage.get('name'))} 最大同时任务 {_text(stage.get('max_concurrent_tasks'))}"
                    f" / worker {_text(stage.get('worker_count'))}"
                    for stage in trace.get("stages") or []
                )
                page.append(
                    f"<li><a href='{prefix}/ray_task_trace.json'>Ray 任务追溯</a> · "
                    f"观察到 worker {_text(trace.get('observed_worker_count'))}（执行 "
                    f"{_text(trace.get('execution_worker_count'))}）/ 节点 {_text(trace.get('observed_node_count'))} · "
                    f"API 快照完整：{_text(trace.get('api_snapshot_complete'))} · "
                    f"执行 worker 退出确认：{_text(trace.get('lifetime_complete'))} · "
                    f"<a href='{prefix}/ray_worker_resources.json'>worker 资源</a> 覆盖 "
                    f"{_text(usage.get('sampled_worker_count'))}/{_text(usage.get('execution_worker_count'))}"
                    f"（忙时覆盖率 {_text(usage.get('busy_coverage'))}），"
                    f"单 worker 峰值 RSS {_text(usage.get('worker_peak_rss_bytes_max'))} B，"
                    f"CPU 时间下界 {_text(usage.get('cpu_time_lower_bound_s'))} s。{stages}</li>"
                )
        page.append("</ul></details></article>")
    page.append(
        "</div><section><h2>口径与限制</h2><ul>"
        + "".join(f"<li>{_text(item)}</li>" for item in report["limitations"])
        + "</ul>"
    )
    if report["read_errors"]:
        page.append("<h3>不可读取的结果（门禁失败）</h3><pre>" + _text(report["read_errors"]) + "</pre>")
    page.append(
        "</section><footer>所有缺失指标保留为空；探索性结果不得替代正式基线。报告无外部脚本、字体或网络依赖。</footer></main>"
    )
    page.append("""<script>
const search=document.getElementById('search'), status=document.getElementById('status');
function filterCards(){let count=0;document.querySelectorAll('.card').forEach(card=>{
const show=card.dataset.search.includes(search.value.toLowerCase())&&
(status.value==='all'||card.dataset.status===status.value);
card.hidden=!show;if(show)count++;});document.getElementById('visible-count').textContent=`显示 ${count} 组`;}
search.addEventListener('input',filterCards);status.addEventListener('change',filterCards);filterCards();
</script></body></html>""")
    return "".join(page)
