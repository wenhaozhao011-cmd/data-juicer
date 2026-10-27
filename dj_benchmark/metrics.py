"""解析当前 Default/Ray 日志；明确区分实测、区间估计和未知值。"""

from __future__ import annotations

import ast
import gzip
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

NUMBER = r"\d+(?:\.\d+)?"
DONE = re.compile(rf"\[(\d+)/(\d+)\] OP \[(.+?)\] Done in ({NUMBER})s\. Left (\d+) samples\.")
EFFECTIVE = re.compile(r"Op \[(.+?)\] running with number of procs:(None|-?\d+)")
RAY_RESOURCES = re.compile(
    r"Op\[(.+?)\] will be executed with the following resources: "
    r"num_cpus: ([^,]+), num_gpus: ([^,]+), concurrency: (.+),\s*$"
)
STAMP = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})\s*\|")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _literal(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None


def _line_time(line):
    match = STAMP.search(line)
    if match:
        return datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S.%f").timestamp()
    return None


def operation_members(name):
    match = re.fullmatch(r"(?:OpFusion|GeneralFusedOP):\((.+)\)", name)
    if match:
        return match[1].split(",")
    if name.startswith("fused:"):
        return name[6:].split(",")
    return [name]


def parse_logs(lines, executor, expected_ops, events=(), check=lambda: None):
    operations, effective, ray_resources, markers, stage_timers = [], {}, [], {}, {}
    warnings, seen = [], set()
    known_input, known_output = None, None
    input_observations = set()
    for raw in lines:
        check()
        line = ANSI.sub("", raw.strip())
        match = DONE.search(line)
        if match:
            identity = (int(match[1]), match[3])
            if identity not in seen:
                seen.add(identity)
                operations.append(
                    {
                        "index": int(match[1]) - 1,
                        "name": match[3],
                        "op_time_s": float(match[4]),
                        "output_records": int(match[5]),
                        "time_source": "default_done_log",
                    }
                )
                known_output = int(match[5])
        match = EFFECTIVE.search(line)
        if match:
            value = _literal(match[2])
            values = effective.setdefault(match[1], [])
            if value not in values:
                values.append(value)
        match = RAY_RESOURCES.search(line)
        if match:
            resource = {
                "name": match[1],
                "num_cpus": _literal(match[2]),
                "num_gpus": _literal(match[3]),
                "concurrency": _literal(match[4]),
                "scope": "configured_scheduling_limit_not_observed_workers",
            }
            if resource not in ray_resources:
                ray_resources.append(resource)
        for text, key in (
            ("Loading dataset from dataset builder...", "load_start"),
            ("Loading dataset with Ray...", "load_start"),
            ("Preparing process operators...", "prepare_start"),
            ("Processing data with DAG monitoring...", "process_start"),
            ("Materializing dataset to collect real metrics...", "materialize_start"),
            ("Exporting dataset to disk...", "export_start"),
        ):
            if text in line:
                markers.setdefault(key, _line_time(line))
        match = re.search(rf"All (OPs|Ops) are done in ({NUMBER})s\.", line)
        if match:
            stage_timers["executor_total_s"] = float(match[2])
            markers["ops_or_export_end"] = _line_time(line)
        match = re.search(
            rf"(Loading configuration|Initializing executor|Running executor) took ({NUMBER}) seconds", line
        )
        if match:
            stage_timers[
                {
                    "Loading configuration": "configuration_s",
                    "Initializing executor": "initialization_s",
                    "Running executor": "executor_run_s",
                }[match[1]]
            ] = float(match[2])
            if match[1] == "Running executor":
                markers["run_end"] = _line_time(line)
        if "An error occurred during Op [" in line or "Error processing operator " in line:
            warnings.append("发现算子异常日志")
        if "Try to fallback to the base runtime environment." in line:
            warnings.append("发现算子异常日志：Ray 运行环境回退，环境约束可能失效")
        if "which is larger than the cpu count" in line:
            warnings.append("顶层 np 被 CPU 数量限制")
        if "samples left after filtering empty text." in line:
            match = re.search(r"(\d+) samples left after filtering empty text\.", line)
            if match:
                input_observations.add(int(match[1]))
                known_input = next(iter(input_observations)) if len(input_observations) == 1 else None
    event_ops = {}
    for event in events:
        check()
        if event.get("event_type") != "op_complete":
            continue
        key = event.get("operation_idx")
        if isinstance(key, int):
            event_ops[key] = event
    pipeline_time = None
    pipeline_source = None
    if executor == "default":
        members = [member for op in operations for member in operation_members(op["name"])]
        fused = any(len(operation_members(op["name"])) > 1 for op in operations)
        complete = Counter(members) == Counter(expected_ops) if fused else members == expected_ops
        if operations and complete:
            pipeline_time = sum(op["op_time_s"] for op in operations)
            pipeline_source = "sum_of_default_fused_group_logs" if fused else "sum_of_default_done_logs"
            if fused:
                warnings.append("融合组只有组耗时，不虚构成员算子耗时；成员顺序以执行日志为准")
        elif expected_ops:
            warnings.append("逐算子完成日志不完整；不推算缺失算子耗时")
    else:
        durations = [event.get("metadata", {}).get("duration_seconds") for _, event in sorted(event_ops.items())]
        if (
            len(durations) == len(expected_ops)
            and durations
            and all(isinstance(d, (int, float)) and d > 0 for d in durations)
        ):
            pipeline_time = sum(durations)
            pipeline_source = "ray_materialized_group_event_sum"
        for idx, name in enumerate(expected_ops):
            event = event_ops.get(idx, {})
            metadata = event.get("metadata", {})
            operations.append(
                {
                    "index": idx,
                    "name": name,
                    "op_time_s": pipeline_time if len(expected_ops) == 1 else None,
                    "output_records": metadata.get("output_rows"),
                    "time_source": "ray_single_op_materialized_group" if len(expected_ops) == 1 else None,
                }
            )
            if known_input is None and metadata.get("input_rows") is not None:
                known_input = metadata["input_rows"]
            if metadata.get("output_rows") is not None:
                known_output = metadata["output_rows"]
        if len(expected_ops) > 1:
            warnings.append("Ray 事件逐算子耗时为组均分，已丢弃；只报告物化组总耗时")
        warnings.append(
            "Ray concurrency 是调度上限；实测并发见 ray_task_trace 的 stage 记录，受测进程树不含 Ray worker"
        )
    for op in operations:
        values = effective.get(op["name"], [])
        op["effective_np"] = values[0] if len(values) == 1 and isinstance(values[0], int) and values[0] > 0 else None
        op["effective_np_observations"] = values
        op["members"] = operation_members(op["name"])
        op["effective_np_source"] = "runtime_np_debug_log" if op["effective_np"] is not None else None
        if executor == "default" and len(op["members"]) > 1 and not values:
            member_values = [effective.get(name, []) for name in op["members"]]
            if all(len(v) == 1 and isinstance(v[0], int) and v[0] > 0 for v in member_values):
                op["effective_np"] = min(v[0] for v in member_values)
                op["effective_np_source"] = "fusion_min_member_runtime_np_implementation_contract"
        if (
            executor == "default"
            and not values
            and op["name"] in ("topk_specified_field_selector", "frequency_specified_field_selector")
        ):
            op["effective_np"] = 1
            op["effective_np_source"] = "serial_selector_implementation_not_runtime_np_log"
            warnings.append("指定字段 Selector 的选择阶段为串行，不支持算子并发扩展")

    def interval(start, end):
        a, b = markers.get(start), markers.get(end)
        return round(b - a, 6) if a is not None and b is not None and b >= a else None

    result = {
        "operations": operations,
        "effective_np_by_name": effective,
        "ray_resources": ray_resources,
        "pipeline_time_s": pipeline_time,
        "pipeline_time_source": pipeline_source,
        "op_time_s": pipeline_time if len(expected_ops) == 1 else None,
        "load_time_s": None,
        "export_time_s": None,
        "load_interval_s": interval("load_start", "prepare_start"),
        "export_interval_s": interval("export_start", "ops_or_export_end" if executor == "ray" else "run_end"),
        "log_input_records": known_input,
        "log_output_records": known_output,
        "warnings": list(dict.fromkeys(warnings)),
        "stage_timers": stage_timers,
        "stage_markers": markers,
        "metric_sources": {
            "load_interval_s": "log_timestamp_interval_not_full_materialized_load",
            "export_interval_s": "log_timestamp_interval_includes_teardown",
            "effective_np": "OP.runtime_np_return_value_not_measured_OS_concurrency",
        },
    }
    return result


def _text_lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as stream:
        yield from stream


def collect_metrics(run_dir, recipe, check=lambda: None):
    run_dir = Path(run_dir)

    def lines():
        log = run_dir / "console.log"
        if log.exists():
            yield from _text_lines(log)
        for path in sorted((run_dir / "work").rglob("*_DEBUG*.txt*")):
            for line in _text_lines(path):
                try:
                    yield json.loads(line)["record"]["message"]
                except (KeyError, TypeError, json.JSONDecodeError):
                    continue

    def events():
        paths = set((run_dir / "work").rglob("events_*.jsonl")) | set((run_dir / "work").rglob("events.jsonl"))
        for path in sorted(paths):
            for line in _text_lines(path):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    result = parse_logs(lines(), recipe["executor_type"], [next(iter(op)) for op in recipe["process"]], events(), check)
    result["monitor_files"] = [str(path.relative_to(run_dir)) for path in (run_dir / "work").rglob("monitor.json")]
    result["event_files"] = [str(path.relative_to(run_dir)) for path in (run_dir / "work").rglob("events*.jsonl")]
    result["execution_plan_files"] = [
        str(path.relative_to(run_dir))
        for path in (run_dir / "work").rglob("*.json")
        if any(key in path.name.lower() for key in ("dag", "pipeline", "execution", "job_summary"))
    ]
    return result


def throughput(workload, seconds):
    dimensions = {
        "records_per_s": ("input_records", 1),
        "mb_per_s": ("input_bytes", 1e6),
        "tokens_per_s": ("input_tokens", 1),
        "images_per_s": ("input_images", 1),
        "mpixels_per_s": ("input_pixels", 1e6),
        "media_hours_per_wall_hour": ("input_media_seconds", 1),
    }
    return {
        metric: (
            workload.get(key) / scale / seconds
            if seconds is not None and seconds > 0 and workload.get(key) is not None
            else None
        )
        for metric, (key, scale) in dimensions.items()
    }
