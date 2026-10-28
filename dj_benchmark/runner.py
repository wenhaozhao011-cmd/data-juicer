"""独立运行、持久化、恢复和远端提交；不修改 Data-Juicer 算子或执行器。"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import random
import shlex
import signal
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .config import ConfigError, DiskCapacityShortfall, fingerprint, render_recipe
from .compat import prune_injected_options
from .data import (
    build_manifest,
    data_files,
    field,
    file_sha256,
    manifest_binding_errors,
    media_leaves,
    records,
    validate_visible_output,
    verify_manifest,
    workload_fingerprint,
)
from .execution import (
    Budget,
    DeadlineExceeded,
    RayJobsClient,
    RayWorkerSampler,
    atomic_json,
    cleanup_run_directories,
    cleanup_signals,
    deadline_guard,
    run_command,
    stop_ray_job,
    summarize_ray_worker_resources,
)
from .metrics import collect_metrics, operation_members, throughput
from .resources import environment_info, native_library_info, processing_trend


def run_environment(execution, run_dir, temp_dir=None):
    env = dict(os.environ)
    env.update(execution["env"])
    env.update(
        {
            "PYTHONHASHSEED": str(execution["seed"]),
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "DJ_PRODUCED_DATA_DIR": str(run_dir / "artifacts"),
            "HF_DATASETS_CACHE": str(run_dir / "cache"),
            "TMPDIR": str(temp_dir or run_dir / "tmp"),
        }
    )
    if execution["offline"]:
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "UV_OFFLINE": "1",
                "PIP_NO_INDEX": "1",
            }
        )
    # 明确使用当前源码时也要让子进程可定位包，而非依赖调用目录。
    root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return env


def prepare_manifest(group, budget):
    workload = group["workload"]
    recipe = group["recipe"]
    source = recipe.get("dataset_path")
    if workload.get("manifest"):
        manifest_path = Path(workload["manifest"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        errors = verify_manifest(manifest, budget.check)
        if errors:
            raise ConfigError("；".join(errors))
        errors = manifest_binding_errors(manifest, recipe, workload)
        if errors:
            raise ConfigError("；".join(errors))
    else:
        if not source:
            raise ConfigError("复杂 dataset 配置必须提供与实际输入一致的 workload.manifest")
        keys = recipe.get("text_keys", ["text"])
        keys = [keys] if isinstance(keys, str) else keys
        manifest = build_manifest(
            source,
            keys,
            workload.get("media_keys"),
            budget.check,
            probe_media=workload.get("probe_media", False),
            tokenizer=workload.get("tokenizer"),
            media_root=workload.get("media_root"),
        )
    if manifest.get("missing_media"):
        raise ConfigError(f"输入缺失 {len(manifest['missing_media'])} 个媒体文件")
    # 离线预计算的 token/像素/媒体时长不得用记录数估算。
    overrides = {}
    for key in ("input_tokens", "input_pixels", "input_images", "input_media_seconds"):
        if key in workload:
            if not isinstance(workload[key], (int, float)) or workload[key] < 0:
                raise ConfigError(f"workload.{key} 必须为非负数")
            if manifest.get(key) != workload[key]:
                overrides[key] = {"measured": manifest.get(key), "declared": workload[key]}
            manifest[key] = workload[key]
    manifest["workload_metadata"] = workload.get("metadata", {})
    manifest["workload_overrides"] = overrides
    manifest["workload_verified"] = not overrides
    manifest["workload_sha256"] = workload_fingerprint(manifest)
    return manifest


def validation_identity(validation, check=lambda: None):
    """绑定规则、参考数据及黄金媒体内容，不以可变的文件路径充当证据。"""
    rules = copy.deepcopy(validation)
    for key in ("golden", "filter_reference", "duplicate_pairs"):
        if not validation.get(key):
            continue
        path = Path(validation[key])
        evidence = [{"sha256": file_sha256(p, check), "bytes": p.stat().st_size} for p in data_files(path)]
        if key == "golden":
            root = path if path.is_dir() else path.parent
            for row in records(path, check):
                for name in validation.get("artifact_fields", []):
                    for item in media_leaves(field(row, name, [])):
                        media = root / item
                        evidence.append({"sha256": file_sha256(media, check), "bytes": media.stat().st_size})
        rules[key] = evidence
    return fingerprint({"normalization_version": 2, "rules": rules})


class SourceEnvironmentDrift(ConfigError):
    pass


def capacity_check(paths, execution, phase, check=lambda: None):
    """显式最低空闲字节门；默认关闭。启发式预检，不声称空间预留或准确峰值估算，
    也不保证后续不会写满；同盘路径返回同一设备的真实空闲量。"""
    import psutil

    minimum = execution.get("min_free_bytes") or 0
    if not minimum:
        return None
    observed = {"phase": phase, "min_free_bytes": minimum, "paths": []}
    for label, path in paths:
        check()
        # 路径可能尚未创建（如本轮 output 目录）；用最近存在祖先定位真实设备。
        probe, missing = Path(path), []
        while not probe.exists():
            missing.append(probe)
            if probe.parent == probe:
                break
            probe = probe.parent
        try:
            usage = psutil.disk_usage(str(probe))
        except OSError as exc:
            raise DiskCapacityShortfall(f"{phase} 前磁盘容量不可读（{label}）：{exc}") from exc
        observed["paths"].append(
            {
                "path": str(path),
                "device_path": str(probe),
                "device_of_missing_suffix": [str(item) for item in reversed(missing)],
                "free_bytes": usage.free,
                "total_bytes": usage.total,
            }
        )
        if usage.free < minimum:
            raise DiskCapacityShortfall(
                f"{phase} 前磁盘空闲不足（{label}）：{usage.free} < {minimum} 字节，路径 {path}"
            )
    return observed


def capacity_paths(recipe, run_dir, temp_dir):
    """输出、校验 SQLite 所在 scratch 与结果目录分别观察；不把输出盘容量当作临时盘容量。"""
    output = Path(recipe["export_path"]).parent
    return [("output", output), ("scratch", Path(temp_dir)), ("results", Path(run_dir))]


def environment_identity(info):
    """只绑定稳定的执行身份，不把负载、磁盘余量或机型采样混入漂移判断。"""
    keys = (
        "git_commit",
        "git_dirty",
        "source_sha256",
        "source_root",
        "source_hash_scope",
        "lockfiles",
        "packages",
        "python",
        "dj_version",
        "git_identity_scope",
    )
    identity = {key: copy.deepcopy(info.get(key)) for key in keys}
    if "native_libraries" in info:
        identity["native_libraries"] = copy.deepcopy(info["native_libraries"])
    return identity


def check_environment_identity(expected, execution, budget, path, phase, actual=None, native_env=None, captured=None):
    """在边界处重新 Hash 源码及已声明动态库；不扫描输入/黄金数据，不补造缺失身份。"""
    event = {
        "phase": phase,
        "captured_at": time.time(),
        "expected": expected,
        "scope": "boundary_source_hash_package_versions_explicit_media_libraries_not_continuous_monitor",
    }
    error = None
    try:
        detected = actual if actual is not None else environment_info(execution["cwd"], budget.check)
        if native_env is not None:
            detected = {**detected, "native_libraries": native_library_info(native_env, budget.check, execution["cwd"])}
        identity = environment_identity(detected)
        changed = [
            key
            for key in set(expected or {}) | set(identity)
            if expected is not None and expected.get(key) != identity.get(key)
        ]
        if (
            not identity.get("source_sha256")
            or not identity.get("python")
            or not isinstance(identity.get("packages"), dict)
        ):
            error = "源码或环境身份缺失，无法证明未漂移"
        elif changed:
            error = "源码或环境身份漂移：" + ", ".join(sorted(changed))
        event.update(actual=identity, changed_fields=sorted(changed), passed=error is None)
        if captured is not None:
            captured.update(detected)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as exc:
        error = f"源码或环境身份读取失败：{type(exc).__name__}: {exc}"
        event.update(actual=None, passed=False)
    event["error"] = error
    try:
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    except OSError as exc:
        raise SourceEnvironmentDrift(f"身份校验证据写入失败：{exc}") from exc
    if error:
        raise SourceEnvironmentDrift(error)
    return identity


def _gates(result, group, statistics):
    reasons = []
    if result.get("source_environment_unchanged") is False:
        reasons.append("源码或环境在运行边界发生漂移或身份不可读")
    if result["status"] != "success":
        reasons.append("进程未成功完成")
    if result.get("correctness_passed") is not True:
        reasons.append("正确性未通过或未配置")
    if not result.get("input_unchanged"):
        reasons.append("输入 Hash 未完成前后验证")
    if result.get("cleanup_confirmed") is not True:
        reasons.append("任务清理未确认")
    recipe = result["recipe"]
    # 从检查点续跑时，已完成的前缀算子不会再执行，只核验实际运行的剩余算子。
    process = recipe["process"][(result.get("fault") or {}).get("resumed_ops", 0) :]
    expected = [next(iter(op)) for op in process]
    requested = [next(iter(op.values())).get("num_proc", recipe["np"]) for op in process]
    effective = [op.get("effective_np") for op in result.get("operations", [])]
    if recipe["executor_type"] == "default" and expected:
        from collections import Counter, defaultdict

        requests = defaultdict(list)
        for name, value in zip(expected, requested):
            requests[name].append(value)
        members = [name for op in result.get("operations", []) for name in operation_members(op["name"])]
        mismatch = Counter(members) != Counter(expected)
        for op in result.get("operations", []):
            values = [requests[name].pop(0) for name in operation_members(op["name"]) if requests[name]]
            if not values or op.get("effective_np") != min(values):
                mismatch = True
        if mismatch:
            reasons.append("算子请求并发与生效并发不一致或缺失（融合组按成员最小值核验）")
    if (
        recipe.get("auto_op_parallelism")
        or recipe.get("adaptive_batch_size")
        or recipe.get("elastic_juicer_adaptive_batching")
    ):
        reasons.append("自动并发或自动批大小开启，不满足受控基线")
    dropped_compat = (result.get("compat_assumptions") or {}).get("dropped_keys") or []
    if any(
        key in dropped_compat
        for key in ("auto_op_parallelism", "adaptive_batch_size", "elastic_juicer_adaptive_batching")
    ):
        # 键被裁剪意味着目标 DJ 不支持该开关、不可能开启；运行期防御失效，改由 load 期受控矩阵校验承担，需留痕。
        result.setdefault("warnings", []).append(
            "目标 DJ 不认识自动并发/自适应批大小开关，已裁剪；受控基线不再有运行期 auto 防御，依赖 load 期受控矩阵校验"
        )
    if result.get("model_unchanged") is False or result.get("validation_unchanged") is False:
        reasons.append("模型或正确性参考在运行期间已变化")
    if result.get("log_input_records") is not None and result["log_input_records"] != result.get("input_records"):
        reasons.append("加载后输入行数与 manifest 不同")
    if result.get("log_output_records") is not None and result["log_output_records"] != result.get("output_records"):
        reasons.append("导出行数与处理完成日志不符")
    if not result.get("wall_time_s"):
        reasons.append("缺少有效挂钟耗时")
    if group["level"] in ("L1", "L2") and (result.get("op_time_s") is None or result["op_time_s"] <= 0):
        reasons.append("缺少单算子实测耗时")
    if recipe.get("skip_op_error") or any(next(iter(op.values())).get("skip_op_error") for op in recipe["process"]):
        reasons.append("skip_op_error 开启，可能跳过失败样本")
    if any("异常日志" in warning for warning in result.get("warnings", [])):
        reasons.append("算子日志含异常")
    result["requested_np"] = requested[0] if len(requested) == 1 else requested
    result["effective_np"] = effective[0] if len(effective) == 1 else (effective or None)
    fault = result.get("fault")
    if fault:
        if fault.get("fault_injected_at_s") is None:
            reasons.append("故障未在受测进程运行期间注入（进程已提前结束）")
        if fault.get("cleanup_confirmed") is not True:
            reasons.append("故障阶段进程清理未确认")
        if group["fault"]["require_checkpoint_resume"] and not fault.get("checkpoint_resumed"):
            reasons.append("要求从检查点续跑，但恢复运行未加载故障前写入的检查点")
    result["valid"] = not reasons
    baseline = list(reasons)
    if fault:
        baseline.append("故障注入组用于恢复验证，不作为性能基线")
    if not result.get("semantic_verified"):
        baseline.append("尚未通过黄金输出或语义校验")
    if result.get("workload_verified") is not True:
        baseline.append("工作量存在未经离线实测验证的手动覆盖或缺失验证证据")
    duration = result.get("op_time_s") if group["level"] in ("L1", "L2") else result.get("wall_time_s")
    if duration is None or duration < statistics["min_op_time_s"]:
        baseline.append("未达到最短有效测量时间")
    if not result["environment"].get("instance_type"):
        baseline.append("未锁定具体机型 instance_type")
    if not result["environment"].get("git_commit"):
        baseline.append("缺少 Git Commit")
    if recipe["executor_type"] == "ray":
        trace = result.get("ray_task_trace") or {}
        if not result.get("ray_topology", {}).get("alive_node_count"):
            baseline.append("未采集到有效 Ray 节点拓扑")
        # 普通 RayExecutor 不打印资源日志；任务追溯中的 required_resources 是实际调度请求。
        scheduled = any(stage.get("required_resources") for stage in trace.get("stages") or [])
        if not result.get("ray_resources") and not scheduled and expected:
            baseline.append("未采集 Ray 调度资源配置")
        expected_nodes = group["environment"].get("expected_ray_nodes")
        if expected_nodes and result.get("ray_topology", {}).get("alive_node_count") != expected_nodes:
            baseline.append("Ray 实测存活节点数与预期不一致")
        if not trace.get("identity_verified") or not trace.get("api_snapshot_complete"):
            baseline.append("Ray 任务快照身份或 API 完整性未通过")
        elif not trace.get("lifetime_complete"):
            baseline.append("Ray 执行 worker 退出或生命周期未确认")
        if not (result.get("ray_worker_resources") or {}).get("complete"):
            baseline.append("Ray 执行 worker 进程资源采样未达到任务忙时覆盖率门槛")
    if result["environment"].get("git_dirty") is not False:
        baseline.append("工作区未冻结到干净提交或状态未知")
    model_parameters = [
        key
        for op in recipe["process"]
        for key, value in next(iter(op.values())).items()
        if value and ("model" in key or "tokenizer" in key or key.startswith("hf_"))
    ]
    implicit_assets = {"language_id_score_filter", "perplexity_filter", "flagged_words_filter", "stopwords_filter"}
    if (model_parameters or implicit_assets.intersection(expected)) and not (
        result.get("model_hashes") or result["environment"].get("model_revisions")
    ):
        baseline.append("模型或词表未锁定文件 Hash 或 revision")
    if result.get("process_environment_verified") is not True:
        baseline.append("受测入口解释器与环境采集解释器未证实一致")
    if result.get("source_environment_unchanged") is not True:
        baseline.append("源码或环境身份未完成运行边界前后验证")
    if not result.get("validation_identity") or result.get("validation_unchanged") is not True:
        baseline.append("正确性参考身份未完成前后验证")
    gpu_requested = any(
        p.get("accelerator") == "cuda" or p.get("num_gpus", 0) > 0 for op in recipe["process"] for p in op.values()
    )
    if gpu_requested and not (result.get("resources") or {}).get("gpu"):
        baseline.append("GPU 算子缺少实测 GPU 指标")
    result["invalid_reasons"] = list(dict.fromkeys(reasons))
    result["baseline_exclusion_reasons"] = list(dict.fromkeys(baseline))
    result["baseline_eligible"] = not baseline and not result["is_warmup"]


def inject_fault(command, recipe, run_dir, execution, budget, env, fault):
    """故障阶段：按时向进程组发信号，归档其日志与部分输出，只保留 Data-Juicer 检查点供恢复。"""
    import shutil

    inject = {"after_s": fault["after_s"], "signal": fault["signal"]}
    phase = run_command(command, run_dir, execution, budget, env, "fault_console.log", False, inject)
    phase.update(signal=fault["signal"], after_s=fault["after_s"], archived=[], checkpoint_ops=0)
    if not phase["cleanup_confirmed"] or phase["status"] in ("deadline", "interrupted"):
        return phase
    run_dir = Path(run_dir).resolve()
    archive = run_dir / "fault_phase"
    work_dir = Path(recipe["work_dir"])
    # 部分输出与 HF 缓存移走，恢复运行只能借助 Data-Juicer 自己的检查点；属主标记保留给后续清理。
    # 缓存移入自身的隐藏子目录，随 scratch 策略一并删除；其余作为故障证据保留。
    cache_dir = Path(recipe["ds_cache_dir"])
    # 检查点只存数据集，已完成算子写入的产物仍以绝对路径引用 artifacts；有检查点时产物原地保留。
    has_checkpoint = (work_dir / "ckpt" / "latest").is_dir()
    phase["artifacts_retained_for_checkpoint"] = has_checkpoint
    roots = {
        "work": (work_dir, archive / "work"),
        "output": (Path(recipe["export_path"]).parent, archive / "output"),
        "cache": (cache_dir, cache_dir / ".fault_phase"),
    }
    if not has_checkpoint:
        roots["artifacts"] = (run_dir / "artifacts", archive / "artifacts")
    sources = [
        (path, destination / path.name)
        for label, (root, destination) in roots.items()
        if root.is_dir()
        for path in sorted(root.iterdir())
        if path.name not in (".benchmark-owner", ".fault_phase") and not (label == "work" and path.name == "ckpt")
    ]
    for source, target in sources:
        budget.check()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        phase["archived"].append(str(target.relative_to(run_dir)))
    try:
        if has_checkpoint:
            records = json.loads((work_dir / "ckpt" / "ckpt_op.json").read_text(encoding="utf-8"))
            phase["checkpoint_ops"] = len(records) if isinstance(records, list) else 0
    except (OSError, ValueError):
        phase["warnings"] = ["故障后检查点记录不可读，按未写入处理"]
    phase["scope"] = "local_process_group_signal; recovery_is_fresh_process_same_work_dir; not_ray_or_node_failure"
    return phase


def run_once(group, execution, statistics, run_dir, budget, repeat_index=0, warmup=False, attempt=0):
    run_dir = Path(run_dir)
    recipe = copy.deepcopy(group["recipe"])
    temp_dir = run_dir / "tmp"
    ownership_token = uuid.uuid4().hex
    result = {
        "schema_version": "1.0",
        "run_id": run_dir.name,
        "group_id": group["group_id"],
        "name": group["name"],
        "dataset_name": group.get("dataset_name"),
        "level": group["level"],
        "is_warmup": warmup,
        "repeat_index": repeat_index,
        "attempt": attempt,
        "parameters": group["parameters"],
        "session_id": execution.get("_session_id"),
        "measurement_contract": "external-v3",
        "recipe": recipe,
        "status": "preparing",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "valid": False,
        "baseline_eligible": False,
        "correctness_passed": None,
        "input_unchanged": None,
        "model_load_probe_s": None,
        "ray_topology": {},
        "backend": execution["backend"],
        "warnings": [],
        "temp_dir": str(temp_dir),
        "temp_retention": "retained_for_audit_no_reuse",
        "validation": group["validation"],
        "workload": group["workload"],
        "cleanup_confirmed": True,
        "environment": dict(group["environment"]),
    }
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(run_dir / "result.json", result)
        budget.check(execution["cleanup_grace_s"])
        for sub in ("cache", "artifacts", "output", "work"):
            (run_dir / sub).mkdir(exist_ok=False)
        if os.name == "posix" and len(os.fsencode(temp_dir)) > 70:
            temp_root = Path(execution["temp_root"])
            temp_root.mkdir(parents=True, exist_ok=True)
            temp_dir = Path(tempfile.mkdtemp(prefix="b-", dir=temp_root))
            result["temp_dir"] = str(temp_dir)
            (run_dir / "tmp").symlink_to(temp_dir, target_is_directory=True)
        else:
            temp_dir.mkdir(exist_ok=False)
        for directory in (run_dir / "cache", run_dir / "artifacts", temp_dir):
            atomic_json(
                directory / ".benchmark-owner",
                {"run_id": run_dir.name, "token": ownership_token, "path": str(directory)},
            )
        recipe = render_recipe(group, run_dir, temp_dir)
        # 按目标 DJ 实际接受的选项裁剪框架注入键；探测失败保守保留。不参与 suite_hash。
        dropped, probe = prune_injected_options(recipe, execution["command"])
        if dropped:
            result["compat_assumptions"] = {"dropped_keys": dropped, "detected_by": probe}
        result["recipe"] = recipe
        Path(recipe["work_dir"]).mkdir(parents=True, exist_ok=True)
        result["capacity_checks"] = checks = []

        def gate(phase):
            try:
                observed = capacity_check(capacity_paths(recipe, run_dir, temp_dir), execution, phase, budget.check)
            except DiskCapacityShortfall as exc:
                checks.append({"phase": phase, "error": str(exc)})
                raise
            if observed:
                checks.append(observed)

        gate("launch")
        env = run_environment(execution, run_dir, temp_dir)
        for op in recipe["process"]:
            params = next(iter(op.values()))
            for key, value in params.items():
                if (
                    isinstance(value, str)
                    and "${" in value
                    and (key.startswith("hf_") or "model" in key or key.endswith(("_path", "_dir", "_file")))
                ):
                    raise ConfigError(f"算子路径环境变量未解析：{key}={value}")
            if recipe["executor_type"] == "ray":
                runtime = params.setdefault("runtime_env", {}) or {}
                propagated = {
                    k: v
                    for k, v in env.items()
                    if k
                    in (
                        "PYTHONHASHSEED",
                        "TOKENIZERS_PARALLELISM",
                        "HF_HUB_OFFLINE",
                        "HF_DATASETS_OFFLINE",
                        "TRANSFORMERS_OFFLINE",
                        "UV_OFFLINE",
                        "PIP_NO_INDEX",
                    )
                }
                runtime["env_vars"] = {**runtime.get("env_vars", {}), **propagated}
                params["runtime_env"] = runtime
        identity_path = run_dir / "identity_checks.jsonl"
        result["identity_checks_path"] = str(identity_path)
        detected = {}
        # 协调端与远端可以使用不同安装环境；远端绑定自己的首轮身份，不套用协调端的包版本或路径。
        expected = execution.get("_worker_environment")
        worker_binding_path = execution.get("_worker_binding_path")
        if worker_binding_path and Path(worker_binding_path).exists():
            try:
                saved = json.loads(Path(worker_binding_path).read_text(encoding="utf-8"))
                if not isinstance(saved, dict) or (expected is not None and expected != saved):
                    raise ValueError("持久身份锚点与提交身份不一致")
                expected = saved
            except (OSError, ValueError) as exc:
                raise SourceEnvironmentDrift(f"受测端身份锚点不可读或不一致：{exc}") from exc
        initial_identity = check_environment_identity(
            expected, execution, budget, identity_path, "run_preparation", native_env=env, captured=detected
        )
        result["environment"] = {
            **group["environment"],
            **detected,
            "declared": group["environment"],
            "page_cache_state": execution["page_cache_state"],
            "page_cache_state_source": (
                "declared_with_before_run_hook" if execution["before_run"] else "declared_not_measured"
            ),
            "offline_requested": execution["offline"],
        }
        # 首次采集成功就固定锚点；输入准备/setup/校验失败不能让下一轮重新选择身份。
        result["execution_environment_identity"] = initial_identity
        if worker_binding_path and not Path(worker_binding_path).exists():
            try:
                atomic_json(Path(worker_binding_path), initial_identity)
            except OSError as exc:
                raise SourceEnvironmentDrift(f"受测端身份锚点写入失败：{exc}") from exc
        atomic_json(run_dir / "result.json", result)
        if execution.get("_suite_environment") and not execution.get("ray_trace_by_coordinator"):
            check_environment_identity(
                execution["_suite_environment"],
                execution,
                budget,
                identity_path,
                "local_suite_binding",
                actual={k: v for k, v in result["environment"].items() if k != "native_libraries"},
            )
        import shutil

        executable = shutil.which(execution["command"][0])
        result["process_environment_verified"] = bool(
            executable and Path(executable).resolve() == Path(sys.executable).resolve()
        )
        result["validation_identity"] = validation_identity(group["validation"], budget.check)
        manifest = prepare_manifest(group, budget)
        atomic_json(run_dir / "manifest.json", manifest)
        for key, value in manifest.items():
            if key.startswith("input_") or key == "dataset_sha256":
                result[key] = value
        result["dataset_manifest_path"] = str(run_dir / "manifest.json")
        result["workload_verified"] = manifest["workload_verified"]
        result["workload_overrides"] = manifest["workload_overrides"]
        result["workload_sha256"] = manifest["workload_sha256"]
        model_hashes = {}
        for model_path, expected in group["environment"].get("model_files", {}).items():
            actual = file_sha256(model_path, budget.check)
            if expected and actual != expected:
                raise ConfigError(f"模型 Hash 不匹配：{model_path}")
            model_hashes[model_path] = actual
        result["model_hashes"] = model_hashes
        cores = result["environment"].get("physical_cores")
        requested = [recipe["np"]] + [next(iter(op.values()))["num_proc"] for op in recipe["process"]]
        if recipe["executor_type"] == "default" and cores and max(requested) > cores:
            raise ConfigError(f"请求并发 {max(requested)} 超过本机物理核数 {cores}")
        topology_address = execution.get("ray_topology_address") or execution.get("ray_jobs", {}).get("address")
        ray_client = None
        if recipe["executor_type"] == "ray" and topology_address:
            ray_client = RayJobsClient({**execution["ray_jobs"], "address": topology_address}, budget)
            try:
                result["ray_topology"] = ray_client.topology()
                atomic_json(run_dir / "ray_topology.json", result["ray_topology"])
            except DeadlineExceeded:
                raise
            except (OSError, ValueError, KeyError) as exc:
                result["warnings"].append(f"Ray 拓扑采集失败：{exc}")
        recipe_path = run_dir / "recipe.yaml"
        recipe_path.write_text(yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False), encoding="utf-8")
        if execution["before_run"]:
            command = [arg.replace("${RUN_DIR}", str(run_dir)) for arg in execution["before_run"]]
            setup = run_command(command, run_dir, execution, budget, env, "before_run.log", False)
            if setup["status"] != "success" or not setup["cleanup_confirmed"]:
                result.update(setup)
                raise ConfigError("before_run 失败，未启动受测算子")
        if execution.get("model_probe_command"):
            probe = run_command(execution["model_probe_command"], run_dir, execution, budget, env, "model_probe.log")
            result["model_load_probe"] = probe
            if probe["status"] != "success" or not probe["cleanup_confirmed"]:
                result.update(status=probe["status"], cleanup_confirmed=probe["cleanup_confirmed"])
                raise ConfigError("模型加载探针失败；未启动受测算子")
            result["model_load_probe_s"] = probe["wall_time_s"]
            result["model_probe_scope"] = "independent_command_including_process_start_not_worker_load_sum"
        command = list(execution["command"]) + ["--config", str(recipe_path)]
        if recipe.get("debug"):
            command.append("--debug")
        result["command"] = command
        check_environment_identity(initial_identity, execution, budget, identity_path, "before_launch", native_env=env)
        result["status"] = "running"
        atomic_json(run_dir / "result.json", result)
        fault = None if warmup else group.get("fault")
        if fault:
            result["fault"] = inject_fault(command, recipe, run_dir, execution, budget, env, fault)
            if result["fault"]["status"] in ("deadline", "interrupted"):
                result.update(status=result["fault"]["status"], cleanup_confirmed=result["fault"]["cleanup_confirmed"])
                return result
            if not result["fault"]["cleanup_confirmed"]:
                result["cleanup_confirmed"] = False
                raise ConfigError("故障阶段进程清理未确认，不启动恢复运行")
            atomic_json(run_dir / "result.json", result)
            check_environment_identity(
                initial_identity, execution, budget, identity_path, "before_fault_recovery", native_env=env
            )
        ray_sampler, sampler_stopped = None, True
        if ray_client:
            ray_sampler = RayWorkerSampler(
                ray_client, run_dir / "ray_worker_samples.jsonl", execution["sample_interval_s"]
            ).start()
        try:
            execution_result = run_command(command, run_dir, execution, budget, env)
        finally:
            if ray_sampler:
                sampler_stopped = ray_sampler.stop(execution["cleanup_grace_s"])
        result.update(execution_result)
        result["warnings"].extend((result.get("resources") or {}).get("warnings", []))
        if not sampler_stopped:
            # 采样线程仍在请求/写文件，不能汇总也不能启动下一轮测量。
            result["cleanup_confirmed"] = False
            result["warnings"].append("Ray worker 采样线程未在清理期限内退出")
        elif ray_client and execution.get("ray_trace_by_coordinator"):
            result["ray_worker_resources"] = {"sampler": ray_sampler.meta()}
        elif ray_client and result["status"] not in ("deadline", "interrupted"):
            # 本机 driver 已退出；按其 PID 关联 Ray 作业，等待执行 worker 退出并核对生命周期。
            try:
                process_identity = json.loads((run_dir / "process.json").read_text(encoding="utf-8"))
                trace = ray_client.task_trace(None, process_identity, execution["cleanup_grace_s"])
                result["ray_task_trace"] = trace
                atomic_json(run_dir / "ray_task_trace.json", trace)
                result["ray_worker_resources"] = summarize_ray_worker_resources(
                    list(ray_sampler.samples), trace, ray_sampler.meta()
                )
                atomic_json(run_dir / "ray_worker_resources.json", result["ray_worker_resources"])
                result["warnings"].extend(trace["reasons"])
            except DeadlineExceeded:
                raise
            except (OSError, ValueError, KeyError, TypeError) as exc:
                result["warnings"].append(f"Ray 任务追溯不可用：{exc}")
        metrics_recipe = recipe
        if fault:
            # 故障阶段的日志已归档，此处只会命中恢复运行自己的输出。
            work_dir = Path(recipe["work_dir"])
            logs = [run_dir / "console.log"]
            logs += [p for p in work_dir.rglob("*.txt") if "ckpt" not in p.relative_to(work_dir).parts]
            resumed = any(
                path.is_file() and "Loading dataset from checkpoint" in path.read_text(errors="replace")
                for path in logs
            )
            result["fault"]["checkpoint_resumed"] = resumed
            result["fault"]["resumed_ops"] = result["fault"]["checkpoint_ops"] if resumed else 0
            result["fault"]["recovery_wall_time_s"] = result["wall_time_s"]
            result["fault"]["total_with_fault_s"] = result["fault"]["wall_time_s"] + result["wall_time_s"]
            metrics_recipe = {**recipe, "process": recipe["process"][result["fault"]["resumed_ops"] :]}
        if recipe["executor_type"] == "ray" and result["status"] != "success":
            result["cleanup_confirmed"] = False
            result["warnings"].append("本机 driver 已结束，但不能证明 Ray 远端任务或 actor 已停止")
        if result["status"] in ("deadline", "interrupted"):
            return result
        budget.check(execution["cleanup_grace_s"])
        check_environment_identity(initial_identity, execution, budget, identity_path, "after_process", native_env=env)
        prior_warnings = result["warnings"]
        result.update(collect_metrics(run_dir, metrics_recipe, budget.check))
        result["warnings"] = prior_warnings + result["warnings"]
        markers = result.get("stage_markers") or {}
        window = (
            markers.get("process_start") or markers.get("prepare_start"),
            markers.get("export_start" if recipe["executor_type"] == "default" else "ops_or_export_end"),
        )
        samples_path = run_dir / "resources.jsonl"
        if result.get("resources") and samples_path.exists() and None not in window and window[0] < window[1]:
            # Default 的处理窗口在导出前结束；Ray 懒执行在导出中物化，窗口延到算子完成日志。
            # 有阶段标记时不再使用整轮启发式窗口，即使处理窗口过短而不完整。
            trend = processing_trend(samples_path, *window)
            result["resources"]["in_run_trend"] = trend
        if recipe["executor_type"] == "ray" and result["status"] in ("timeout", "deadline", "interrupted"):
            result["cleanup_confirmed"] = False
            result["warnings"].append("仅终止本机 driver，不能证明 Ray 远端任务已停止")
        if result["status"] == "success":
            budget.check()
            gate("validation")
            result.update(
                validate_visible_output(
                    recipe["export_path"],
                    manifest,
                    group["validation"],
                    run_dir,
                    budget.check,
                    scratch_dir=temp_dir,
                    timeout_s=execution.get("output_visibility_timeout_s", 0),
                    poll_s=execution.get("output_visibility_poll_s", 2),
                    log_output_records=result.get("log_output_records"),
                )
            )
            integrity_errors = verify_manifest(manifest, budget.check)
            result["input_unchanged"] = not integrity_errors
            result["warnings"].extend(integrity_errors)
            result["model_unchanged"] = all(
                file_sha256(p, budget.check) == digest for p, digest in model_hashes.items()
            )
            result["validation_unchanged"] = result["validation_identity"] == validation_identity(
                group["validation"], budget.check
            )
        succeeded = result["status"] == "success"
        result["throughput"] = throughput(
            manifest, (result.get("op_time_s") or result.get("pipeline_time_s")) if succeeded else None
        )
        result["end_to_end_throughput"] = throughput(manifest, result.get("wall_time_s") if succeeded else None)
        duration, probe = result.get("op_time_s"), result.get("model_load_probe_s")
        result["op_time_minus_probe_estimate_s"] = max(0, duration - probe) if duration and probe else None
        check_environment_identity(
            initial_identity, execution, budget, identity_path, "after_validation", native_env=env
        )
        result["source_environment_unchanged"] = True
        _gates(result, group, statistics)
        result["directory_cleanup"] = {
            "policy": execution.get("cleanup_success", "scratch"),
            "deleted": [],
            "state": "retained_invalid_or_remote_run",
        }
        if result.get("valid") and recipe["executor_type"] == "default":
            result["directory_cleanup"]["state"] = "in_progress"
            atomic_json(run_dir / "result.json", result)
            cleaned = cleanup_run_directories(
                run_dir, temp_dir, ownership_token, execution.get("cleanup_success", "scratch"), budget.check
            )
            result["directory_cleanup"] = {**cleaned, "state": "failed" if cleaned["errors"] else "complete"}
            if str(temp_dir) in cleaned["deleted"]:
                result["temp_retention"] = "removed_after_successful_validation"
            if cleaned["errors"]:
                result["valid"] = result["baseline_eligible"] = False
                result["invalid_reasons"].extend(cleaned["errors"])
                result["baseline_exclusion_reasons"].extend(cleaned["errors"])
    except SourceEnvironmentDrift as exc:
        result.update(
            status="identity_drift",
            error=str(exc),
            valid=False,
            baseline_eligible=False,
            source_environment_unchanged=False,
        )
    except DeadlineExceeded as exc:
        result.update(status="deadline", error=str(exc), valid=False, baseline_eligible=False)
    except KeyboardInterrupt:
        result.update(status="interrupted", error="用户中断", valid=False, baseline_eligible=False)
    except Exception as exc:
        if result["status"] not in ("timeout", "deadline", "interrupted"):
            result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["valid"] = result["baseline_eligible"] = False
    finally:
        if result.get("directory_cleanup", {}).get("state") == "in_progress":
            result["directory_cleanup"]["state"] = "interrupted_or_failed"
        if result.get("error") and not result.get("valid"):
            result.setdefault("invalid_reasons", []).append(result["error"])
            result.setdefault("baseline_exclusion_reasons", []).append(result["error"])
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        if not result.get("valid") and "invalid_reasons" not in result:
            result["invalid_reasons"] = [result.get("error", "运行未完成")]
            result["baseline_exclusion_reasons"] = result["invalid_reasons"]
        with cleanup_signals():
            atomic_json(run_dir / "result.json", result)
    return result


def _remote_run(group, execution, statistics, run_dir, budget, index, warmup, attempt):
    options = copy.deepcopy(execution["ray_jobs"])
    runtime = options.setdefault("runtime_env", {})
    variables = {**runtime.get("env_vars", {}), **execution["env"], "PYTHONHASHSEED": str(execution["seed"])}
    if execution["offline"]:
        variables.update(
            {
                key: "1"
                for key in (
                    "HF_HUB_OFFLINE",
                    "HF_DATASETS_OFFLINE",
                    "TRANSFORMERS_OFFLINE",
                    "UV_OFFLINE",
                    "PIP_NO_INDEX",
                )
            }
        )
    runtime["env_vars"] = variables
    client = RayJobsClient(options, budget)
    submission = "dj-bench-" + run_dir.name
    token = uuid.uuid4().hex
    (run_dir / "shared_token").write_text(token, encoding="utf-8")
    payload = {
        "group": group,
        "execution": execution,
        "statistics": statistics,
        "run_dir": str(run_dir),
        "repeat_index": index,
        "warmup": warmup,
        "attempt": attempt,
        "token": token,
    }
    # payload 走共享目录文件而非命令行参数：大套件会超出 Linux 单参数 128KB 上限。
    atomic_json(run_dir / "worker_payload.json", payload)
    entrypoint = shlex.join(
        [
            options.get("python", "python"),
            "-m",
            "dj_benchmark",
            "worker",
            "--payload-file",
            str(run_dir / "worker_payload.json"),
        ]
    )
    remote = {"submission_id": submission, "address": options["address"], "state": "SUBMITTING", "stop": None}
    atomic_json(run_dir / "ray_job.json", remote)
    atomic_json(
        run_dir / "result.json",
        {
            "schema_version": "1.0",
            "run_id": run_dir.name,
            "group_id": group["group_id"],
            "name": group["name"],
            "parameters": group["parameters"],
            "level": group["level"],
            "is_warmup": warmup,
            "repeat_index": index,
            "attempt": attempt,
            "status": "preparing",
            "valid": False,
            "baseline_eligible": False,
            "cleanup_confirmed": False,
        },
    )
    started = time.monotonic()
    reserve = max(execution["cleanup_grace_s"], 2 * options.get("request_timeout_s", 3) + 1)
    limit = started + min(execution["timeout_s"], max(0, budget.remaining() - reserve))
    reason = None
    try:
        budget.check(reserve)
        client.submit(submission, entrypoint)
        while time.monotonic() < limit:
            state = client.status(submission)
            remote["state"] = state
            atomic_json(run_dir / "ray_job.json", remote)
            if state in ("SUCCEEDED", "FAILED", "STOPPED"):
                break
            time.sleep(min(0.25, max(0, limit - time.monotonic())))
        else:
            reason = "deadline" if budget.remaining() <= reserve else "timeout"
    except KeyboardInterrupt:
        reason = "interrupted"
    except DeadlineExceeded:
        reason = "deadline"
    except Exception as exc:
        reason = "failed"
        remote["error"] = str(exc)
    finally:
        # POST 响应丢失时也按预先持久化的 submission ID 停止，绝不盲目重新提交。
        if reason or remote["state"] not in ("SUCCEEDED", "FAILED", "STOPPED"):
            remote["stop"] = stop_ray_job(client, submission, reserve)
        if reason not in ("deadline", "interrupted") and budget.remaining() > reserve:
            with contextlib.suppress(Exception, DeadlineExceeded):
                (run_dir / "ray_job.log").write_text(client.logs(submission), encoding="utf-8")
        atomic_json(run_dir / "ray_job.json", remote)
    path = run_dir / "result.json"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
    else:
        result = {
            "schema_version": "1.0",
            "run_id": run_dir.name,
            "group_id": group["group_id"],
            "name": group["name"],
            "parameters": group["parameters"],
            "level": group["level"],
            "is_warmup": warmup,
            "repeat_index": index,
            "attempt": attempt,
            "status": "failed",
            "valid": False,
            "baseline_eligible": False,
            "invalid_reasons": ["远端未产生可读取的结果；检查共享目录、安装和作业日志"],
        }
    result["ray_job"] = remote
    if (
        group["recipe"]["executor_type"] == "ray"
        and reason not in ("deadline", "interrupted")
        and budget.remaining() > reserve
    ):
        try:
            process_identity = json.loads((run_dir / "process.json").read_text(encoding="utf-8"))
            if process_identity.get("command") != result.get("command"):
                raise ValueError("受测进程记录与结果命令不一致，拒绝关联 Ray 任务")
            result["ray_task_trace"] = client.task_trace(submission, process_identity, execution["cleanup_grace_s"])
            atomic_json(run_dir / "ray_task_trace.json", result["ray_task_trace"])
            result.setdefault("warnings", []).extend(result["ray_task_trace"]["reasons"])
            samples_path = run_dir / "ray_worker_samples.jsonl"
            samples = [
                json.loads(line)
                for line in (samples_path.read_text(encoding="utf-8").splitlines() if samples_path.exists() else [])
                if line.strip()
            ]
            # 以协调端的提交级追溯重新归属远端 driver 节点写入的采样。
            result["ray_worker_resources"] = summarize_ray_worker_resources(
                samples, result["ray_task_trace"], (result.get("ray_worker_resources") or {}).get("sampler")
            )
            atomic_json(run_dir / "ray_worker_resources.json", result["ray_worker_resources"])
            if result.get("status") == "success" and result.get("recipe"):
                _gates(result, group, statistics)
        except DeadlineExceeded:
            reason = "deadline"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result.setdefault("warnings", []).append(f"Ray 任务追溯不可用：{exc}")
    result["submission_wall_time_s"] = time.monotonic() - started
    result["backend"] = "ray_jobs"
    if reason or remote["state"] != "SUCCEEDED":
        result["status"] = reason or "failed"
        result["valid"] = result["baseline_eligible"] = False
    if remote["stop"]:
        result["cleanup_confirmed"] = remote["stop"]["confirmed"]
        if not remote["stop"]["confirmed"]:
            result.update(status="stop_unconfirmed", valid=False, baseline_eligible=False, cleanup_confirmed=False)
    if not result.get("valid"):
        result.setdefault("invalid_reasons", []).append("Ray 作业或远端结果未通过")
        result["baseline_exclusion_reasons"] = result["invalid_reasons"]
    atomic_json(path, result)
    return result


def run_worker(payload_file):
    try:
        payload = json.loads(Path(payload_file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"远端无法读取共享 payload 文件：{exc}") from exc
    run_dir = Path(payload["run_dir"])
    if (run_dir / "shared_token").read_text(encoding="utf-8") != payload["token"]:
        raise ConfigError("远端与协调端共享目录验证失败")
    execution = copy.deepcopy(payload["execution"])
    execution["backend"] = "local"
    # 入口进程所属的提交作业在本进程退出前不会进入终态，任务追溯由协调端在作业结束后完成。
    execution["ray_trace_by_coordinator"] = True
    # 远端使用自己的解释器，不复用协调端机器的绝对 Python 路径。
    if execution["command"][1:] == ["-m", "data_juicer.tools.process_data"]:
        execution["command"][0] = sys.executable
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    budget = Budget(execution["deadline"])
    try:
        with deadline_guard(budget, execution["cleanup_grace_s"]):
            result = run_once(
                payload["group"],
                execution,
                payload["statistics"],
                run_dir,
                budget,
                payload["repeat_index"],
                payload["warmup"],
                payload["attempt"],
            )
        return 0 if result.get("valid") else 1
    finally:
        signal.signal(signal.SIGTERM, previous)


@contextlib.contextmanager
def suite_lock(root):
    if os.name != "posix":
        raise ConfigError("Runner 锁仅支持 POSIX 平台")
    import fcntl

    with (root / ".runner.lock").open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConfigError("同一输出目录已有 Runner；禁止同时写入或恢复") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def suite_binding(suite, budget):
    identity = check_environment_identity(
        None, suite["execution"], budget, Path(suite["output_dir"]) / "identity_checks.jsonl", "suite_initial"
    )
    groups = {}
    for group in suite["groups"]:
        budget.check()
        manifest = prepare_manifest(group, budget)
        input_path = Path(manifest["path"]).resolve()
        if input_path.is_dir() and Path(suite["output_dir"]).is_relative_to(input_path):
            raise ConfigError("结果目录不能位于输入数据目录内")
        files = list(group["environment"].get("model_files", {}))
        evidence = {str(path): file_sha256(path, budget.check) for path in files}
        groups[group["group_id"]] = {
            "manifest": fingerprint(manifest),
            "evidence": evidence,
            "validation_identity": validation_identity(group["validation"], budget.check),
        }
    return {"environment": identity, "groups": groups}


class RunLimitExceeded(Exception):
    pass


def run_suite(suite, resume=False, budget=None):
    execution = {**suite["execution"], "_session_id": uuid.uuid4().hex}
    budget = budget or Budget(execution["deadline"])
    budget.check(execution["cleanup_grace_s"])
    root = Path(suite["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    old_term = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    exit_code = 0
    try:
        reserve = (
            max(execution["cleanup_grace_s"], 2 * execution["ray_jobs"].get("request_timeout_s", 3) + 1)
            if execution["backend"] == "ray_jobs"
            else execution["cleanup_grace_s"]
        )
        with suite_lock(root), deadline_guard(budget, reserve):
            if (root / "identity_drift.json").exists():
                raise ConfigError("旧套件已检测到源码或环境漂移，不能恢复；保留证据并使用新目录")
            suite_path = root / "suite.json"
            if suite_path.exists():
                previous = json.loads(suite_path.read_text(encoding="utf-8"))
                if not resume:
                    raise ConfigError("结果目录已存在；使用 --resume 或新的 output_dir，不会覆盖旧结果")
                if previous["suite_hash"] != suite["suite_hash"]:
                    raise ConfigError("恢复配置与原套件不同，请使用新结果目录")
            else:
                atomic_json(suite_path, suite)
            existing = []
            for path in (root / "runs").glob("*/result.json"):
                existing.append(json.loads(path.read_text(encoding="utf-8")))
            unresolved_remote = False
            for path in (root / "runs").glob("*/ray_job.json"):
                remote = json.loads(path.read_text(encoding="utf-8"))
                if remote.get("state") not in ("SUCCEEDED", "FAILED", "STOPPED") and not (remote.get("stop") or {}).get(
                    "confirmed"
                ):
                    unresolved_remote = True
            if unresolved_remote or any(
                r.get("status") in ("running", "preparing", "stop_unconfirmed") or r.get("cleanup_confirmed") is False
                for r in existing
            ):
                raise ConfigError("存在状态不明的旧运行；必须先确认远端和本机任务已停止，再使用新输出目录")
            binding = suite_binding(suite, budget)
            binding_path = root / "binding.json"
            if binding_path.exists():
                if json.loads(binding_path.read_text(encoding="utf-8")) != binding:
                    raise ConfigError("源码、输入、黄金结果、模型或环境已变化；不能恢复到同一结果目录")
            elif existing:
                raise ConfigError("旧结果缺少恢复身份校验，必须使用新目录")
            else:
                atomic_json(binding_path, binding)
            if any(r.get("status") == "identity_drift" for r in existing):
                raise ConfigError("旧套件已检测到源码或环境漂移，不能恢复；保留证据并使用新目录")
            identity_path = root / "identity_checks.jsonl"
            execution["_suite_environment"] = binding["environment"]
            check_environment_identity(binding["environment"], execution, budget, identity_path, "suite_start")
            worker_binding_path = root / "execution_environment_binding.json"
            execution["_worker_binding_path"] = str(worker_binding_path)
            if worker_binding_path.exists():
                try:
                    saved = json.loads(worker_binding_path.read_text(encoding="utf-8"))
                    if not isinstance(saved, dict) or not saved.get("source_sha256"):
                        raise ValueError("缺少有效源码身份")
                    execution["_worker_environment"] = saved
                except (OSError, ValueError) as exc:
                    raise SourceEnvironmentDrift(f"受测端身份锚点不可读：{exc}") from exc
            completed = {
                (r["group_id"], r["is_warmup"], r["repeat_index"])
                for r in existing
                if r.get("status") == "success" and r.get("valid")
            }
            run_count = len(existing)

            def execute(group, index, warmup=False, attempt=0):
                nonlocal run_count
                budget.check(execution["cleanup_grace_s"])
                if run_count >= execution["max_runs"]:
                    raise RunLimitExceeded
                check_environment_identity(
                    binding["environment"], execution, budget, identity_path, "coordinator_before_run"
                )
                run_count += 1
                run_dir = root / "runs" / f"{group['name']}-{uuid.uuid4().hex[:16]}"
                run_dir.mkdir(parents=True)
                print(
                    f"[{group['name']}] {'预热' if warmup else '正式'} {index + 1}，参数 {group['parameters']}",
                    flush=True,
                )
                if execution["backend"] == "ray_jobs":
                    result = _remote_run(group, execution, suite["statistics"], run_dir, budget, index, warmup, attempt)
                else:
                    result = run_once(group, execution, suite["statistics"], run_dir, budget, index, warmup, attempt)
                if result.get("status") in ("deadline", "interrupted", "stop_unconfirmed"):
                    return result
                try:
                    check_environment_identity(
                        binding["environment"], execution, budget, identity_path, "coordinator_after_run"
                    )
                    if result.get("status") == "identity_drift" or result.get("source_environment_unchanged") is False:
                        raise SourceEnvironmentDrift(result.get("error", "受测端身份漂移"))
                    worker_identity = result.get("execution_environment_identity")
                    if worker_identity is None and result.get("source_environment_unchanged") is True:
                        worker_identity = environment_identity(result["environment"])
                    if worker_identity is not None:
                        if execution.get("_worker_environment") is not None:
                            check_environment_identity(
                                execution["_worker_environment"],
                                execution,
                                budget,
                                identity_path,
                                "execution_environment_binding",
                                actual=result["environment"],
                            )
                        else:
                            try:
                                atomic_json(worker_binding_path, worker_identity)
                            except OSError as exc:
                                raise SourceEnvironmentDrift(f"协调端受测身份锚点写入失败：{exc}") from exc
                            execution["_worker_environment"] = worker_identity
                except SourceEnvironmentDrift as exc:
                    result.update(
                        status="identity_drift",
                        valid=False,
                        baseline_eligible=False,
                        source_environment_unchanged=False,
                        error=str(exc),
                    )
                    result.setdefault("invalid_reasons", []).append(str(exc))
                    result.setdefault("baseline_exclusion_reasons", []).append(str(exc))
                    atomic_json(run_dir / "result.json", result)
                    raise
                return result

            groups = list(suite["groups"])
            if execution["shuffle"]:
                random.Random(execution["seed"]).shuffle(groups)
            for group in groups:
                group_results = [r for r in existing if r["group_id"] == group["group_id"]]
                slots = [(True, i) for i in range(execution["warmups"])] + [
                    (False, i) for i in range(execution["repeats"])
                ]
                for warmup, index in slots:
                    if (group["group_id"], warmup, index) in completed:
                        continue
                    for attempt in range(execution["retries"] + 1):
                        result = execute(group, index, warmup, attempt)
                        group_results.append(result)
                        if result["status"] in ("deadline", "interrupted", "stop_unconfirmed"):
                            return 130 if result["status"] == "interrupted" else 124
                        if result.get("cleanup_confirmed") is False:
                            return 1
                        if result.get("valid"):
                            break
                    if not result.get("valid"):
                        exit_code = 1
                        if execution["fail_fast"]:
                            return exit_code
                if suite["statistics"]["rerun_high_cv"]:
                    from .report import distribution

                    unique = {r["repeat_index"]: r for r in group_results if r.get("valid") and not r["is_warmup"]}
                    times = [r.get("op_time_s") or r.get("wall_time_s") for r in unique.values()]
                    cv = distribution(times).get("cv")
                    if cv is not None and cv > suite["statistics"]["max_cv"]:
                        rerun_result = None
                        for index in range(execution["repeats"], 2 * execution["repeats"]):
                            if (group["group_id"], False, index) in completed:
                                continue
                            rerun_result = execute(group, index)
                            group_results.append(rerun_result)
                            if (
                                rerun_result["status"] in ("deadline", "interrupted", "stop_unconfirmed")
                                or rerun_result.get("cleanup_confirmed") is False
                            ):
                                return 124
                            if not rerun_result.get("valid"):
                                exit_code = 1
                        # 补采样后记录最终 CV 供审计；是否入基线仍由聚合层 CV 门统一裁决。
                        rerun = {r["repeat_index"]: r for r in group_results if r.get("valid") and not r["is_warmup"]}
                        final_cv = distribution(
                            [r.get("op_time_s") or r.get("wall_time_s") for r in rerun.values()]
                        ).get("cv")
                        if rerun_result is not None and final_cv is not None:
                            rerun_result.setdefault("warnings", []).append(
                                f"高 CV 触发补采样，最终 CV={final_cv:.4f}（{'仍超过' if final_cv > suite['statistics']['max_cv'] else '不超过'} max_cv={suite['statistics']['max_cv']}）"
                            )
                            atomic_json(
                                Path(suite["output_dir"]) / "runs" / rerun_result["run_id"] / "result.json",
                                rerun_result,
                            )
                target = execution.get("soak_duration_s", 0)
                if target:
                    from .report import stability_summary

                    index = max((r["repeat_index"] for r in group_results if not r["is_warmup"]), default=-1) + 1
                    while not stability_summary(group_results, target)["duration_achieved"]:
                        if any(
                            not r.get("valid") for r in group_results if r.get("session_id") == execution["_session_id"]
                        ):
                            exit_code = 1
                            break
                        result = execute(group, index)
                        group_results.append(result)
                        index += 1
                        if result["status"] in ("deadline", "interrupted", "stop_unconfirmed"):
                            return 130 if result["status"] == "interrupted" else 124
                        if not result.get("valid") or result.get("cleanup_confirmed") is False:
                            return 1
            return exit_code
    except SourceEnvironmentDrift as exc:
        atomic_json(
            root / "identity_drift.json",
            {
                "detected_at": time.time(),
                "error": str(exc),
                "evidence": str(root / "identity_checks.jsonl"),
                "scope": "suite_aborted_keep_original_evidence_no_resume_or_formal_aggregation",
            },
        )
        print(f"{exc}；停止本套件，不重试或继续混合身份。", flush=True)
        return 1
    except RunLimitExceeded:
        print("已达到 max_runs 上限；停止新增运行，未达到的持续时长仍判为未完成。", flush=True)
        return 1
    except DeadlineExceeded:
        return 124
    finally:
        signal.signal(signal.SIGTERM, old_term)
