"""受控子进程与 Ray Jobs 生命周期；不使用事件日志里的裸 PID 终止作业。"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import psutil

from .config import deadline_timestamp
from .resources import ResourceSampler


class DeadlineExceeded(BaseException):
    pass


TERMINAL_JOB_STATES = ("SUCCEEDED", "FAILED", "STOPPED")
NORMAL_WORKER_EXITS = ("INTENDED_USER_EXIT", "INTENDED_SYSTEM_EXIT")
# Ray Data 在首个作业中创建、跨作业常驻的 detached 系统 actor：(namespace, name)。
RAY_DATA_SYSTEM_ACTORS = {
    ("_dataset_stats_actor", "datasets_stats_actor"),
    ("AutoscalingRequester", "AutoscalingRequester"),
}


def ray_node_state(node):
    """Dashboard summary 把节点状态放在 raylet 下；兼容顶层字段。"""
    return node.get("state") or (node.get("raylet") or {}).get("state")


def _stage_summary(name, stage):
    """按任务开始/结束时间重叠求实测同时运行任务数；缺时间的任务只计入尝试数。"""
    events = sorted([(begin, 1) for begin, _ in stage["intervals"]] + [(end, -1) for _, end in stage["intervals"]])
    running = peak = 0
    for _, delta in events:
        running += delta
        peak = max(peak, running)
    intervals = stage["intervals"]
    return {
        "name": name,
        "task_attempts": stage["attempts"],
        "timed_attempts": len(intervals),
        "worker_count": len(stage["workers"]),
        "node_count": len(stage["nodes"]),
        "max_concurrent_tasks": peak if intervals else None,
        "busy_s": sum(end - begin for begin, end in intervals) / 1000 if intervals else None,
        "span_s": (max(e for _, e in intervals) - min(b for b, _ in intervals)) / 1000 if intervals else None,
        "required_resources": {
            key: {"min": low, "max": high} for key, (low, high) in stage["required_resources"].items()
        },
    }


def _local_addresses():
    addresses = {"127.0.0.1", "localhost"}
    with contextlib.suppress(OSError, psutil.Error):
        for entries in psutil.net_if_addrs().values():
            addresses.update(entry.address for entry in entries)
    return addresses


class RayWorkerSampler:
    """后台线程采样各节点 Ray worker 进程。

    本机节点（raylet socket 存在且节点地址属于本机）直接按 raylet 子进程以 psutil 高频采样；
    其他节点轮询 Dashboard 节点详情，分辨率受节点上报周期限制。
    """

    TOPOLOGY_REFRESH_S = 5
    DASHBOARD_MIN_INTERVAL_S = 1

    def __init__(self, client, path, interval):
        import threading

        self.client, self.path, self.interval = client, Path(path), max(0.2, interval)
        self.samples, self.errors, self.error_count, self.ticks = [], [], 0, 0
        self._reported, self._raylets, self._nodes = {}, {}, None
        self._nodes_at = self._dashboard_at = float("-inf")
        self.local_nodes, self.dashboard_nodes = set(), set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ray-worker-sampler", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self, timeout=5):
        self._stop.set()
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def meta(self):
        return {
            "ticks": self.ticks,
            "interval_s": self.interval,
            "samples": len(self.samples),
            "local_psutil_nodes": sorted(self.local_nodes),
            "dashboard_nodes": sorted(self.dashboard_nodes),
            "error_count": self.error_count,
            "errors": self.errors,
        }

    def _run(self):
        with self.path.open("a", encoding="utf-8") as stream:
            while not self._stop.is_set():
                try:
                    self._tick(stream)
                except DeadlineExceeded:
                    break
                except (OSError, ValueError, KeyError, TypeError, psutil.Error) as exc:
                    self.error_count += 1
                    if len(self.errors) < 20:
                        self.errors.append(f"{type(exc).__name__}: {exc}")
                self._stop.wait(self.interval)

    def _write(self, stream, sample):
        self.samples.append(sample)
        stream.write(json.dumps(sample) + "\n")

    def _raylet(self, node):
        """本机节点的 raylet 进程；worker 进程都是它的子进程。按 socket 路径精确匹配，非本机返回 None。"""
        raylet = node.get("raylet") or {}
        node_id, socket = raylet.get("nodeId"), raylet.get("rayletSocketName")
        if node_id in self._raylets:
            process = self._raylets[node_id]
            if process is None or process.is_running():
                return process
        process = None
        if socket and os.path.exists(socket) and raylet.get("nodeManagerAddress") in _local_addresses():
            flag = "--raylet_socket_name=" + socket
            for candidate in psutil.process_iter(["cmdline"]):
                if flag in (candidate.info.get("cmdline") or []):
                    process = candidate
                    break
        self._raylets[node_id] = process
        return process

    def _tick(self, stream):
        tick = self.ticks
        self.ticks += 1
        now = time.monotonic()
        if now - self._nodes_at >= self.TOPOLOGY_REFRESH_S or self._nodes is None:
            self._nodes = [
                node
                for node in self.client.topology()["nodes"]
                if ray_node_state(node) == "ALIVE" and (node.get("raylet") or {}).get("nodeId")
            ]
            self._nodes_at = now
        poll_dashboard = now - self._dashboard_at >= self.DASHBOARD_MIN_INTERVAL_S
        if poll_dashboard:
            self._dashboard_at = now
        for node in self._nodes:
            if self._stop.is_set():
                break
            node_id = node["raylet"]["nodeId"]
            raylet = self._raylet(node)
            if raylet is not None:
                self.local_nodes.add(node_id)
                self._sample_local(stream, tick, node_id, raylet)
            elif poll_dashboard:
                self.dashboard_nodes.add(node_id)
                self._sample_dashboard(stream, tick, node_id)
        stream.flush()

    def _sample_local(self, stream, tick, node_id, raylet):
        moment = time.time()
        try:
            children = raylet.children(recursive=True)
        except psutil.NoSuchProcess:
            self._raylets.pop(node_id, None)
            return
        for process in children:
            try:
                with process.oneshot():
                    cpu = process.cpu_times()
                    sample = {
                        "tick": tick,
                        "source": "local_psutil",
                        "reported_at": moment,
                        "node_id": node_id,
                        "pid": process.pid,
                        "create_time": process.create_time(),
                        "worker_id": None,
                        "rss_bytes": process.memory_info().rss,
                        "cpu_time_s": cpu.user + cpu.system,
                    }
            except psutil.Error:
                continue
            self._write(stream, sample)

    def _sample_dashboard(self, stream, tick, node_id):
        raw = self.client.request("GET", "/nodes/" + urllib.parse.quote(node_id, safe=""), absolute_path=True)
        detail = (raw.get("data") or {}).get("detail") or {}
        reported = detail.get("now")
        # 节点上报未更新时是同一份快照，不重复计入。
        if not isinstance(reported, (int, float)) or self._reported.get(node_id) == reported:
            return
        self._reported[node_id] = reported
        for process in detail.get("workers") or []:
            cpu = process.get("cpuTimes") or {}
            # 刚启动或正在执行的 worker 可能尚无 coreWorkerStats；仍按 (节点, PID, 时间窗) 归属。
            core = (process.get("coreWorkerStats") or [{}])[0]
            self._write(
                stream,
                {
                    "tick": tick,
                    "source": "dashboard",
                    "reported_at": reported,
                    "node_id": node_id,
                    "pid": process.get("pid"),
                    "create_time": process.get("createTime"),
                    "worker_id": core.get("workerId"),
                    "job_id": core.get("jobId"),
                    "rss_bytes": (process.get("memoryInfo") or {}).get("rss"),
                    "cpu_time_s": cpu.get("user", 0) + cpu.get("system", 0) if cpu else None,
                    "cpu_percent": process.get("cpuPercent"),
                    "gpu_memory_bytes": process.get("gpuMemoryUsage"),
                },
            )


RAY_RESOURCE_COVERAGE_MIN = 0.95
# psutil 在 Linux 上由开机时间推算进程创建时间，可能比真实值略早。
CREATE_TIME_TOLERANCE_MS = 100


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _epoch_ms(value):
    """State API 用 0 或 uint64 最大值表示缺失时间；只接受合理的毫秒级时间戳。"""
    return value if _number(value) and 0 < value < 10**14 else None


def summarize_ray_worker_resources(samples, trace, meta=None):
    """只统计任务追溯确认的执行 worker 的采样；CPU 时间为首末采样差的下界。

    采样按 (节点, PID) 且采样时刻落在该 worker 的启动—退出时间窗内归属；起点取自 raylet 发起启动的时间时，
    另要求进程创建时间不早于该时刻，排除启动前仍占用同一 PID 的旧进程。缺少可靠时间窗的 worker 不归属任何采样。
    RSS 与 CPU 时间分别按任务忙时加权计算覆盖率，两者都达到门槛才算完整。
    """
    from collections import defaultdict

    job_end = _epoch_ms((trace.get("job_window_ms") or [None, None])[1])
    execution, windows = {}, {}
    for w in trace.get("workers") or []:
        if w.get("role") != "execution" or not w.get("worker_id"):
            continue
        execution[w["worker_id"]] = w
        life = w.get("lifecycle") or {}
        launch = _epoch_ms(life.get("worker_launch_time_ms")) or _epoch_ms(life.get("worker_launched_time_ms"))
        begin = launch or _epoch_ms(life.get("start_time_ms"))
        finish = _epoch_ms(life.get("end_time_ms")) or job_end
        if begin and finish and begin <= finish and w.get("lifecycle_verified") is not False:
            windows.setdefault((w["node_id"], w["pid"]), []).append((begin, finish, launch, w))

    def owner(sample, moment):
        created = sample.get("create_time")
        for begin, finish, launch, w in windows.get((sample.get("node_id"), sample.get("pid")), []):
            if not begin <= moment <= finish:
                continue
            if launch and _number(created) and created * 1000 < launch - CREATE_TIME_TOLERANCE_MS:
                continue
            return w
        return None

    workers, ticks = {}, defaultdict(float)
    for sample in samples:
        moment = sample.get("reported_at")
        if not _number(moment):
            continue
        worker = owner(sample, moment * 1000)
        if not worker or sample.get("worker_id") not in (None, worker["worker_id"]):
            continue
        item = workers.setdefault(
            worker["worker_id"],
            {"worker_id": worker["worker_id"], "node_id": worker["node_id"], "pid": worker["pid"], "samples": 0},
        )
        item["samples"] += 1
        rss, cpu = sample.get("rss_bytes"), sample.get("cpu_time_s")
        if _number(rss) and rss > 0:
            item["peak_rss_bytes"] = max(item.get("peak_rss_bytes", 0), rss)
            ticks[(sample.get("source"), sample.get("tick"))] += rss
        if _number(cpu) and cpu >= 0:
            item.setdefault("first_cpu_time_s", cpu)
            item["last_cpu_time_s"] = cpu
        if _number(sample.get("cpu_percent")):
            item["max_cpu_percent"] = max(item.get("max_cpu_percent", 0), sample["cpu_percent"])
    cpu = [w["last_cpu_time_s"] - w["first_cpu_time_s"] for w in workers.values() if "last_cpu_time_s" in w]
    peaks = [w["peak_rss_bytes"] for w in workers.values() if "peak_rss_bytes" in w]
    busy_total = sum(w.get("busy_ms") or 0 for w in execution.values())

    def coverage(metric):
        covered = [k for k, item in workers.items() if metric in item]
        if busy_total > 0:
            return sum(execution[k].get("busy_ms") or 0 for k in covered) / busy_total
        # 没有有效正忙时分母时，worker 数量覆盖率不能冒充忙时覆盖率。
        return None

    rss_coverage, cpu_coverage = coverage("peak_rss_bytes"), coverage("last_cpu_time_s")
    measured = {k for k, item in workers.items() if "peak_rss_bytes" in item and "last_cpu_time_s" in item}
    trace_complete = all(
        trace.get(key) is True for key in ("identity_verified", "api_snapshot_complete", "lifetime_complete")
    )
    observed_coverage = min(rss_coverage, cpu_coverage) if busy_total > 0 else None
    return {
        "execution_worker_count": len(execution) if trace_complete else None,
        "known_execution_worker_count": len(execution),
        "sampled_worker_count": len(measured),
        "busy_coverage": observed_coverage if trace_complete else None,
        "rss_busy_coverage": rss_coverage if trace_complete else None,
        "cpu_busy_coverage": cpu_coverage if trace_complete else None,
        "observed_busy_coverage": observed_coverage,
        "observed_rss_busy_coverage": rss_coverage,
        "observed_cpu_busy_coverage": cpu_coverage,
        "trace_complete": trace_complete,
        "coverage_scope": "all_execution_workers" if trace_complete else "known_timed_attempts_only_not_whole_job",
        "coverage_threshold": RAY_RESOURCE_COVERAGE_MIN,
        "complete": trace_complete and observed_coverage is not None and observed_coverage >= RAY_RESOURCE_COVERAGE_MIN,
        "unsampled_workers": [
            {"worker_id": k, "pid": w["pid"], "node_id": w["node_id"], "busy_ms": w.get("busy_ms")}
            for k, w in execution.items()
            if k not in measured
        ],
        "worker_peak_rss_bytes_max": max(peaks) if peaks else None,
        "workers_rss_sum_peak_bytes": max(ticks.values()) if ticks else None,
        "cpu_time_lower_bound_s": sum(cpu) if cpu else None,
        "workers": sorted(workers.values(), key=lambda w: (w["node_id"], w["pid"])),
        "sampler": meta or {},
        "scope": (
            "local_raylet_children_psutil_or_dashboard_node_snapshots; execution_workers_only; "
            "attributed_by_node_pid_within_worker_lifetime; coverage_weighted_by_task_busy_time; "
            "cpu_time_lower_bound_between_first_and_last_sample; rss_sum_may_double_count_shared_pages"
        ),
    }


class Budget:
    def __init__(self, deadline=None):
        absolute = deadline_timestamp(deadline)
        self.end = time.monotonic() + max(0, absolute - time.time()) if absolute is not None else float("inf")

    def remaining(self):
        return max(0.0, self.end - time.monotonic())

    def check(self, reserve=0):
        if self.remaining() <= reserve:
            raise DeadlineExceeded("已到截止时间或清理预留时间，不再启动工作")


@contextlib.contextmanager
def deadline_guard(budget, reserve=0):
    """POSIX 主线程定时信号覆盖扫描、模型探针和报告等非子进程阶段。"""
    import math
    import threading

    budget.check(reserve)
    enabled = (
        hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
        and math.isfinite(budget.end)
    )
    previous, timer = None, None
    started = time.monotonic()
    if enabled:
        previous = signal.getsignal(signal.SIGALRM)

        def expire(signum, frame):
            raise DeadlineExceeded("硬截止预留已到，停止处理并清理")

        signal.signal(signal.SIGALRM, expire)
        timer = signal.getitimer(signal.ITIMER_REAL)
        delay = max(0.001, budget.remaining() - reserve)
        if timer[0] > 0:
            delay = min(delay, timer[0])
        signal.setitimer(signal.ITIMER_REAL, delay)
    try:
        yield
    finally:
        if enabled:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            if timer[0] > 0:
                signal.setitimer(signal.ITIMER_REAL, max(0.001, timer[0] - (time.monotonic() - started)), timer[1])


@contextlib.contextmanager
def cleanup_signals():
    """只在有期限的清理区间忽略重复信号，防止留下仍在运行的任务。"""
    import threading

    previous = {}
    try:
        if threading.current_thread() is threading.main_thread():
            signals = [signal.SIGINT, signal.SIGTERM]
            if hasattr(signal, "SIGALRM"):
                signals.insert(0, signal.SIGALRM)
            for sig in signals:
                previous[sig] = signal.getsignal(sig)
                signal.signal(sig, signal.SIG_IGN)
        yield
    finally:
        for sig, handler in reversed(list(previous.items())):
            signal.signal(sig, handler)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def cleanup_run_directories(run_dir, temp_dir, token, policy, check=lambda: None):
    """只删除带本轮随机归属标记的目录；不跟随符号链接，不删除结果或日志。"""
    import shutil

    run_dir, temp_dir = Path(run_dir).resolve(), Path(temp_dir)
    result = {
        "policy": policy,
        "deleted": [],
        "bytes_removed": 0,
        "errors": [],
        "scope": "owned_scratch_directories; outputs_and_logs_retained; byte_count_is_logical_not_allocated",
    }
    if policy == "none":
        return result
    if policy not in ("scratch", "scratch_and_artifacts"):
        raise ValueError("未知清理策略")
    if not shutil.rmtree.avoids_symlink_attacks:
        result["errors"].append("当前平台不支持抗符号链接攻击的目录删除，保留全部目录")
        return result
    candidates = [run_dir / "cache", temp_dir]
    if policy == "scratch_and_artifacts":
        candidates.append(run_dir / "artifacts")
    validated = []
    for path in candidates:
        check()
        marker = path / ".benchmark-owner"
        try:
            if path.is_symlink() or marker.is_symlink() or path.resolve() != path:
                raise ValueError("目录或归属标记是符号链接")
            owner = json.loads(marker.read_text(encoding="utf-8"))
            if owner != {"run_id": run_dir.name, "token": token, "path": str(path)}:
                raise ValueError("目录归属标记不匹配")
            size = 0
            for parent, dirs, files in os.walk(path, followlinks=False):
                check()
                for name in files:
                    check()
                    size += (Path(parent) / name).lstat().st_size
            validated.append((path, size))
        except (OSError, ValueError) as exc:
            result["errors"].append(f"拒绝清理 {path.name}：{exc}")
    # 所有候选路径先验证，任何一处异常都不开始删除。
    if result["errors"]:
        return result
    for path, size in validated:
        check()
        try:
            shutil.rmtree(path)
            result["deleted"].append(str(path))
            result["bytes_removed"] += size
        except OSError as exc:
            result["errors"].append(f"清理 {path.name} 失败：{exc}")
    link = run_dir / "tmp"
    if temp_dir != link and link.is_symlink() and link.resolve() == temp_dir and not temp_dir.exists():
        check()
        link.unlink()
    return result


def _live(process):
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def stop_owned_process(process, known, grace, budget):
    """进程组处理未采样子进程；创建时间约束处理另建会话的已采样后代。"""
    children = list(known.values())
    try:
        children.extend(psutil.Process(process.pid).children(recursive=True))
    except psutil.Error:
        pass

    def send(sig):
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, sig)
        elif process.poll() is None:
            process.terminate() if sig == signal.SIGTERM else process.kill()
        for child in children:
            try:
                if child.is_running():
                    child.send_signal(sig)
            except psutil.Error:
                pass

    send(signal.SIGTERM)
    until = time.monotonic() + min(grace, max(0, budget.remaining() - 0.05))
    while time.monotonic() < until:
        process.poll()
        if process.poll() is not None and not any(_live(child) for child in children):
            break
        time.sleep(min(0.02, max(0, until - time.monotonic())))
    send(signal.SIGKILL if os.name == "posix" else signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=min(0.2, budget.remaining()))

    def group_alive():
        if os.name != "posix":
            return False
        for candidate in psutil.process_iter():
            try:
                if os.getpgid(candidate.pid) == process.pid and _live(candidate):
                    return True
            except (OSError, psutil.Error):
                continue
        return False

    settle = time.monotonic() + min(0.2, budget.remaining())
    while time.monotonic() < settle and (any(_live(child) for child in children) or group_alive()):
        time.sleep(min(0.01, max(0, settle - time.monotonic())))
    return process.poll() is not None and not any(_live(child) for child in children) and not group_alive()


def run_command(command, run_dir, execution, budget, env=None, log_name="console.log", sample=True, inject=None):
    run_dir = Path(run_dir)
    grace = execution["cleanup_grace_s"]
    budget.check(grace)
    started = time.monotonic()
    limit = started + min(execution["timeout_s"], max(0, budget.remaining() - grace))
    status, code, process, sampler, cleanup = "failed", None, None, None, True
    error, injected_at = None, None
    try:
        with (run_dir / log_name).open("wb") as output:
            process = subprocess.Popen(
                command,
                stdout=output,
                stderr=subprocess.STDOUT,
                cwd=execution["cwd"],
                env=env,
                start_new_session=os.name == "posix",
            )
            atomic_json(run_dir / "process.json", {"pid": process.pid, "started_at": time.time(), "command": command})
            sampler = ResourceSampler(process.pid, run_dir / "resources.jsonl", execution["gpu"]) if sample else None
            next_sample = started
            while process.poll() is None:
                now = time.monotonic()
                if now >= limit:
                    status = "deadline" if budget.remaining() <= grace else "timeout"
                    break
                if sampler and now >= next_sample:
                    sampler.sample(min(budget.remaining(), limit - now))
                    next_sample = time.monotonic() + execution["sample_interval_s"]
                if inject and injected_at is None and now - started >= inject["after_s"]:
                    # 发给整个进程组，等同于终端 Ctrl-C 或节点侧信号；仅在进程仍存活时记为已注入。
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        if process.poll() is None:
                            os.killpg(process.pid, getattr(signal, inject["signal"]))
                            injected_at = time.monotonic() - started
                time.sleep(min(0.05, max(0, limit - time.monotonic())))
            else:
                code = process.returncode
                status = "success" if code == 0 else "failed"
    except KeyboardInterrupt:
        status = "interrupted"
    except DeadlineExceeded:
        status = "deadline"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        measured_wall = time.monotonic() - started
        if process is not None:
            known = sampler.processes if sampler else {}
            # 成功退出仍收回遗留的同组进程，避免影响下一组测量。
            # 定时信号可能恰在进入清理上下文之前到达；清理必须重试，不能从 finally 逃逸。
            while True:
                try:
                    with cleanup_signals():
                        cleanup = stop_owned_process(process, known, grace, budget)
                    break
                except (KeyboardInterrupt, DeadlineExceeded) as exc:
                    status = "deadline" if isinstance(exc, DeadlineExceeded) else "interrupted"
            code = process.poll()
    return {
        "status": status,
        "returncode": code,
        "wall_time_s": measured_wall,
        "cleanup_confirmed": cleanup,
        "cleanup_scope": "local_process_group_and_observed_descendants",
        "error": error,
        "resources": sampler.summary() if sampler else None,
        **({"fault_injected_at_s": injected_at} if inject else {}),
    }


class RayJobsClient:
    def __init__(self, options, budget):
        self.options = options
        self.budget = budget
        self.address = options["address"].rstrip("/")

    def request(self, method, path, payload=None, absolute_path=False):
        self.budget.check()
        headers = {"Content-Type": "application/json"}
        for name, variable in self.options.get("headers_env", {}).items():
            if variable not in os.environ:
                raise ValueError(f"Ray HTTP 认证环境变量未设置：{variable}")
            headers[name] = os.environ[variable]
        body = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.address + (path if absolute_path else "/api/jobs/" + path), data=body, headers=headers, method=method
        )
        timeout = min(self.options.get("request_timeout_s", 3), self.budget.remaining())
        with urllib.request.urlopen(request, timeout=max(0.001, timeout)) as response:
            return json.load(response)

    def submit(self, submission_id, entrypoint):
        payload = {
            "submission_id": submission_id,
            "entrypoint": entrypoint,
            "runtime_env": self.options.get("runtime_env", {}),
        }
        for key in ("entrypoint_num_cpus", "entrypoint_num_gpus", "entrypoint_resources"):
            if key in self.options:
                payload[key] = self.options[key]
        return self.request("POST", "", payload)

    def details(self, submission_id):
        return self.request("GET", urllib.parse.quote(submission_id, safe=""))

    def status(self, submission_id):
        return self.details(submission_id)["status"]

    def logs(self, submission_id):
        return self.request("GET", urllib.parse.quote(submission_id, safe="") + "/logs").get("logs", "")

    def stop(self, submission_id):
        return self.request("POST", urllib.parse.quote(submission_id, safe="") + "/stop", {})

    def driver_job(self, process_identity):
        """本机后端：按受测进程 PID 找到它调用 ray.init 时注册的 driver 作业。"""
        jobs = self.request("GET", "/api/jobs/", absolute_path=True)
        if not isinstance(jobs, list):
            raise ValueError("Ray Jobs 列表格式错误")
        pid, started = str(process_identity.get("pid")), process_identity.get("started_at")
        if not isinstance(started, (int, float)):
            raise ValueError("受测进程缺少启动时间")

        def covers(job):
            begin, end = job.get("start_time"), job.get("end_time")
            if not isinstance(begin, (int, float)):
                return False
            # 普通 driver 在 ray.init 时注册；Ray Jobs 提交先于入口进程启动。PID 可能复用，必须校验时间。
            if job.get("type") == "SUBMISSION":
                return begin <= started * 1000 and (not end or end >= started * 1000)
            return begin >= started * 1000

        local = _local_addresses()
        matches = [
            job
            for job in jobs
            if isinstance(job, dict) and str((job.get("driver_info") or {}).get("pid")) == pid
            # PID 只在单机内唯一；本机受测进程的 driver 必须在本机地址上。
            and (job.get("driver_info") or {}).get("node_ip_address") in local and covers(job)
        ]
        if len(matches) != 1:
            raise ValueError(f"按受测进程 PID 找到 {len(matches)} 个 Ray driver 作业")
        return matches[0]

    def state(self, resource, key, value, **extra):
        query = {
            "filter_keys": key,
            "filter_predicates": "=",
            "filter_values": value,
            "detail": "true",
            **extra,
            "limit": 10000,
            "timeout": max(1, int(self.options.get("request_timeout_s", 3))),
        }
        raw = self.request("GET", f"/api/v0/{resource}?" + urllib.parse.urlencode(query), absolute_path=True)
        if raw.get("result") is not True or not isinstance(raw.get("data", {}).get("result"), dict):
            raise ValueError(f"Ray State API 未返回有效 {resource} 响应")
        return raw["data"]["result"]

    def task_trace(self, submission_id, process_identity, settle_s=0):
        """在有界收敛窗口内重读任务/生命周期；保留首末原始快照和每次缺口，绝不补造字段。"""
        from .config import fingerprint

        until = time.monotonic() + min(settle_s, self.budget.remaining())
        observations, snapshots = [], []
        polls, trace = 0, None
        while True:
            self.budget.check()
            polls += 1
            try:
                trace = self._task_trace_snapshot(submission_id, process_identity)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                error = f"任务追溯重读失败：{type(exc).__name__}: {exc}"
                observations.append({"captured_at": time.time(), "query_error": error})
                if trace is not None:
                    trace["api_snapshot_complete"] = trace["lifetime_complete"] = False
                    trace["execution_worker_count"] = None
                    trace["reasons"] = list(dict.fromkeys([*trace["reasons"], error]))
                    for stage in trace["stages"]:
                        stage["snapshot_complete"] = False
                elif time.monotonic() >= until:
                    raise
            else:
                snapshot = {
                    "captured_at": trace["captured_at"],
                    "api_metadata": trace.get("api_metadata"),
                    "tasks": trace["tasks"],
                    "tasks_sha256": fingerprint(trace["tasks"]),
                }
                if len(snapshots) < 2:
                    snapshots.append(snapshot)
                else:
                    snapshots[-1] = snapshot
                observations.append(
                    {
                        "captured_at": trace["captured_at"],
                        "tasks_sha256": snapshot["tasks_sha256"],
                        "api_metadata": trace.get("api_metadata"),
                        "task_diagnostics": trace.get("task_diagnostics", []),
                        "identity_verified": trace["identity_verified"],
                        "api_snapshot_complete": trace["api_snapshot_complete"],
                        "lifetime_complete": trace["lifetime_complete"],
                        "reasons": list(trace["reasons"]),
                    }
                )
            observations = observations[-100:]
            if (trace and trace["api_snapshot_complete"] and trace["lifetime_complete"]) or time.monotonic() >= until:
                break
            time.sleep(min(0.25, max(0, until - time.monotonic())))
        trace.update(
            task_api_observations=observations,
            task_api_snapshots=snapshots,
            task_api_poll_count=polls,
            observations_truncated=polls > len(observations),
            settle_exhausted=not (trace["api_snapshot_complete"] and trace["lifetime_complete"]),
            task_api_evidence_scope="first_and_last_full_snapshots; last_100_poll_diagnostics; no_field_inference",
        )
        return trace

    def _task_trace_snapshot(self, submission_id, process_identity, settle_s=0):
        """单次快照；未知总数保持未知，只检查可靠关联的已知 worker。"""
        until = time.monotonic() + min(settle_s, self.budget.remaining())
        while True:
            details = self.details(submission_id) if submission_id else self.driver_job(process_identity)
            if details.get("status") in TERMINAL_JOB_STATES or time.monotonic() >= until:
                break
            time.sleep(min(0.25, max(0, until - time.monotonic())))
        driver = details.get("driver_info") or {}
        job_id = details.get("job_id")
        reasons = []
        if submission_id and (details.get("type") != "SUBMISSION" or details.get("submission_id") != submission_id):
            reasons.append("提交身份与 Ray 内部 job_id 未可靠关联")
        if not job_id or driver.get("id") != job_id:
            reasons.append("Ray 作业 job_id 与 driver 记录不一致")
        # 普通 driver 作业不带 driver_node_id，只有 Ray Jobs 提交会记录。
        if (
            not process_identity.get("pid")
            or str(driver.get("pid")) != str(process_identity.get("pid"))
            or not driver.get("node_ip_address")
            or (details.get("type") == "SUBMISSION" and not details.get("driver_node_id"))
        ):
            reasons.append("Jobs 最后一个 driver 与受测进程 PID/节点未可靠关联")
        if details.get("status") not in TERMINAL_JOB_STATES:
            reasons.append("作业尚未进入终态")
        start, end, process_start = (
            details.get("start_time"),
            details.get("end_time"),
            process_identity.get("started_at"),
        )
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (start, end, process_start)):
            reasons.append("缺少作业与受测进程时间范围")
        elif details.get("type") == "SUBMISSION" and not start <= process_start * 1000 <= end:
            reasons.append("受测进程开始时间不在作业时间范围内")
        elif details.get("type") != "SUBMISSION" and not process_start * 1000 <= start <= end:
            reasons.append("driver 作业时间范围早于受测进程启动")
        trace = {
            "captured_at": time.time(),
            "submission_id": submission_id,
            "job_id": job_id,
            "job_type": details.get("type"),
            "job_window_ms": [start, end],
            "driver": driver,
            "driver_node_id": details.get("driver_node_id"),
            "identity_verified": not reasons,
            "api_snapshot_complete": False,
            "lifetime_complete": False,
            "observed_worker_count": None,
            "observed_node_count": None,
            "tasks": [],
            "workers": [],
            "stages": [],
            "actors": {},
            "reasons": reasons,
            "scope": (
                "terminal_job_state_snapshot; execution_worker_exit_from_state_api; "
                "stage_concurrency_from_task_start_end_overlap; detached_ray_data_system_actors_shared_across_jobs"
            ),
        }
        if reasons:
            return trace
        response = self.state("tasks", "job_id", job_id, exclude_driver="false")
        trace["api_metadata"] = {
            key: response.get(key)
            for key in ("total", "num_after_truncation", "num_filtered", "partial_failure_warning", "warnings")
        }
        tasks = response.get("result")
        if not isinstance(tasks, list) or not all(isinstance(task, dict) for task in tasks):
            raise ValueError("Ray State API 任务列表格式错误")
        trace["tasks"] = tasks
        counts = [response.get(key) for key in ("total", "num_after_truncation", "num_filtered")]
        if not all(isinstance(count, int) and not isinstance(count, bool) and count >= 0 for count in counts):
            reasons.append("State API 缺少完整性计数")
        else:
            total, retained, filtered = counts
            if total != retained:
                reasons.append("State API 数据源截断或计数异常")
            if filtered != len(tasks) or filtered > retained:
                reasons.append("State API 返回限制截断或计数异常")
        if response.get("partial_failure_warning") or response.get("warnings"):
            reasons.append("State API 存在部分失败或服务端警告")
        workers, attempts, actor_ids, stages = {}, set(), set(), {}
        foreign, incomplete, timing_incomplete, nonterminal = False, False, False, False
        diagnostics = []

        def diagnostic(task, fields, reason):
            diagnostics.append(
                {
                    "task_id": task.get("task_id"),
                    "attempt_number": task.get("attempt_number"),
                    "name": task.get("name"),
                    "fields": fields,
                    "reason": reason,
                }
            )

        # 先检查所有原始记录的 worker 身份；重复或缺其他字段的记录也不能隐藏 PID/节点冲突。
        worker_identities = {}
        for task in tasks:
            if task.get("job_id") == job_id and task.get("type") != "DRIVER_TASK":
                if all(task.get(key) for key in ("worker_id", "node_id", "worker_pid")):
                    worker_identities.setdefault(task["worker_id"], set()).add((task["node_id"], task["worker_pid"]))
        for task in tasks:
            if task.get("job_id") != job_id:
                foreign = True
                continue
            task_id, attempt = task.get("task_id"), task.get("attempt_number")
            if not task_id or not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
                incomplete = True
                diagnostic(task, ["task_id", "attempt_number"], "任务身份或重试编号无效")
                continue
            identity = (task_id, attempt)
            if identity in attempts:
                incomplete = True
                diagnostic(task, ["task_id", "attempt_number"], "重复任务尝试；未重复计入并发/忙时")
                continue
            attempts.add(identity)
            if task.get("type") == "DRIVER_TASK":
                continue
            if task.get("state") not in ("FINISHED", "FAILED"):
                nonterminal = True
            if task.get("actor_id"):
                actor_ids.add(task["actor_id"])
            missing = [key for key in ("worker_id", "node_id", "worker_pid", "parent_task_id") if not task.get(key)]
            if missing:
                incomplete = True
                diagnostic(task, missing, "执行身份字段缺失")
                missing_times = [key for key in ("start_time_ms", "end_time_ms") if not _epoch_ms(task.get(key))]
                if missing_times:
                    timing_incomplete = True
                    diagnostic(task, missing_times, "身份字段缺失的任务同时缺少有效起止时间")
                continue
            identity = (task["node_id"], task["worker_id"])
            worker = workers.setdefault(
                identity,
                {
                    "node_id": identity[0],
                    "worker_id": identity[1],
                    "pid": task["worker_pid"],
                    "task_attempts": 0,
                    "busy_ms": 0,
                    "identity_conflicted": len(worker_identities.get(identity[1], ())) > 1,
                },
            )
            if worker["pid"] != task["worker_pid"]:
                incomplete = True
                worker["identity_conflicted"] = True
                diagnostic(task, ["worker_pid"], "同一 worker_id 的 PID 冲突；禁止资源归属")
                continue
            worker["task_attempts"] += 1
            if task.get("actor_id"):
                actor_ids.add(task["actor_id"])
            stage = stages.setdefault(
                task.get("name") or task.get("func_or_class_name"),
                {"intervals": [], "workers": set(), "nodes": set(), "required_resources": {}, "attempts": 0},
            )
            stage["attempts"] += 1
            stage["workers"].add(identity)
            stage["nodes"].add(identity[0])
            # Ray Data 按块大小给每个任务申请不同 memory；按资源键汇总取值范围，避免逐任务罗列。
            for key, amount in (task.get("required_resources") or {}).items():
                if _number(amount):
                    low, high = stage["required_resources"].get(key, (amount, amount))
                    stage["required_resources"][key] = (min(low, amount), max(high, amount))
            begin, finish = _epoch_ms(task.get("start_time_ms")), _epoch_ms(task.get("end_time_ms"))
            if not (begin and finish and finish >= begin):
                # 缺少起止时间无法求并发与忙时，不能当作零忙时放行。
                timing_incomplete = True
                diagnostic(task, ["start_time_ms", "end_time_ms"], "任务时间缺失、哨兵值或时间范围倒置")
                continue
            stage["intervals"].append((begin, finish))
            worker["busy_ms"] += finish - begin
        if foreign:
            reasons.append("任务响应混入其他 job_id；未计入 worker 数")
        if incomplete:
            reasons.append("任务身份、重试编号或 worker/父任务字段缺失或冲突")
        if timing_incomplete:
            reasons.append("任务起止时间缺失或异常，无法完整计算并发与忙时")
        if nonterminal:
            reasons.append("终态作业仍含未终态任务，可能存在事件延迟或遗留任务")
        if not workers:
            reasons.append("未观察到可归属的执行 worker")
        trace.update(
            workers=list(workers.values()),
            observed_worker_count=len(workers) if workers else None,
            observed_node_count=len({node for node, _ in workers}) if workers else None,
            task_attempt_count=len(attempts),
            stages=[_stage_summary(name, stage) for name, stage in stages.items()],
            api_snapshot_complete=not reasons,
        )
        trace["task_diagnostics"] = diagnostics
        for task in tasks:
            worker = workers.get((task.get("node_id"), task.get("worker_id")))
            if task.get("job_id") == job_id and worker and task.get("actor_id"):
                ids = worker.setdefault("actor_ids", [])
                if task["actor_id"] not in ids:
                    ids.append(task["actor_id"])
        try:
            lifecycle = self.worker_lifecycle(trace["workers"], actor_ids, settle_s)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            lifecycle = {"actors": {}, "reasons": [f"已知 worker 生命周期查询失败：{exc}"]}
        trace["actors"] = lifecycle["actors"]
        known = sum(w.get("role") == "execution" for w in trace["workers"])
        trace["known_execution_worker_count"] = known
        trace["execution_worker_count"] = known if trace["api_snapshot_complete"] and not lifecycle["reasons"] else None
        trace["lifetime_reasons"] = lifecycle["reasons"]
        trace["known_workers_lifetime_complete"] = not lifecycle["reasons"] and known > 0
        trace["lifetime_complete"] = trace["api_snapshot_complete"] and trace["known_workers_lifetime_complete"]
        for stage in trace["stages"]:
            stage["snapshot_complete"] = trace["api_snapshot_complete"]
            stage["scope"] = "known_valid_timed_attempts; concurrency_lower_bound_when_snapshot_incomplete"
        reasons.extend(lifecycle["reasons"])
        return trace

    def worker_lifecycle(self, workers, actor_ids, settle_s=0):
        """执行 worker 必须在作业结束后退出；Ray Data 的 detached 系统 actor 跨作业常驻，单独标注。"""
        reasons, actors, persistent = [], {}, {}
        for actor_id in sorted(actor_ids):
            rows = self.state("actors", "actor_id", actor_id).get("result") or []
            if len(rows) != 1:
                reasons.append(f"actor {actor_id} 记录缺失或重复")
                continue
            row = rows[0]
            actors[actor_id] = {
                k: row.get(k) for k in ("class_name", "name", "ray_namespace", "is_detached", "state", "pid", "node_id")
            }
            if row.get("is_detached"):
                system = (row.get("ray_namespace"), row.get("name")) in RAY_DATA_SYSTEM_ACTORS
                actors[actor_id]["ray_data_system_actor"] = system
                persistent[(row.get("node_id"), row.get("pid"))] = system
                if not system and row.get("state") != "DEAD":
                    reasons.append(f"作业留下非 Ray Data 系统的 detached actor：{row.get('class_name')}")
        pending = {}
        for worker in workers:
            key = (worker["node_id"], worker["pid"])
            worker["lifecycle_verified"] = False
            if worker.get("identity_conflicted"):
                worker["role"] = "ambiguous_identity"
                reasons.append("执行 worker 的任务 PID 记录冲突")
            elif any(
                actor not in actors or (actors[actor].get("node_id"), actors[actor].get("pid")) != key
                for actor in worker.get("actor_ids", [])
            ):
                worker["role"] = "unknown_actor_role"
                reasons.append("worker 关联 actor 记录缺失或 PID/节点不符，执行角色未知")
            else:
                worker["role"] = (
                    "execution"
                    if key not in persistent
                    else "detached_system_actor" if persistent[key] else "detached_actor"
                )
            if worker["role"] == "execution":
                pending[worker["worker_id"]] = worker
        records = {}
        until = time.monotonic() + min(settle_s, self.budget.remaining())
        while True:
            for worker_id in list(pending):
                rows = self.state("workers", "worker_id", worker_id).get("result") or []
                records[worker_id] = rows[0] if len(rows) == 1 else None
                if records[worker_id] and records[worker_id].get("is_alive") is False:
                    pending.pop(worker_id)
            if not pending or time.monotonic() >= until:
                break
            time.sleep(min(0.25, max(0, until - time.monotonic())))
        for worker in workers:
            if worker["role"] != "execution":
                continue
            row = records.get(worker["worker_id"])
            if row is None:
                reasons.append("执行 worker 在 State API 中缺失或重复")
                continue
            if row.get("pid") != worker["pid"] or row.get("node_id") != worker["node_id"]:
                reasons.append("执行 worker 的 PID/节点与任务记录不一致")
                continue
            worker["lifecycle"] = {
                k: row.get(k)
                for k in (
                    "start_time_ms",
                    "end_time_ms",
                    "worker_launch_time_ms",
                    "worker_launched_time_ms",
                    "is_alive",
                    "exit_type",
                    "exit_detail",
                )
            }
            begin = (
                _epoch_ms(row.get("worker_launch_time_ms"))
                or _epoch_ms(row.get("worker_launched_time_ms"))
                or _epoch_ms(row.get("start_time_ms"))
            )
            finish = _epoch_ms(row.get("end_time_ms"))
            if row.get("is_alive") is not False or not finish:
                reasons.append("执行 worker 在作业结束后仍存活或缺少退出时间")
            elif not begin or begin > finish:
                reasons.append("执行 worker 缺少合法启动时间或生命周期范围倒置")
            elif row.get("exit_type") not in NORMAL_WORKER_EXITS:
                reasons.append(f"执行 worker 非预期退出：{row.get('exit_type')}")
            else:
                worker["lifecycle_verified"] = True
        return {"reasons": list(dict.fromkeys(reasons)), "actors": actors}

    def topology(self):
        raw = self.request("GET", "/nodes?view=summary", absolute_path=True)
        if not raw.get("result") or not isinstance(raw.get("data", {}).get("summary"), list):
            raise ValueError("Ray Dashboard 未返回节点 summary")
        nodes = raw["data"]["summary"]
        alive = [node for node in nodes if ray_node_state(node) == "ALIVE"]
        return {
            "captured_at": time.time(),
            "nodes": nodes,
            "alive_node_count": len(alive),
            "scope": "dashboard_cluster_snapshot_not_executed_worker_count",
        }


def stop_ray_job(client, submission_id, timeout_s):
    until = time.monotonic() + min(timeout_s, client.budget.remaining())
    original_end = client.budget.end
    client.budget.end = min(original_end, until)
    try:
        with cleanup_signals():
            try:
                client.stop(submission_id)
            except (OSError, ValueError):
                # 停止响应丢失不代表停止失败，仍查询同一 submission 的终态。
                pass
            while time.monotonic() < until:
                status = client.status(submission_id)
                if status in ("STOPPED", "FAILED", "SUCCEEDED"):
                    return {"confirmed": True, "status": status, "scope": "ray_jobs_terminal_not_detached_actors"}
                time.sleep(min(0.1, max(0, until - time.monotonic())))
    except (OSError, ValueError, KeyError, DeadlineExceeded) as exc:
        return {"confirmed": False, "status": None, "error": str(exc)}
    finally:
        client.budget.end = original_end
    return {"confirmed": False, "status": None, "error": "远端未在清理期限内确认终态"}
