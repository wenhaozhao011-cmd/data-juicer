"""无后台采样线程的进程树/整机/整卡采样，避免退出时遗留采集任务。"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import psutil

SOURCE_FOLDERS = ("data_juicer", "dj_benchmark", "tools")
SOURCE_SUFFIXES = {".py", ".pyi", ".pyx", ".pxd", ".c", ".cpp", ".h", ".hpp", ".so", ".pyd", ".dylib", ".dll"}
LIBRARY_PATH_VARS = ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "LD_LIBRARY_PATH")
MEDIA_LIBRARY_PREFIXES = ("libavutil", "libavcodec", "libavformat", "libavdevice", "libavfilter", "libswscale")
MEDIA_LIBRARY_PREFIXES += ("libswresample", "libpostproc")
TREND_STARTUP_FRACTION = 0.2
TREND_TAIL_FRACTION = 0.1
TREND_MIN_POINTS = 30
_LIBPROC = []


def private_memory(proc):
    """不含干净文件映射页的常驻内存；Arrow/HF datasets 的 mmap 会抬高 RSS，但不是泄漏。"""
    import sys

    if sys.platform == "darwin":
        import ctypes
        import ctypes.util

        if not _LIBPROC:
            _LIBPROC.append(ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"))
        # rusage_info_v0：uuid[16] 后第 8 个 uint64 为 ri_phys_footprint（活动监视器“内存”）。
        buffer = ctypes.create_string_buffer(256)
        if _LIBPROC[0].proc_pid_rusage(proc.pid, 0, buffer) != 0:
            return None
        return int.from_bytes(buffer.raw[72:80], "little")
    info = proc.memory_info()
    if sys.platform.startswith("linux") and getattr(info, "shared", None) is not None:
        return info.rss - info.shared
    return getattr(info, "private", None)


def in_run_trend(timeline, head_fraction=TREND_STARTUP_FRACTION, tail_fraction=TREND_TAIL_FRACTION):
    """单次受测进程内的稳态漂移：去掉启动与收尾段，比较首末三分之一中位数并拟合内存斜率。

    点为 {t, rss, private, handles, threads, procs}，procs 按“PID-创建时间”记录各进程的同名指标；
    优先用私有内存判定，缺失时退回含文件页的 RSS。子进程中途退出会抵消其他进程的增长，
    因此窗口首末进程集合不同时只在各长寿进程自身的存活段内比较并取最大值；句柄/线程还会与进程树合计取大。
    """
    import statistics

    if not timeline:
        return None
    start, end = timeline[0]["t"], timeline[-1]["t"]
    span = end - start
    steady = [point for point in timeline if start + head_fraction * span <= point["t"] <= end - tail_fraction * span]
    metric = "private" if steady and all(point.get("private") is not None for point in steady) else "rss"
    result = {
        "observed_s": span,
        "steady_duration_s": steady[-1]["t"] - steady[0]["t"] if steady else 0,
        "steady_points": len(steady),
        "complete": len(steady) >= TREND_MIN_POINTS,
        "memory_metric": "private_excluding_file_backed" if metric == "private" else "rss_including_file_backed",
        "memory_change_ratio": None,
        "memory_slope_bytes_per_hour": None,
        "rss_change_ratio": None,
        "handle_growth": None,
        "thread_growth": None,
        "process_set_changed": None,
        "processes_evaluated": None,
    }
    if not result["complete"]:
        return result
    width = len(steady) // 3
    first, last = steady[:width], steady[-width:]

    def median(points, key):
        values = [point.get(key) for point in points]
        return None if None in values else statistics.median(values)

    def change(points, key, ratio):
        if any(point.get(key) is None for point in points):
            return None
        size = len(points) // 3
        before, after = median(points[:size], key), median(points[-size:], key)
        if before is None or after is None or (ratio and not before):
            return None
        return after / before - 1 if ratio else after - before

    lifetimes = {}
    for point in steady:
        for identity, values in (point.get("procs") or {}).items():
            lifetimes.setdefault(identity, []).append(values)
    # 存活点数不足的短命进程无法单独判定趋势，只计入进程树合计。
    long_lived = [points for points in lifetimes.values() if len(points) >= TREND_MIN_POINTS]
    ids = [{identity for point in part for identity in point.get("procs") or {}} for part in (first, last)]
    changed = bool(lifetimes) and ids[0] != ids[1]
    if lifetimes:
        result["process_set_changed"] = changed
        result["processes_evaluated"] = len(long_lived)

    def per_process(key, ratio):
        values = [change(points, key, ratio) for points in long_lived]
        return None if not values or None in values else max(values)

    for key, field in (("memory_change_ratio", metric), ("rss_change_ratio", "rss")):
        if all(point.get(field) is not None for point in steady):
            result[key] = per_process(field, True) if changed else change(steady, field, True)
    for key, field in (("handle_growth", "handles"), ("thread_growth", "threads")):
        if any(point.get(field) is None for point in steady):
            continue
        tree = None if changed else change(steady, field, False)
        if not lifetimes:
            result[key] = tree
            continue
        worst = per_process(field, False)
        if changed:
            result[key] = worst
        else:
            result[key] = None if worst is None or tree is None else max(worst, tree)
    times = [point["t"] for point in steady]
    mean_t = statistics.fmean(times)
    denominator = sum((t - mean_t) ** 2 for t in times)
    if denominator > 0 and all(point.get(metric) is not None for point in steady):
        mean_m = statistics.fmean(point[metric] for point in steady)
        slope = sum((point["t"] - mean_t) * (point[metric] - mean_m) for point in steady) / denominator
        result["memory_slope_bytes_per_hour"] = slope * 3600
    return result


def processing_trend(samples_path, start, end):
    """按日志阶段标记只取算子处理窗口，避免加载/导出阶段切换被当作漂移。"""
    timeline = []
    with Path(samples_path).open(encoding="utf-8") as stream:
        for line in stream:
            sample = json.loads(line)
            if start <= sample["timestamp"] <= end:
                timeline.append(
                    {
                        "t": sample["timestamp"],
                        "rss": sample["proc_tree_rss_bytes"],
                        "private": sample.get("proc_tree_private_bytes"),
                        "handles": sample.get("proc_tree_handles"),
                        "threads": sample.get("proc_tree_threads"),
                        "procs": sample.get("processes"),
                    }
                )
    # 处理窗口内只去掉进程池/模型拉起的前 10%。
    trend = in_run_trend(timeline, 0.1, 0.0)
    if trend is not None:
        trend["window"] = "processing_log_markers"
    return trend


def native_library_info(env, check=lambda: None, cwd=None, system=None):
    """受测进程的动态库搜索路径决定音视频解码使用哪份 FFmpeg；按文件 Hash 记录，路径只作审计。"""
    import sys

    system = system or sys.platform
    # 只按当前平台动态链接器实际读取的变量采集；dyld 先查 DYLD_LIBRARY_PATH，最后才查 FALLBACK。
    effective = LIBRARY_PATH_VARS[:2] if system == "darwin" else LIBRARY_PATH_VARS[2:]
    base = Path(cwd) if cwd else Path.cwd()
    search_path = {name: env.get(name) or None for name in LIBRARY_PATH_VARS}
    libraries = {}
    for name in effective:
        for entry in search_path[name].split(os.pathsep) if search_path[name] else []:
            # 相对项与 Linux 空项都按受测进程的工作目录解析。
            if not entry and system == "darwin":
                continue
            folder = base / entry if entry else base
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if not path.name.startswith(MEDIA_LIBRARY_PREFIXES) or path.name in libraries:
                    continue
                real = path.resolve()
                if not real.is_file():
                    continue
                digest = hashlib.sha256()
                with real.open("rb") as stream:
                    while block := stream.read(1024 * 1024):
                        check()
                        digest.update(block)
                libraries[path.name] = {"realpath": str(real), "sha256": digest.hexdigest()}
    return {
        "search_path": search_path,
        "effective_vars": list(effective),
        "media_libraries": libraries,
        "scope": (
            "explicit_search_path_media_libraries_hashed"
            if libraries
            else "no_media_library_on_explicit_search_path_system_default_not_hashed"
        ),
    }


def wheel_provenance(source_root, check=lambda: None):
    """仅当已安装文件与 wheel RECORD 完全一致时，采用构建时嵌入的 Git 状态。"""
    import base64

    source_root = Path(source_root).resolve()
    info_path = source_root / "dj_benchmark" / "_build_info.json"
    if not info_path.is_file():
        return None, "unavailable_not_inferred_from_cwd"
    try:
        dist = importlib.metadata.distribution("py-data-juicer")
        if Path(dist.locate_file("")).resolve() != source_root or dist.files is None:
            return None, "build_info_without_matching_install_record"
        recorded = {}
        for entry in dist.files:
            relative = entry.as_posix()
            if relative.split("/", 1)[0] in SOURCE_FOLDERS and not relative.endswith(".pyc"):
                recorded[relative] = entry.hash
        on_disk = {
            p.relative_to(source_root).as_posix()
            for folder in SOURCE_FOLDERS
            for p in (source_root / folder).rglob("*")
            if p.is_file() and p.suffix in SOURCE_SUFFIXES
        }
        if not on_disk <= set(recorded) or "dj_benchmark/_build_info.json" not in recorded:
            return None, "installed_files_not_in_wheel_record"
        for relative, expected in recorded.items():
            check()
            path = source_root / relative
            if expected is None or expected.mode != "sha256" or not path.is_file():
                return None, "wheel_record_hash_missing_or_file_absent"
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    check()
                    digest.update(block)
            if base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode() != expected.value:
                return None, "installed_files_modified_after_wheel_install"
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, importlib.metadata.PackageNotFoundError):
        return None, "build_info_unreadable"
    commit, dirty = info.get("git_commit"), info.get("git_dirty")
    if not (isinstance(commit, str) and len(commit) == 40) or not isinstance(dirty, bool):
        return None, "build_info_incomplete"
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "built_at": info.get("built_at"),
    }, "wheel_build_info_record_verified"


def environment_info(cwd, check=lambda: None):
    source_root = Path(__file__).resolve().parent.parent

    def git(*args):
        try:
            check()
            return subprocess.check_output(
                ["git", "-C", str(source_root), *args], stderr=subprocess.DEVNULL, timeout=2, text=True
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    packages = {}
    for name in (
        "py-data-juicer",
        "datasets",
        "ray",
        "pyarrow",
        "numpy",
        "psutil",
        "PyYAML",
        "torch",
        "torchcodec",
        "torchaudio",
        "transformers",
        "Pillow",
        "av",
        "librosa",
        "samplerate",
        "soundfile",
        "fsspec",
        "multiprocess",
        "dill",
        "click",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    git_root = git("rev-parse", "--show-toplevel")
    owned_repository = bool(git_root and Path(git_root).resolve() == source_root)
    commit = git("rev-parse", "HEAD") if owned_repository else None
    status = git("status", "--porcelain") if owned_repository else None
    identity_scope = "source_repository"
    dirty = bool(status) if status is not None else None
    build_info = None
    if not owned_repository:
        build_info, identity_scope = wheel_provenance(source_root, check)
        if build_info:
            commit, dirty = build_info["git_commit"], build_info["git_dirty"]
    suffixes = SOURCE_SUFFIXES
    digest = hashlib.sha256()
    source_count = 0
    for source in sorted(
        p
        for folder in SOURCE_FOLDERS
        for p in (source_root / folder).rglob("*")
        if p.is_file() and p.suffix in suffixes
    ):
        check()
        item = hashlib.sha256()
        with source.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                check()
                item.update(block)
        digest.update(json.dumps([source.relative_to(source_root).as_posix(), item.hexdigest()]).encode())
        source_count += 1
    dj_version = None
    init = source_root / "data_juicer" / "__init__.py"
    if init.is_file():
        for node in ast.parse(init.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets
            ):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    dj_version = node.value.value
    locks = {}
    for name in ("uv.lock", "pyproject.toml"):
        path = source_root / name
        locks[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    memory = psutil.virtual_memory()
    frequency = psutil.cpu_freq()
    return {
        "source_sha256": digest.hexdigest() if source_count else None,
        "lockfiles": locks,
        "source_root": str(source_root),
        "source_file_count": source_count,
        "source_hash_scope": "python_and_native_sources_and_extensions_v2",
        "dj_version": dj_version,
        "git_identity_scope": identity_scope,
        "build_info": build_info,
        "cpu_frequency_mhz": frequency._asdict() if frequency else None,
        "metadata_scope": "runner_interpreter_and_local_source",
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "cpu_model": platform.processor() or None,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "memory_bytes": memory.total,
        "git_commit": commit,
        "git_dirty": dirty,
        "packages": packages,
        "disk_free_bytes": psutil.disk_usage(str(cwd)).free,
        "background_load": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    }


class ResourceSampler:
    def __init__(self, pid, path, gpu=True):
        self.pid = pid
        self.path = Path(path)
        self.processes = {}
        self.cpu = {}
        self.io = {}
        self.started = time.monotonic()
        self.samples = 0
        self.rss_peak = None
        self.host_cpu = []
        self.host_memory_peak = None
        self.disk_free_first = None
        self.disk_free_last = None
        self.disk_free_min = None
        self.gpu_values = {}
        self.warnings = set()
        self.smi = shutil.which("nvidia-smi") if gpu else None
        if gpu and not self.smi:
            self.warnings.add("未找到 nvidia-smi；GPU 指标为空")
        self.last_gpu = 0.0
        # 单进程常驻漂移只看本轮内的时间序列。
        self.timeline = []
        self.root = None
        try:
            self.root = psutil.Process(pid)
            self.processes[(pid, self.root.create_time())] = self.root
        except psutil.Error:
            self.warnings.add("进程在首次采样前已退出")
        psutil.cpu_percent(interval=None)

    def sample(self, remaining_s=1):
        if self.root:
            try:
                for proc in self.root.children(recursive=True):
                    self.processes[(proc.pid, proc.create_time())] = proc
            except psutil.Error:
                pass
        rss, observed, procs = 0, 0, {}
        # 任一存活进程缺少某项即视该项不完整，部分合计不能当作有效测量。
        rss_ok = True
        complete = {"private": True, "handles": True, "threads": True}
        readers = (
            ("private", private_memory, "部分进程私有内存不可用；常驻内存漂移退回 RSS"),
            ("threads", lambda p: p.num_threads(), "部分进程线程数不可用；常驻线程漂移为空"),
            (
                "handles",
                lambda p: p.num_fds() if hasattr(p, "num_fds") else p.num_handles(),
                "部分进程句柄数不可用；常驻句柄漂移为空",
            ),
        )
        for identity, proc in list(self.processes.items()):
            try:
                if not proc.is_running() or proc.create_time() != identity[1]:
                    continue
                with proc.oneshot():
                    values = {"rss": proc.memory_info().rss}
                    cpu = proc.cpu_times()
                    self.cpu[identity] = cpu.user + cpu.system
                    for key, read, warning in readers:
                        try:
                            values[key] = read(proc)
                        except psutil.NoSuchProcess:
                            raise
                        except (OSError, AttributeError, psutil.Error):
                            values[key] = None
                        if values[key] is None:
                            complete[key] = False
                            self.warnings.add(warning)
                    try:
                        io = proc.io_counters()
                        self.io[identity] = (io.read_bytes, io.write_bytes)
                    except (AttributeError, psutil.Error):
                        self.warnings.add("部分进程 IO 计数不可用；IO 指标为空或已观察进程的下界")
                rss += values["rss"]
                observed += 1
                procs[f"{identity[0]}-{identity[1]}"] = values
            except psutil.AccessDenied:
                rss_ok = False
                complete = dict.fromkeys(complete, False)
                self.warnings.add("部分进程无权读取；进程树指标不完整")
            except psutil.Error:
                continue
        totals = {
            key: sum(values[key] for values in procs.values()) if observed and complete[key] else None
            for key in complete
        }
        memory = psutil.virtual_memory()
        host_cpu = psutil.cpu_percent(interval=None) / 100
        self.host_cpu.append(host_cpu)
        self.host_memory_peak = max(self.host_memory_peak or 0, memory.used)
        if observed:
            self.rss_peak = max(self.rss_peak or 0, rss)
        free = psutil.disk_usage(str(self.path.parent)).free
        if self.disk_free_first is None:
            self.disk_free_first = free
        self.disk_free_last = free
        self.disk_free_min = min(self.disk_free_min, free) if self.disk_free_min is not None else free
        sample = {
            "elapsed_s": time.monotonic() - self.started,
            "timestamp": time.time(),
            "proc_tree_rss_bytes": rss if observed and rss_ok else None,
            "proc_tree_private_bytes": totals["private"],
            "proc_tree_cpu_seconds": sum(self.cpu.values()) if self.cpu else None,
            "proc_tree_read_bytes": sum(v[0] for v in self.io.values()) if self.io else None,
            "proc_tree_write_bytes": sum(v[1] for v in self.io.values()) if self.io else None,
            "observed_processes": observed,
            "proc_tree_handles": totals["handles"],
            "proc_tree_threads": totals["threads"],
            "processes": procs,
            "host_cpu_util": host_cpu,
            "host_memory_used_bytes": memory.used,
            "disk_free_bytes": free,
        }
        if self.smi and time.monotonic() - self.last_gpu >= 1 and remaining_s > 0.05:
            self.last_gpu = time.monotonic()
            try:
                command = [
                    self.smi,
                    "--query-gpu=uuid,name,utilization.gpu,memory.used,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ]
                completed = subprocess.run(
                    command, capture_output=True, text=True, timeout=min(0.5, remaining_s), check=True
                )
                gpus = []
                for line in completed.stdout.splitlines():
                    uuid, name, util, used, total, driver = [x.strip() for x in line.split(",")]
                    gpu = {
                        "uuid": uuid,
                        "name": name,
                        "utilization": float(util) / 100,
                        "memory_used_bytes": float(used) * 1024**2,
                        "memory_total_bytes": float(total) * 1024**2,
                        "driver": driver,
                    }
                    gpus.append(gpu)
                    previous = self.gpu_values.setdefault(
                        uuid, {"name": name, "util": [], "memory_peak": 0, "driver": driver}
                    )
                    previous["util"].append(gpu["utilization"])
                    previous["memory_peak"] = max(previous["memory_peak"], gpu["memory_used_bytes"])
                sample["gpus"] = gpus
            except (OSError, ValueError, subprocess.SubprocessError):
                self.warnings.add("nvidia-smi 采样不可用")
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
        if observed:
            self.timeline.append(
                {
                    "t": sample["elapsed_s"],
                    "rss": sample["proc_tree_rss_bytes"],
                    "private": totals["private"],
                    "handles": totals["handles"],
                    "threads": totals["threads"],
                    "procs": procs,
                }
            )
        self.samples += 1

    def summary(self):
        trend = in_run_trend(self.timeline)
        if trend is not None:
            trend["window"] = "whole_run_heuristic"
        return {
            "proc_tree_rss_peak_bytes": self.rss_peak,
            "proc_tree_cpu_seconds": sum(self.cpu.values()) if self.cpu else None,
            "proc_tree_read_bytes": sum(v[0] for v in self.io.values()) if self.io else None,
            "proc_tree_write_bytes": sum(v[1] for v in self.io.values()) if self.io else None,
            "host_cpu_util_avg": sum(self.host_cpu) / len(self.host_cpu) if self.host_cpu else None,
            "host_mem_peak_bytes": self.host_memory_peak,
            "disk_free_min_bytes": self.disk_free_min,
            "disk_free_change_bytes": (
                (self.disk_free_last - self.disk_free_first) if self.disk_free_first is not None else None
            ),
            "gpu": [
                {
                    "uuid": uuid,
                    "name": data["name"],
                    "driver": data["driver"],
                    "sample_count": len(data["util"]),
                    "util_avg": sum(data["util"]) / len(data["util"]),
                    "memory_peak_bytes": data["memory_peak"],
                }
                for uuid, data in self.gpu_values.items()
            ]
            or None,
            "sample_count": self.samples,
            "in_run_trend": trend,
            "scope": {
                "proc_tree": "sampled_local_process_tree; RSS sums may double-count shared pages; CPU is lower bound",
                "host": "whole_host; utilization_is_arithmetic_sample_mean",
                "disk": "whole_output_filesystem; free_change_is_last_minus_first_not_run_bytes; cleanup_excluded",
                "gpu": "whole_device_not_process; arithmetic_sample_mean; remote_devices_not_included",
                "in_run_trend": "local_process_tree_only; whole_run_minus_head_tail_unless_processing_markers",
            },
            "warnings": sorted(self.warnings),
        }
