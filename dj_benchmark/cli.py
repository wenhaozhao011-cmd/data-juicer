"""dj-benchmark 命令行入口。"""

import argparse
import json
import signal
import sys
from pathlib import Path

from .config import ConfigError, load_suite
from .execution import Budget, DeadlineExceeded, deadline_guard


def check_suite(suite, check=lambda: None):
    """只读检查已展开的套件；passed 仅表示未发现确定的静态阻塞。"""
    import importlib.metadata
    import re

    from .config import canonical
    from .data import field, file_sha256, in_stats_range, json_records, manifest_binding_errors, verify_manifest

    check()
    variable = re.compile(r"\$(?:\{[^}]*\}|[A-Za-z_][A-Za-z0-9_]*)")
    output_keys = {
        "export_path",
        "output_dir",
        "output_path",
        "output_file",
        "save_dir",
        "work_dir",
        "stats_export_path",
        "ds_cache_dir",
        "cache_dir",
        "temp_dir",
        "event_log_dir",
        "log_dir",
        "checkpoint_dir",
        "partition_dir",
    }
    failures = (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError)
    scans, manifests, hashes = {}, {}, {}

    def unresolved(value, label):
        check()
        if variable.search(value) or "${" in value:
            raise ConfigError(f"{label} 含未展开的输入变量")

    def remote(value):
        return isinstance(value, str) and "://" in value

    def local_path(value, label):
        check()
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{label} 必须为非空本地路径")
        unresolved(value, label)
        if remote(value):
            raise ConfigError(f"{label} 必须为本地路径，不访问远端资源")
        return Path(value).expanduser().resolve()

    def scan(value, media_keys=None, media_root=None, reference=None, validation=None):
        check()
        media_keys, validation = media_keys or {}, validation or {}
        identity = canonical(
            [value, media_keys, media_root, reference, validation.get("id_key"), validation.get("stats_ranges")]
        )
        if identity in scans:
            return scans[identity]
        result = {"errors": [], "warnings": [], "unverified": [], "json_records_checked": 0}
        omitted = 0

        def issue(kind, message):
            nonlocal omitted
            check()
            if len(result[kind]) < 50:
                result[kind].append(message)
            else:
                omitted += 1

        def rows(source):
            if source.suffix == ".json":
                yield from json_records(source, check)
            else:
                with source.open(encoding="utf-8") as stream:
                    for number, line in enumerate(stream, 1):
                        check()
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ConfigError(f"第 {number} 行不是 JSON 对象")
                        yield row

        try:
            if isinstance(value, str):
                unresolved(value, "输入路径")
            if remote(value):
                issue("unverified", "远端输入未访问，存在性及内容未验证")
                issue("warnings", "只检查本地输入，不据此判断远端输入可用")
                scans[identity] = result
                return result
            path = local_path(value, "输入路径")
            if path.is_file():
                files = [path]
            elif path.is_dir():
                files = []
                for candidate in path.rglob("*"):
                    check()
                    if candidate.suffix in (".jsonl", ".json", ".parquet") and candidate.is_file():
                        files.append(candidate)
                files.sort()
                if not files:
                    raise ConfigError("输入目录不含 JSONL/JSON/Parquet 文件")
            else:
                raise ConfigError(f"输入不存在或不是普通文件/目录：{path}")
            root = local_path(media_root, "media_root") if media_root else (path if path.is_dir() else path.parent)
            if media_root and not root.is_dir():
                issue("errors", f"media_root 目录不存在：{root}")
            for source in files:
                check()
                if source.suffix == ".parquet":
                    issue("unverified", f"Parquet 仅确认文件存在，内容、记录及媒体引用未验证：{source}")
                    continue
                if source.suffix not in (".json", ".jsonl"):
                    issue("errors", f"不支持的数据格式：{source}")
                    continue
                try:
                    for number, row in enumerate(rows(source), 1):
                        check()
                        # 标准 JSON 不允许 NaN/Infinity；每次只处理一条记录。
                        canonical(row)
                        result["json_records_checked"] += 1
                        if reference == "filter_reference":
                            if field(row, validation.get("id_key", "id")) is None:
                                issue("errors", f"{source}:{number} 缺少参考 ID")
                            for key in validation.get("stats_ranges", {}):
                                check()
                                if not in_stats_range(field(row, key), [None, None]):
                                    issue("errors", f"{source}:{number} 参考统计字段不是数值或数值列表：{key}")
                        elif reference == "duplicate_pairs":
                            if any(row.get(side) is None for side in ("left", "right")):
                                issue("errors", f"{source}:{number} 重复对须含非空 left/right ID")
                            elif canonical(row["left"]) == canonical(row["right"]):
                                issue("errors", f"{source}:{number} 重复对须含两个不同 ID")
                        for keys in media_keys.values():
                            check()
                            for key in keys:
                                check()
                                # 缺失字段沿用 manifest 的空列表语义；显式 null 仍为格式错误。
                                pending = [field(row, key, [])]
                                while pending:
                                    check()
                                    item = pending.pop()
                                    if isinstance(item, list):
                                        pending.extend(reversed(item))
                                        continue
                                    try:
                                        if not isinstance(item, str) or not item:
                                            raise ConfigError("声明的媒体字段缺失或不是路径字符串/嵌套列表")
                                        unresolved(item, f"媒体字段 {key}")
                                        if remote(item):
                                            issue("unverified", f"{source}:{number} 媒体字段 {key} 的远端引用未验证")
                                            continue
                                        media = Path(item)
                                        media = media if media.is_absolute() else root / media
                                        if not media.is_file():
                                            raise ConfigError(f"媒体文件不存在：{media}")
                                    except failures as exc:
                                        issue("errors", f"{source}:{number} 字段 {key}：{exc}")
                except failures as exc:
                    issue("errors", f"{source}：{exc}")
        except failures as exc:
            issue("errors", str(exc))
        if omitted:
            result["warnings"].append(f"另有 {omitted} 条同类诊断省略；仍继续检查后续文件及可解析记录")
        scans[identity] = result
        return result

    def checked_manifest(value):
        check()
        path = local_path(value, "workload.manifest")
        if str(path) not in manifests:
            manifest, errors = None, []
            try:
                if not path.is_file():
                    raise ConfigError(f"manifest 文件不存在：{path}")
                with path.open(encoding="utf-8") as stream:
                    manifest = json.load(stream)
                check()
                if not isinstance(manifest, dict):
                    raise ConfigError("manifest 必须为 JSON 对象")
                errors.extend(verify_manifest(manifest, check))
                if manifest.get("missing_media"):
                    errors.append("manifest 声明存在缺失媒体")
            except failures as exc:
                errors.append(f"manifest 校验失败：{exc}")
            manifests[str(path)] = (manifest if isinstance(manifest, dict) and not errors else None, errors)
        return manifests[str(path)]

    def recipe_inputs(value, label="recipe", parameter=""):
        check()
        if isinstance(value, dict):
            for key, item in value.items():
                check()
                if key in output_keys or key.startswith(("output_", "export_", "save_", "stats_export_")):
                    continue
                yield from recipe_inputs(item, f"{label}.{key}", key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                check()
                yield from recipe_inputs(item, f"{label}.{index}", parameter)
        elif isinstance(value, str):
            model = "model" in parameter or "tokenizer" in parameter or parameter.startswith("hf_")
            if model or parameter.endswith(("_path", "_dir", "_file", "_paths", "_dirs", "_files")):
                yield label, value, model

    observed = {
        "scope": "current_interpreter_not_tested_process_or_workers",
        "executable": sys.executable,
        "python": sys.version,
        "packages": {},
        "warnings": [],
    }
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
        "soundfile",
        "fsspec",
        "multiprocess",
        "dill",
        "click",
    ):
        check()
        try:
            observed["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            observed["packages"][name] = None
        except Exception as exc:
            observed["packages"][name] = None
            observed["warnings"].append(f"{name} 元数据不可读：{exc}")
    observed["unverified"] = [
        "仅观察当前解释器的常用包版本；未检查依赖全集、实际可导入性或受测进程/worker 环境；缺包不等于所有算子需要该包"
    ]
    results = []
    for group in suite["groups"]:
        check()
        recipe, workload = group["recipe"], group.get("workload", {})
        validation = group.get("validation", {})
        item = {
            "group_id": group.get("group_id"),
            "name": group.get("name"),
            "dataset_name": group.get("dataset_name"),
            "errors": [],
            "warnings": [],
            "unverified": ["未执行算子、钩子、模型加载、媒体解码或联网；环境动态可用性和性能基线均未验证"],
            "model_hashes": {},
        }
        manifest = None
        if workload.get("manifest"):
            try:
                manifest, errors = checked_manifest(workload["manifest"])
                item["errors"].extend(errors)
                if manifest is not None:
                    check()
                    item["errors"].extend(manifest_binding_errors(manifest, recipe, workload))
            except failures as exc:
                item["errors"].append(f"manifest：{exc}")
        else:
            item["unverified"].append("未提供 manifest；未生成或验证工作量摘要")
        for label, value, model in recipe_inputs(recipe):
            check()
            try:
                unresolved(value, label)
                if model:
                    if remote(value):
                        item["unverified"].append(f"{label} 为远端模型标识，未访问或验证")
                    elif value.startswith(("/", "./", "../", "~")):
                        path = local_path(value, label)
                        if not path.is_file() and not path.is_dir():
                            raise ConfigError(f"{label} 显式本地模型路径不存在：{path}")
                    else:
                        item["unverified"].append(f"{label} 为 Hub ID 或非显式本地模型标识，未推断为缺失文件")
            except failures as exc:
                item["errors"].append(str(exc))
        for key in ("tokenizer", "media_root"):
            check()
            if workload.get(key):
                try:
                    path = local_path(workload[key], f"workload.{key}")
                    if not path.is_dir():
                        raise ConfigError(f"workload.{key} 本地目录不存在：{path}")
                    if key == "tokenizer":
                        item["unverified"].append(
                            "参考 tokenizer 仅检查本地目录，不加载、不分词；可加载性及 token 统计未验证"
                        )
                except failures as exc:
                    item["errors"].append(str(exc))
        for value, expected in group.get("environment", {}).get("model_files", {}).items():
            check()
            try:
                path = local_path(value, "environment.model_files")
                if not path.is_file():
                    raise ConfigError(f"模型文件不存在：{path}")
                stat = path.stat()
                identity = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if identity not in hashes:
                    hashes[identity] = file_sha256(path, check)
                actual = hashes[identity]
                item["model_hashes"][str(path)] = actual
                if expected is not None and expected != actual:
                    item["errors"].append(f"模型 Hash 不匹配：{path}")
                elif expected is None:
                    item["warnings"].append(f"模型 Hash 仅实测，未声明预期值：{path}")
            except failures as exc:
                item["errors"].append(str(exc))
        source = recipe.get("dataset_path")
        bound = manifest or {}
        if not source and manifest is not None:
            source = manifest.get("path")
            item["unverified"].append("未声明 dataset_path；仅扫描 manifest.path，复杂输入与实际数据源的绑定未验证")
        media_keys = workload.get("media_keys", bound.get("media_keys", {}))
        media_root = workload.get("media_root") or bound.get("media_root")
        scanned = scan(source, media_keys, media_root)
        item["json_input_records_checked"] = scanned["json_records_checked"]
        for kind in ("errors", "warnings", "unverified"):
            item[kind].extend(f"dataset_path：{message}" for message in scanned[kind])
        if media_keys:
            item["unverified"].append("媒体仅检查声明字段和本地文件存在性，不证明可解码或像素/时长正确")
        for key in ("golden", "filter_reference", "duplicate_pairs"):
            check()
            if validation.get(key):
                scanned = scan(validation[key], reference=key, validation=validation)
                for kind in ("errors", "warnings", "unverified"):
                    item[kind].extend(f"{key}：{message}" for message in scanned[kind])
                item["unverified"].append(f"{key} 仅检查文件及基本记录结构；未比较输出、输入 ID 覆盖或正确性基线")
                if key == "filter_reference" and not validation.get("stats_ranges"):
                    item["errors"].append("filter_reference 需要 stats_ranges 定义保留条件")
        item["passed"] = not item["errors"]
        results.append(item)
    check()
    return {
        "scope": "static_local_read_only",
        "passed": all(item["passed"] for item in results),
        "passed_meaning": "仅表示未发现确定的静态阻塞，不代表动态环境可用、运行成功或基线通过",
        "output_dir": suite.get("output_dir"),
        "output_written": False,
        "observed_metadata": observed,
        "groups": results,
    }


def _dispatch(args, parser):
    if args.action != "coverage" and (args.results is not None or args.executor is not None):
        parser.error("--results 和 --executor 仅用于 coverage")
    if args.action == "coverage":
        allowed = {"--results", "--selection", "--executor", "--strict", "--deadline"}
        if args._specified_options - allowed:
            parser.error("coverage 只接受 --results、--selection、--executor、--strict 和 --deadline，不写结果")
        if not args.results:
            parser.error("coverage 需要 --results 一个或多个已有结果目录")
        if args.selection not in (None, "all", "phase1", "mvp"):
            parser.error("coverage --selection 仅支持 all、phase1 或 mvp 算子集合")
        from .report import read_operator_coverage

        budget = Budget(args.deadline)
        with deadline_guard(budget):
            coverage = read_operator_coverage(
                args.results, selection=args.selection or "all", executor=args.executor or "both", check=budget.check
            )
            budget.check()
            print(json.dumps(coverage, indent=2, ensure_ascii=False, allow_nan=False))
        return 1 if args.strict and not coverage["passed"] else 0
    if args.action == "check" and (args.dry_run or args.resume or args.baseline is not None or args.strict):
        parser.error("check 不能与 --dry-run、--resume、--baseline 或 --strict 组合")
    budget = Budget(args.deadline)
    if args.action == "worker":
        from .runner import run_worker

        return run_worker(args.payload_file)
    if args.action == "manifest":
        if not args.input or not args.output:
            parser.error("manifest 需要 --input 和 --output")
        from .data import build_manifest
        from .execution import atomic_json

        media_keys = {}
        for spec in args.media_key:
            if ":" not in spec:
                raise ConfigError("media-key 格式为 模态:字段")
            modality, key = spec.split(":", 1)
            if modality not in ("image", "audio", "video") or not key:
                raise ConfigError("media-key 模态必须为 image/audio/video，字段不能为空")
            media_keys.setdefault(modality, []).append(key)
        with deadline_guard(budget):
            value = build_manifest(
                args.input,
                args.text_keys.split(","),
                media_keys,
                budget.check,
                probe_media=args.probe_media,
                tokenizer=args.tokenizer,
                media_root=args.media_root,
            )
            atomic_json(Path(args.output), value)
        print(f"已生成 manifest：{args.output}，输入记录 {value['input_records']}")
        return 0
    if args.action == "report":
        if not args.output:
            parser.error("report 需要 --output 结果目录")
        from .report import write_reports

        with deadline_guard(budget):
            report = write_reports(Path(args.output), baseline=args.baseline, check=budget.check)
        print(json.dumps(report["totals"], ensure_ascii=False))
        return 1 if args.strict and not report["passed"] else 0
    if args.action == "fixtures":
        if not args.output:
            parser.error("fixtures 需要 --output 新目录")
        from .catalog import write_fixtures

        with deadline_guard(budget):
            paths = write_fixtures(args.output, args.modalities.split(","), budget.check)
        print(
            json.dumps(
                {"suites": [str(path) for path in paths], "purpose": "仅正确性夹具，不是正式性能基线"},
                ensure_ascii=False,
            )
        )
        return 0
    if args.action in ("catalog", "init"):
        from .catalog import catalog, write_templates

        with deadline_guard(budget):
            if args.action == "catalog":
                print(json.dumps(catalog(), ensure_ascii=False, indent=2))
            else:
                if not args.output:
                    parser.error("init 需要 --output 模板目录")
                paths = write_templates(Path(args.output), selection=args.selection or "phase1", check=budget.check)
                print(f"已生成 {len(paths)} 个 YAML 模板：{args.output}；请先设置输入、黄金结果和模型路径")
        return 0
    if not args.config:
        parser.error("请提供 --config 测试套件.yaml")
    overrides = {}
    if args.deadline:
        overrides["execution"] = {"deadline": args.deadline}
    if args.output:
        overrides["output_dir"] = str(Path(args.output).resolve())
    with deadline_guard(budget):
        suite = load_suite(args.config, overrides)
    budget = Budget(suite["execution"]["deadline"])
    if args.action == "check":
        with deadline_guard(budget):
            result = check_suite(suite, check=budget.check)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["passed"] else 1
    if args.dry_run:
        with deadline_guard(budget):
            print(json.dumps(suite, indent=2, ensure_ascii=False))
        return 0
    from .report import write_reports
    from .runner import run_suite

    outcome = run_suite(suite, resume=args.resume, budget=budget)
    if outcome in (124, 130):
        print("已到截止或中断，跳过报告；原始结果保留。", file=sys.stderr)
        return outcome
    with deadline_guard(budget):
        report = write_reports(Path(suite["output_dir"]), baseline=args.baseline, check=budget.check)
    print(json.dumps({"output_dir": suite["output_dir"], **report["totals"]}, ensure_ascii=False))
    return outcome or (1 if args.strict and not report["passed"] else 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description="YAML 驱动的 Data-Juicer 算子性能测试；默认逐组串行隔离运行")
    parser.add_argument(
        "action",
        nargs="?",
        default="run",
        choices=["run", "check", "manifest", "report", "coverage", "catalog", "init", "fixtures", "worker"],
        help="check 仅离线只读检查本地输入，不执行算子或验证动态环境及基线",
    )
    parser.add_argument("--config", "-c", help="测试套件 YAML")
    parser.add_argument("--dry-run", action="store_true", help="仅验证并展示参数矩阵，不导入算子或启动任务")
    parser.add_argument("--resume", action="store_true", help="恢复同一套件，只跳过已成功且有效的运行槽位")
    parser.add_argument("--deadline", help="硬截止，必须包含时区，例如 2026-10-22T23:59:00+08:00")
    parser.add_argument(
        "--output", "-o", help="结果/模板目录，或 manifest 输出文件；check 中仅指定待运行目录，不写文件"
    )
    parser.add_argument("--input", help="manifest 输入 JSONL/JSON/Parquet 文件或目录")
    parser.add_argument("--text-keys", default="text", help="manifest 文本字段，逗号分隔")
    parser.add_argument("--media-key", action="append", default=[], help="模态:字段，例如 image:images，可重复")
    parser.add_argument(
        "--probe-media", action="store_true", help="离线探测图片像素和音视频时长，需要 Pillow、ffprobe 或 PyAV"
    )
    parser.add_argument(
        "--modalities", default="text,image,audio,video", help="fixtures 生成模态，逗号分隔；视频需要本地 PyAV"
    )
    parser.add_argument("--tokenizer", help="参考 tokenizer 的预下载本地目录")
    parser.add_argument("--media-root", help="媒体相对路径的基准目录")
    parser.add_argument(
        "--selection",
        choices=["phase1", "all", "mvp", "pipelines", "l0", "l2", "l4"],
        help="init 模板集合（默认 phase1）；coverage 算子集合（默认 all）",
    )
    parser.add_argument("--results", nargs="+", help="coverage 只读审计的已有结果目录，可跨套件；JSON 输出到 stdout")
    parser.add_argument("--executor", choices=["default", "ray", "both"], help="coverage 必需执行器，默认 both")
    parser.add_argument("--baseline", help="回归比较的历史结果目录")
    parser.add_argument("--strict", action="store_true", help="正式基线门未通过、不可比较或回退时返回非零")
    parser.add_argument("--payload-file", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args._specified_options = {
        token.split("=", 1)[0] for token in (sys.argv[1:] if argv is None else argv) if token.startswith("-")
    }
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        return _dispatch(args, parser)
    except DeadlineExceeded:
        print("截止时间已到，停止后续工作；原始结果保留。", file=sys.stderr)
        return 124
    except KeyboardInterrupt:
        print("已中断；运行结果和日志保留。", file=sys.stderr)
        return 130
    except (ConfigError, ValueError, OSError) as exc:
        print(f"配置或运行错误：{exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
