"""输入工作量和输出正确性；所有扫描均在受测进程计时区间之外。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from pathlib import Path

from .config import ConfigError, DiskCapacityShortfall, _keys, _number, canonical, fingerprint

# 与核心 HashKeys 保持一致，但避免导入核心触发重型依赖加载。
INTERNAL_HASH_FIELDS = [
    "__dj__" + name
    for name in ("uid", "hash", "minhash", "simhash", "line_hashes", "imagehash", "videohash", "is_unique")
]


def validate_rules(validation):
    _keys(
        validation,
        {
            "kind",
            "id_key",
            "unique_ids",
            "required_fields",
            "stats_ranges",
            "include_fields",
            "exclude_fields",
            "float_digits",
            "golden",
            "expected_hash",
            "expected_records",
            "min_records",
            "max_records",
            "unique_fields",
            "topk",
            "frequency",
            "artifact_hashes",
            "filter_reference",
            "duplicate_pairs",
            "min_duplicate_recall",
            "duplicate_pairs_complete",
            "artifact_fields",
            "artifact_modalities",
            "expected_record_multiplier",
        },
        "validation",
    )
    if validation.get("kind") not in (None, "mapper", "filter", "deduplicator", "selector", "pipeline", "noop"):
        raise ConfigError("未知 validation.kind")
    for key in ("stats_ranges", "artifact_hashes", "artifact_modalities"):
        if key in validation and not isinstance(validation[key], dict):
            raise ConfigError(f"validation.{key} 必须为字典")
    for key in ("id_key", "golden", "filter_reference", "duplicate_pairs", "expected_hash"):
        if key in validation and (not isinstance(validation[key], str) or not validation[key]):
            raise ConfigError(f"validation.{key} 必须为非空字符串")
    for key in ("unique_ids", "duplicate_pairs_complete"):
        if key in validation and not isinstance(validation[key], bool):
            raise ConfigError(f"{key} 必须为布尔值")
    if validation.get("duplicate_pairs_complete") and not validation.get("duplicate_pairs"):
        raise ConfigError("duplicate_pairs_complete 必须同时提供 duplicate_pairs")
    if "expected_record_multiplier" in validation:
        _number(validation["expected_record_multiplier"], "expected_record_multiplier", 0)
    if any(v not in ("image", "audio", "video") for v in validation.get("artifact_modalities", {}).values()):
        raise ConfigError("artifact_modalities 仅支持 image/audio/video")
    for key in ("expected_records", "min_records", "max_records"):
        if key in validation:
            _number(validation[key], f"validation.{key}", 0, True)
    if validation.get("min_records", 0) > validation.get("max_records", float("inf")):
        raise ConfigError("min_records 不能大于 max_records")
    if "expected_records" in validation and not validation.get("min_records", 0) <= validation[
        "expected_records"
    ] <= validation.get("max_records", float("inf")):
        raise ConfigError("expected_records 不在允许区间内")
    if validation.get("topk") and validation.get("frequency"):
        raise ConfigError("topk 与 frequency 不能同时配置")
    if set(validation.get("artifact_modalities", {})) - set(validation.get("artifact_fields", [])):
        raise ConfigError("artifact_modalities 必须对应 artifact_fields")
    import re

    for value in [validation.get("expected_hash")] + list(validation.get("artifact_hashes", {}).values()):
        if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)):
            raise ConfigError("预期 Hash 必须为64位小写 SHA-256")
    _number(validation.get("float_digits", 6), "float_digits", 1, True)
    for key in ("required_fields", "include_fields", "exclude_fields", "unique_fields", "artifact_fields"):
        if key in validation and (
            not isinstance(validation[key], list) or not all(isinstance(v, str) for v in validation[key])
        ):
            raise ConfigError(f"validation.{key} 必须为字符串列表")
    for key, limits in validation.get("stats_ranges", {}).items():
        if not isinstance(limits, list) or len(limits) != 2:
            raise ConfigError(f"stats_ranges.{key} 必须为 [下限, 上限]")
        for value in limits:
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            ):
                raise ConfigError("stats_ranges 的边界必须是有限数或 null")
        if None not in limits and limits[0] > limits[1]:
            raise ConfigError("stats_ranges 下限不能大于上限")
    for key in ("topk", "frequency"):
        if key in validation:
            _keys(validation[key], {"field", "k", "reverse"}, key)
            if not isinstance(validation[key].get("reverse", True), bool):
                raise ConfigError(f"{key}.reverse 必须为布尔值")
            _number(validation[key].get("k"), f"{key}.k", 1, True)
            if not isinstance(validation[key].get("field"), str):
                raise ConfigError(f"{key}.field 必须为字段名")
    if (validation.get("filter_reference") or validation.get("duplicate_pairs")) and not validation.get("id_key"):
        raise ConfigError("完整 Filter / 重复对校验必须提供 id_key")
    recall = validation.get("min_duplicate_recall", 1.0)
    _number(recall, "min_duplicate_recall", 0)
    if recall > 1:
        raise ConfigError("min_duplicate_recall 不能超过 1")


def file_sha256(path, check=lambda: None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            check()
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def data_files(path):
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in (".jsonl", ".json", ".parquet"))
    raise ConfigError(f"数据不存在：{path}")


def json_records(source, check):
    """流式兼容 JSON 数组、单对象及 Ray 的 .json 后缀 JSON Lines。"""
    decoder = json.JSONDecoder()
    with source.open(encoding="utf-8-sig") as stream:
        buffer, eof = "", False

        def fill():
            nonlocal buffer, eof
            check()
            chunk = stream.read(65536)
            buffer += chunk
            eof = not chunk

        def whitespace():
            nonlocal buffer
            while True:
                buffer = buffer.lstrip()
                if buffer or eof:
                    return
                fill()

        whitespace()
        array = buffer.startswith("[")
        if array:
            buffer = buffer[1:]
        first = True
        while True:
            check()
            whitespace()
            if array and buffer.startswith("]"):
                buffer = buffer[1:]
                whitespace()
                if buffer:
                    raise ConfigError(f"JSON 数组后有多余内容：{source}")
                return
            if not buffer:
                if array:
                    raise ConfigError(f"JSON 数组未闭合：{source}")
                return
            if array and not first:
                if not buffer.startswith(","):
                    raise ConfigError(f"JSON 数组缺少逗号：{source}")
                buffer = buffer[1:]
                whitespace()
                if not buffer or buffer.startswith("]"):
                    raise ConfigError(f"JSON 数组存在尾随逗号：{source}")
            while True:
                try:
                    row, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError as exc:
                    if eof:
                        raise ConfigError(f"JSON 无法解析：{source}: {exc}") from exc
                    fill()
            if not isinstance(row, dict):
                raise ConfigError(f"记录不是字典：{source}")
            buffer = buffer[end:]
            first = False
            yield row


def records(path, check=lambda: None):
    for source in data_files(path):
        if source.suffix == ".parquet":
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(source).iter_batches(batch_size=1000):
                check()
                for row in batch.to_pylist():
                    yield row
        elif source.suffix == ".json":
            yield from json_records(source, check)
        elif source.suffix == ".jsonl":
            with source.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    check()
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ConfigError(f"记录不是字典：{source}:{line_number}")
                    yield row
        else:
            raise ConfigError(f"不支持的数据格式：{source.suffix}")


def field(row, key, default=None):
    if key in row:
        return row[key]
    value = row
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def media_leaves(value):
    """保留嵌套路径顺序，拒绝悄悄忽略格式错误的媒体字段。"""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from media_leaves(item)
    else:
        raise ConfigError("媒体字段必须为路径字符串或嵌套列表")


def artifact_signature(value, root, check):
    if isinstance(value, list):
        return [artifact_signature(item, root, check) for item in value]
    if not isinstance(value, str):
        raise ConfigError("产物字段必须为路径字符串或嵌套列表")
    source = Path(value)
    if not source.is_absolute():
        source = Path(root) / source
    return {"sha256": file_sha256(source, check), "bytes": source.stat().st_size}


def probe_media_file(path, modality, check):
    check()
    if modality == "image":
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        return {"width": width, "height": height, "pixels": width * height}
    import shutil
    import subprocess

    if modality == "audio" and Path(path).suffix.lower() == ".wav":
        import wave

        with wave.open(str(path), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
            streams = [{"codec_type": "audio", "sample_rate": audio.getframerate(), "channels": audio.getnchannels()}]
        backend = "stdlib_wave"
    elif shutil.which("ffprobe"):
        command = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,sample_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True)
        value = json.loads(completed.stdout)
        duration, streams = float(value["format"]["duration"]), value.get("streams", [])
        backend = "ffprobe"
    else:
        try:
            import av
        except ImportError as exc:
            raise ConfigError("音视频探测需要本地 ffprobe 或 PyAV；不会自动下载") from exc
        with av.open(str(path), timeout=5) as container:
            if container.duration is None:
                raise ConfigError(f"媒体缺少可验证的容器时长：{path}")
            duration = container.duration / av.time_base
            streams = [
                {
                    "codec_type": stream.type,
                    "width": getattr(stream, "width", None),
                    "height": getattr(stream, "height", None),
                    "nb_frames": stream.frames,
                }
                for stream in container.streams
            ]
        backend = "pyav_container_metadata"
    check()
    if not math.isfinite(duration) or duration < 0:
        raise ConfigError(f"媒体时长无效：{path}")
    return {"duration_seconds": duration, "streams": streams, "probe_backend": backend}


def build_manifest(
    path, text_keys=("text",), media_keys=None, check=lambda: None, probe_media=False, tokenizer=None, media_root=None
):
    path = Path(path).resolve()
    files = data_files(path)
    if not files:
        raise ConfigError("输入目录不含可读取的数据文件")
    media_keys = media_keys or {}
    root = Path(media_root).resolve() if media_root else (path if path.is_dir() else path.parent)
    tokenizer_metadata, tokenizer_impl = None, None
    if tokenizer:
        token_path = Path(tokenizer).resolve()
        if not token_path.is_dir():
            raise ConfigError("参考 tokenizer 必须为预下载的本地目录")
        from transformers import AutoTokenizer

        tokenizer_impl = AutoTokenizer.from_pretrained(str(token_path), local_files_only=True, trust_remote_code=False)
        tokenizer_metadata = {
            "path": str(token_path),
            "files": [
                {"path": str(p.resolve()), "sha256": file_sha256(p, check)}
                for p in sorted(token_path.rglob("*"))
                if p.is_file()
            ],
        }
    hashes = [{"path": str(p.resolve()), "bytes": p.stat().st_size, "sha256": file_sha256(p, check)} for p in files]
    count, text_bytes, image_count, media_bytes = 0, 0, 0, 0
    media_files, missing, has_text = {}, [], False
    tokens, pixels, seconds = 0, 0, 0.0
    text_lengths = {"min": None, "max": None, "total": 0, "count": 0}
    for row in records(path, check):
        count += 1
        for key in text_keys:
            value = field(row, key)
            if isinstance(value, str):
                has_text = True
                text_bytes += len(value.encode("utf-8"))
                length = len(value)
                text_lengths["count"] += 1
                text_lengths["total"] += length
                text_lengths["min"] = min(text_lengths["min"] if text_lengths["min"] is not None else length, length)
                text_lengths["max"] = max(text_lengths["max"] or 0, length)
                if tokenizer_impl:
                    tokens += len(tokenizer_impl.encode(value, add_special_tokens=False))
                    check()
        for modality, keys in media_keys.items():
            for key in keys:
                values = field(row, key, [])
                for value in media_leaves(values):
                    media = Path(value)
                    if not media.is_absolute():
                        media = root / media
                    media = media.resolve()
                    if not media.is_file():
                        missing.append(str(media))
                        continue
                    if str(media) not in media_files:
                        media_files[str(media)] = {
                            "path": str(media),
                            "bytes": media.stat().st_size,
                            "sha256": file_sha256(media, check),
                        }
                    media_bytes += media_files[str(media)]["bytes"]
                    if probe_media:
                        entry = media_files[str(media)]
                        if "probe" not in entry:
                            entry["probe"] = probe_media_file(media, modality, check)
                        pixels += entry["probe"].get("pixels", 0)
                        seconds += entry["probe"].get("duration_seconds", 0)
                    if modality == "image":
                        image_count += 1
    hashes.extend(media_files.values())
    content_identity = [{"bytes": item["bytes"], "sha256": item["sha256"]} for item in hashes]
    manifest = {
        "schema_version": "1.0",
        "path": str(path),
        "files": hashes,
        "dataset_sha256": fingerprint(content_identity),
        "input_records": count,
        "input_bytes": media_bytes if media_keys else (text_bytes if has_text else None),
        "input_text_bytes": text_bytes if has_text else None,
        "input_media_bytes": media_bytes if media_keys else None,
        "input_tokens": tokens if tokenizer_impl else None,
        "input_images": image_count if "image" in media_keys else None,
        "input_pixels": pixels if probe_media and "image" in media_keys else None,
        "input_media_seconds": seconds if probe_media and set(media_keys) & {"audio", "video"} else None,
        "missing_media": sorted(set(missing)),
        "tokenizer": tokenizer_metadata,
        "data_files": [str(p.resolve()) for p in files],
        "media_root": str(root),
        "text_lengths": text_lengths,
        "byte_scope": "referenced_media" if media_keys else "text_fields_utf8",
        "text_keys": list(text_keys),
        "media_keys": media_keys,
    }
    manifest["workload_sha256"] = workload_fingerprint(manifest)
    return manifest


def workload_fingerprint(manifest):
    """绑定离线计算口径及工作量；用于检测元数据漂移，不是数据来源的数字签名。"""
    keys = {key for key in manifest if key.startswith("input_")}
    keys.update(
        (
            "files",
            "data_files",
            "dataset_sha256",
            "tokenizer",
            "missing_media",
            "media_root",
            "byte_scope",
            "text_keys",
            "media_keys",
            "text_lengths",
        )
    )
    return fingerprint({key: manifest.get(key) for key in sorted(keys)})


def manifest_binding_errors(manifest, recipe, workload):
    """验证同一份文件采用的工作量口径与本次配置一致。"""
    errors = []
    source = recipe.get("dataset_path")
    if source and Path(source).resolve() != Path(manifest["path"]).resolve():
        errors.append("manifest.path 与本次 recipe.dataset_path 不匹配")
    text_keys = recipe.get("text_keys", ["text"])
    text_keys = [text_keys] if isinstance(text_keys, str) else text_keys
    if text_keys != manifest.get("text_keys"):
        errors.append("manifest.text_keys 与本次文本字段不匹配")
    if "media_keys" in workload and workload["media_keys"] != manifest.get("media_keys"):
        errors.append("manifest.media_keys 与本次媒体字段不匹配")
    if workload.get("media_root") and Path(workload["media_root"]).resolve() != Path(manifest["media_root"]).resolve():
        errors.append("manifest.media_root 与本次媒体根目录不匹配")
    if workload.get("tokenizer"):
        measured = (manifest.get("tokenizer") or {}).get("path")
        if not measured or Path(measured).resolve() != Path(workload["tokenizer"]).resolve():
            errors.append("manifest.tokenizer 与本次 tokenizer 不匹配")
    return errors


def verify_manifest(manifest, check=lambda: None):
    errors = []
    if not isinstance(manifest, dict) or not manifest.get("files"):
        return ["manifest 不含文件 Hash，无法证明输入完整性"]
    try:
        for key in ("path", "media_root"):
            if not isinstance(manifest[key], str) or not Path(manifest[key]).is_absolute():
                raise ValueError(f"{key} 必须为绝对路径")
        for key in ("text_keys", "data_files"):
            if not isinstance(manifest[key], list) or not all(isinstance(v, str) for v in manifest[key]):
                raise ValueError(f"{key} 必须为字符串列表")
        if not manifest["data_files"] or not isinstance(manifest.get("media_keys"), dict):
            raise ValueError("缺少 data_files 或 media_keys")
        for key, value in manifest.items():
            if key.startswith("input_") and value is not None:
                _number(value, key, 0, key in ("input_records", "input_images", "input_tokens", "input_pixels"))
        if not isinstance(manifest["files"], list):
            raise ValueError("files 必须为列表")
        tokenizer = manifest.get("tokenizer") or {}
        if tokenizer and (
            not isinstance(tokenizer, dict)
            or not isinstance(tokenizer.get("path"), str)
            or not isinstance(tokenizer.get("files"), list)
        ):
            raise ValueError("tokenizer 缺少路径或文件清单")
        for entry in manifest["files"] + tokenizer.get("files", []):
            if not isinstance(entry["path"], str) or not Path(entry["path"]).is_absolute():
                raise ValueError("文件路径必须为绝对路径")
            digest = entry["sha256"]
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("文件 Hash 必须为 SHA-256")
        for entry in manifest["files"]:
            _number(entry["bytes"], "文件 bytes", 0, True)
        canonical(manifest)
    except (KeyError, TypeError, ValueError) as exc:
        return [f"manifest 结构无效：{exc}"]
    if not manifest.get("workload_sha256"):
        errors.append("manifest 缺少工作量完整性摘要，请重新生成 manifest")
    elif manifest["workload_sha256"] != workload_fingerprint(manifest):
        errors.append("manifest 工作量元数据或统计口径已变化")
    content = [{"bytes": entry["bytes"], "sha256": entry["sha256"]} for entry in manifest["files"]]
    if manifest.get("dataset_sha256") != fingerprint(content):
        errors.append("manifest 数据集摘要与文件清单不一致")
    try:
        actual_files = sorted(str(p.resolve()) for p in data_files(manifest["path"]))
    except (ConfigError, OSError) as exc:
        errors.append(str(exc))
        actual_files = []
    if actual_files != sorted(manifest["data_files"]):
        errors.append("输入目录的数据文件集合已变化")
    if not set(manifest["data_files"]).issubset(entry["path"] for entry in manifest["files"]):
        errors.append("manifest 数据文件未全部登记 Hash")
    for entry in manifest["files"]:
        check()
        path = Path(entry["path"])
        if not path.is_file():
            errors.append(f"输入文件缺失：{path}")
        elif path.stat().st_size != entry["bytes"] or file_sha256(path, check) != entry["sha256"]:
            errors.append(f"输入文件已变化：{path}")
    tokenizer = manifest.get("tokenizer") or {}
    if tokenizer:
        current = sorted(str(p.resolve()) for p in Path(tokenizer["path"]).rglob("*") if p.is_file())
        if current != sorted(entry["path"] for entry in tokenizer.get("files", [])):
            errors.append("参考 tokenizer 文件集合已变化")
        for entry in tokenizer.get("files", []):
            check()
            if not Path(entry["path"]).is_file() or file_sha256(entry["path"], check) != entry["sha256"]:
                errors.append(f"参考 tokenizer 文件已变化：{entry['path']}")
    return errors


def normalize(value, exclude=(), digits=6, prefix=""):
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("输出包含 NaN 或 Infinity")
        return float(format(value, f".{digits}g"))
    if isinstance(value, dict):
        return {
            k: normalize(v, exclude, digits, f"{prefix}{k}.")
            for k, v in sorted(value.items())
            if f"{prefix}{k}" not in exclude
        }
    if isinstance(value, list):
        return [normalize(v, exclude, digits, prefix) for v in value]
    return value


def in_stats_range(value, limits):
    """多媒体 stats 列表按 all 校验；空媒体与核心 all Filter 的保留语义一致。"""
    if isinstance(value, list):
        return all(in_stats_range(item, limits) for item in value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    return (limits[0] is None or value >= limits[0]) and (limits[1] is None or value <= limits[1])


def output_digest(path, validation, scratch, check=lambda: None):
    """SQLite 外部排序控制内存；保留重复记录，不用 XOR 等易抵消的 Hash。"""
    scratch = Path(scratch)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(scratch)
    count, failures = 0, []
    digest = hashlib.sha256()
    try:
        connection.execute("DROP TABLE IF EXISTS rows")
        connection.execute("CREATE TABLE rows (id TEXT, body TEXT)")
        connection.execute("CREATE INDEX row_order ON rows(id, body)")
        id_key = validation.get("id_key")
        include = validation.get("include_fields")
        for row in records(path, check):
            count += 1
            for key in validation.get("required_fields", []):
                if field(row, key) is None and len(failures) < 20:
                    failures.append(f"第 {count} 行缺少字段 {key}")
            for key, limits in validation.get("stats_ranges", {}).items():
                value = field(row, key)
                if not in_stats_range(value, limits) and len(failures) < 20:
                    failures.append(f"第 {count} 行字段 {key} 不在允许区间")
            normalized = normalize(row, validation.get("exclude_fields", []), validation.get("float_digits", 6))
            if include:
                normalized = {key: field(normalized, key) for key in include}
            artifacts = {
                key: artifact_signature(
                    field(row, key, []), Path(path) if Path(path).is_dir() else Path(path).parent, check
                )
                for key in validation.get("artifact_fields", [])
            }
            # 即使排除了随运行变化的产物路径，内容 Hash 仍必须参与黄金比较。
            body = canonical({"record": normalized, "artifacts": artifacts}) if artifacts else canonical(normalized)
            identity = field(row, id_key) if id_key else None
            if id_key and identity is None and len(failures) < 20:
                failures.append(f"第 {count} 行缺少 ID：{id_key}")
            connection.execute("INSERT INTO rows VALUES (?, ?)", (canonical(identity) if id_key else body, body))
        connection.commit()
        if id_key and validation.get("unique_ids", True):
            if connection.execute("SELECT 1 FROM rows GROUP BY id HAVING COUNT(*) > 1 LIMIT 1").fetchone():
                failures.append("输出包含重复 ID")
        for (body,) in connection.execute("SELECT body FROM rows ORDER BY id, body"):
            check()
            digest.update(body.encode("utf-8") + b"\n")
    finally:
        connection.close()
    return {"output_records": count, "output_hash": digest.hexdigest(), "errors": failures}


def validate_output(path, input_manifest, validation, run_dir, check=lambda: None, scratch_dir=None):
    """排序/成员关系数据库只放本地临时目录；共享 S3 挂载不保证 SQLite 的锁与随机写语义。"""
    import tempfile

    try:
        with tempfile.TemporaryDirectory(prefix="dj-validation-", dir=scratch_dir) as scratch:
            return _validate_output(path, input_manifest, validation, run_dir, Path(scratch), check)
    except sqlite3.OperationalError as exc:
        # 空间耗尽单独分类，保留原始错误链；其余 SQLite 错误照原样上抛。
        if "disk" in str(exc).lower() or "full" in str(exc).lower():
            raise DiskCapacityShortfall(f"校验 SQLite 空间不足：{exc}") from exc
        raise


def validate_visible_output(
    path,
    input_manifest,
    validation,
    run_dir,
    check=lambda: None,
    scratch_dir=None,
    timeout_s=0,
    poll_s=2,
    log_output_records=None,
):
    """共享挂载可见性延迟时重做完整校验；只限制重试窗口，单次扫描仍受全局截止保护。"""
    if not timeout_s:
        return validate_output(path, input_manifest, validation, run_dir, check, scratch_dir)
    from .execution import DeadlineExceeded

    validate_rules(validation)
    _number(timeout_s, "output_visibility_timeout_s", 0)
    _number(poll_s, "output_visibility_poll_s", 0.01)
    started = time.monotonic()
    evidence = Path(run_dir) / "output_visibility.jsonl"
    attempt = 0

    def finish(outcome, passed):
        if not passed:
            outcome["correctness_passed"] = outcome["golden_verified"] = outcome["semantic_verified"] = False
            outcome["correctness_detail"].append("导出可见性重试窗口耗尽；保留失败，不放宽正确性规则")
        outcome["output_visibility"] = {
            "attempts": attempt,
            "elapsed_s": time.monotonic() - started,
            "timeout_s": timeout_s,
            "poll_s": poll_s,
            "timed_out": not passed,
            "evidence": str(evidence),
            "scope": (
                "post_process_validation_not_operator_timing; full_validation_each_attempt; "
                "metadata_stability_not_content_proof"
            ),
        }
        return outcome

    def snapshot():
        check()
        root = Path(path)
        if not root.exists():
            return {"exists": False, "files": []}
        files = []
        for source in data_files(root):
            check()
            stat = source.stat()
            files.append({"path": str(source), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        return {"exists": True, "files": files}

    def write_evidence(event, accepted=False, matches_log=None):
        entry = {
            "event": event,
            "attempt": attempt,
            "observed_at": time.time(),
            "elapsed_s": time.monotonic() - started,
            "before": before,
            "after": after,
            "error": error,
            "output_records": outcome.get("output_records"),
            "output_hash": outcome.get("output_hash"),
            "correctness_passed": outcome.get("correctness_passed"),
            "correctness_detail": outcome["correctness_detail"],
            "matches_export_log": matches_log,
            "accepted": accepted,
        }
        with evidence.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            stream.flush()

    while True:
        check()
        attempt += 1
        before = after = None
        error = None
        outcome = {
            "correctness_passed": False,
            "golden_verified": False,
            "semantic_verified": False,
            "correctness_detail": [],
        }
        write_evidence("started")
        try:
            before = snapshot()
            write_evidence("snapshot")
            if not before["exists"]:
                raise FileNotFoundError(f"导出路径尚不可见：{path}")
            outcome = validate_output(path, input_manifest, validation, run_dir, check, scratch_dir)
            after = snapshot()
            if before != after:
                outcome["correctness_passed"] = outcome["golden_verified"] = outcome["semantic_verified"] = False
                outcome["correctness_detail"].append("校验期间输出文件集合或元数据变化；不能证明读取了完整稳定输出")
        except (DeadlineExceeded, KeyboardInterrupt) as exc:
            error = f"{type(exc).__name__}: {exc}"
            outcome["correctness_passed"] = outcome["golden_verified"] = outcome["semantic_verified"] = False
            outcome["correctness_detail"].append(error)
            try:
                write_evidence("interrupted")
            except OSError:
                # 不能因为审计文件写入失败吞掉硬截止；started/snapshot 记录仍可供核查。
                pass
            raise
        except (OSError, ConfigError, json.JSONDecodeError, UnicodeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            outcome["correctness_passed"] = outcome["golden_verified"] = outcome["semantic_verified"] = False
            outcome["correctness_detail"].append(error)
        matches_log = log_output_records is None or outcome.get("output_records") == log_output_records
        if not matches_log:
            outcome["correctness_detail"].append("实际可读行数与导出日志不符；不能以日志替代输出校验")
        passed = outcome.get("correctness_passed") is True and matches_log and before == after and after is not None
        elapsed = time.monotonic() - started
        write_evidence("finished", passed, matches_log)
        if passed or elapsed >= timeout_s:
            return finish(outcome, passed)
        until = min(started + timeout_s, time.monotonic() + poll_s)
        while time.monotonic() < until:
            check()
            time.sleep(min(0.25, max(0, until - time.monotonic())))
        # 等待消耗了剩余窗口时不得再启动一次完整扫描。
        if time.monotonic() - started >= timeout_s:
            return finish(outcome, False)


def _validate_output(path, input_manifest, validation, run_dir, scratch, check):
    validate_rules(validation)
    outcome = output_digest(path, validation, scratch / "validation.sqlite", check)
    outcome["validation_storage_scope"] = "local_ephemeral_sqlite; inputs_outputs_and_hashes_retained"
    errors = outcome.pop("errors")
    actual, total = outcome["output_records"], input_manifest.get("input_records")
    kind = validation.get("kind")
    if kind not in (None, "mapper", "filter", "deduplicator", "selector", "pipeline", "noop"):
        errors.append(f"未知校验类型：{kind}")
    multiplier = validation.get("expected_record_multiplier", 1)
    if (
        (kind in ("mapper", "noop") or "expected_record_multiplier" in validation)
        and total is not None
        and actual != total * multiplier
    ):
        errors.append(f"输出行数 {actual} 与预期 {total * multiplier} 不一致")
    if kind in ("filter", "deduplicator", "selector") and total is not None and actual > total:
        errors.append("输出行数超过输入")
    for key, ok in (
        ("expected_records", lambda n: actual == n),
        ("min_records", lambda n: actual >= n),
        ("max_records", lambda n: actual <= n),
    ):
        if key in validation and not ok(validation[key]):
            errors.append(f"输出记录数不满足 {key}={validation[key]}")
    expected_hash = validation.get("expected_hash")
    if validation.get("golden"):
        gold = output_digest(validation["golden"], validation, scratch / "golden.sqlite", check)
        if expected_hash and expected_hash != gold["output_hash"]:
            errors.append("黄金文件 Hash 与固定 expected_hash 不一致")
        expected_hash = expected_hash or gold["output_hash"]
        errors.extend(f"黄金结果：{error}" for error in gold["errors"])
    if kind == "noop" and not expected_hash:
        gold = output_digest(input_manifest["path"], validation, scratch / "input.sqlite", check)
        expected_hash = gold["output_hash"]
        errors.extend(gold["errors"])
    if expected_hash and expected_hash != outcome["output_hash"]:
        errors.append("规范化输出 Hash 与黄金结果不一致")
    unique_fields = validation.get("unique_fields")
    if unique_fields:
        connection = sqlite3.connect(scratch / "uniqueness.sqlite")
        try:
            connection.execute("CREATE TABLE IF NOT EXISTS entries (value TEXT PRIMARY KEY)")
            connection.execute("DELETE FROM entries")
            for row in records(path, check):
                value = canonical([field(row, key) for key in unique_fields])
                try:
                    connection.execute("INSERT INTO entries VALUES (?)", (value,))
                except sqlite3.IntegrityError:
                    errors.append("去重结果仍含重复字段值")
                    break
        finally:
            connection.close()
    selector_validated = False
    if validation.get("topk"):
        import heapq

        spec = validation["topk"]
        k, key = spec["k"], spec["field"]
        largest = spec.get("reverse", True)
        expected = (heapq.nlargest if largest else heapq.nsmallest)(
            k, (field(r, key) for r in records(input_manifest["path"], check))
        )
        observed = sorted((field(r, key) for r in records(path, check)), reverse=largest)
        selector_validated = observed == expected
        if not selector_validated:
            errors.append("Top-K 输出不匹配输入的最大 K 个值")
    if validation.get("frequency"):
        from collections import Counter

        spec = validation["frequency"]
        counts = Counter(canonical(field(row, spec["field"])) for row in records(input_manifest["path"], check))
        selected = dict(
            sorted(counts.items(), key=lambda item: item[1], reverse=spec.get("reverse", True))[: spec["k"]]
        )
        observed = Counter(canonical(field(row, spec["field"])) for row in records(path, check))
        selector_validated = observed == selected
        if not selector_validated:
            errors.append("频次选择结果未恰好保留所选字段值的全部输入记录")
    if kind in ("filter", "deduplicator", "selector"):
        errors.extend(validate_record_subset(path, input_manifest, validation, scratch, check))
    semantic, duplicate_recall = False, None
    if validation.get("filter_reference") or validation.get("duplicate_pairs"):
        semantic, duplicate_recall, detail = validate_membership(path, input_manifest, validation, scratch, check)
        errors.extend(detail)
    artifact_files = []
    for row in records(path, check) if validation.get("artifact_fields") else ():
        for key in validation["artifact_fields"]:
            values = field(row, key, [])
            for value in media_leaves(values):
                artifact = Path(value)
                if not artifact.is_absolute():
                    artifact = (Path(path) if Path(path).is_dir() else Path(path).parent) / artifact
                artifact = artifact.resolve()
                if not artifact.is_relative_to((Path(run_dir) / "artifacts").resolve()) or not artifact.is_file():
                    errors.append(f"产物缺失或未隔离：{value}")
                else:
                    entry = {
                        "path": str(artifact.relative_to(Path(run_dir).resolve())),
                        "sha256": file_sha256(artifact, check),
                        "bytes": artifact.stat().st_size,
                        "field": key,
                    }
                    modality = validation.get("artifact_modalities", {}).get(key)
                    if modality:
                        entry["probe"] = probe_media_file(artifact, modality, check)
                    artifact_files.append(entry)
    for relative, expected in validation.get("artifact_hashes", {}).items():
        artifact = (Path(run_dir) / "artifacts" / relative).resolve()
        if not artifact.is_relative_to((Path(run_dir) / "artifacts").resolve()):
            raise ConfigError("artifact_hashes 路径越界")
        if not artifact.is_file() or file_sha256(artifact, check) != expected:
            errors.append(f"媒体产物 Hash 不一致：{relative}")
    specified = bool(validation)
    outcome.update(
        {
            "correctness_passed": not errors if specified else None,
            "correctness_detail": errors or (["校验通过"] if specified else ["未配置正确性规则"]),
            "golden_verified": bool(expected_hash) and not errors,
            "semantic_verified": bool(expected_hash or selector_validated or semantic) and not errors,
            "duplicate_pair_recall": duplicate_recall,
            "duplicate_pairs_scope": (
                (
                    "complete_connected_components"
                    if validation.get("duplicate_pairs_complete")
                    else "partial_pairs_not_complete_correctness"
                )
                if validation.get("duplicate_pairs")
                else None
            ),
            "artifact_files": artifact_files,
            "output_artifact_count": len(artifact_files),
            "output_artifact_bytes": sum(e["bytes"] for e in artifact_files),
            "output_media_seconds": (
                sum(e.get("probe", {}).get("duration_seconds", 0) for e in artifact_files)
                if any("duration_seconds" in e.get("probe", {}) for e in artifact_files)
                else None
            ),
            "retention_ratio": actual / total if total else None,
            "filtered_records": total - actual if total is not None and kind in ("filter", "deduplicator") else None,
            "error_records": None,
            "skipped_records": None,
        }
    )
    return outcome


def validate_record_subset(path, manifest, validation, run_dir, check):
    """用磁盘多重集合校验内容归属，防止伪造记录或重复输出蒙混通过。"""
    connection = sqlite3.connect(Path(run_dir) / "subset.sqlite")
    excluded = list(validation.get("exclude_fields", [])) + ["__dj__stats__"] + INTERNAL_HASH_FIELDS

    def body(row):
        value = normalize(row, excluded, validation.get("float_digits", 6))
        for keys in manifest.get("media_keys", {}).values():
            for key in keys:
                target = value
                parts = [key] if key in value else key.split(".")
                for part in parts[:-1]:
                    target = target.get(part, {}) if isinstance(target, dict) else {}
                if isinstance(target, dict) and parts[-1] in target:

                    def absolute(item):
                        if isinstance(item, list):
                            return [absolute(v) for v in item]
                        if not isinstance(item, (str, os.PathLike)):
                            raise ValueError(
                                f"输出记录的媒体字段 {key} 含非路径标量（类型 {type(item).__name__}），无法做归属校验"
                            )
                        p = Path(item)
                        return str((Path(manifest["media_root"]) / p).resolve())

                    target[parts[-1]] = absolute(target[parts[-1]])
        return canonical(value)

    try:
        connection.execute("DROP TABLE IF EXISTS source")
        connection.execute("CREATE TABLE source (body TEXT PRIMARY KEY, n INTEGER)")
        try:
            for row in records(manifest["path"], check):
                connection.execute(
                    "INSERT INTO source VALUES (?, 1) ON CONFLICT(body) DO UPDATE SET n=n+1", (body(row),)
                )
            for row in records(path, check):
                changed = connection.execute("UPDATE source SET n=n-1 WHERE body=? AND n>0", (body(row),)).rowcount
                if not changed:
                    return ["输出记录内容不属于输入，或相同记录重复输出超过输入次数"]
        except ValueError as exc:
            return [str(exc)]
        return []
    finally:
        connection.close()


def validate_membership(path, manifest, validation, run_dir, check):
    errors, id_key = [], validation["id_key"]
    connection = sqlite3.connect(Path(run_dir) / "membership.sqlite")
    interrupted = []

    def progress():
        try:
            check()
            return 0
        except BaseException as exc:
            interrupted.append(exc)
            return 1

    connection.set_progress_handler(progress, 10000)
    try:
        for table in ("source", "output", "reference"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
            connection.execute(f"CREATE TABLE {table} (id TEXT PRIMARY KEY)")
        for table, source in (("source", manifest["path"]), ("output", path)):
            for row in records(source, check):
                identity = field(row, id_key)
                if identity is None:
                    raise ConfigError("语义校验输入与输出均须含 ID")
                try:
                    connection.execute(f"INSERT INTO {table} VALUES (?)", (canonical(identity),))
                except sqlite3.IntegrityError:
                    errors.append(f"{table} 存在重复 ID")
                    return False, None, errors
        if connection.execute("SELECT id FROM output EXCEPT SELECT id FROM source LIMIT 1").fetchone():
            errors.append("输出包含不属于输入的 ID")
        if validation.get("filter_reference"):
            if not validation.get("stats_ranges"):
                raise ConfigError("filter_reference 需要 stats_ranges 定义保留条件")
            for row in records(validation["filter_reference"], check):
                identity = canonical(field(row, id_key))
                connection.execute("INSERT INTO reference VALUES (?)", (identity,))
                keep = True
                for key, limits in validation["stats_ranges"].items():
                    value = field(row, key)
                    if not in_stats_range(value, [None, None]):
                        raise ConfigError(f"完整 stats 参考缺失数值或数值列表字段：{key}")
                    keep = keep and in_stats_range(value, limits)
                observed = connection.execute("SELECT 1 FROM output WHERE id=?", (identity,)).fetchone() is not None
                if keep != observed and len(errors) < 20:
                    errors.append(f"保留/过滤集合与完整 stats 阈值不一致：{identity}")
            for left, right in (("source", "reference"), ("reference", "source")):
                if connection.execute(f"SELECT id FROM {left} EXCEPT SELECT id FROM {right} LIMIT 1").fetchone():
                    errors.append("完整 stats 参考未恰好覆盖全部输入 ID")
        recall = None
        if validation.get("duplicate_pairs"):
            for table in ("components", "pairs", "clusters"):
                connection.execute(f"DROP TABLE IF EXISTS {table}")
            connection.execute("CREATE TABLE components (id TEXT PRIMARY KEY, parent TEXT NOT NULL)")
            connection.execute("CREATE TABLE pairs (a TEXT, b TEXT, PRIMARY KEY(a, b))")

            def find(identity):
                trail = []
                while True:
                    check()
                    parent = connection.execute("SELECT parent FROM components WHERE id=?", (identity,)).fetchone()[0]
                    if parent == identity:
                        break
                    trail.append(identity)
                    identity = parent
                connection.executemany(
                    "UPDATE components SET parent=? WHERE id=?", ((identity, item) for item in trail)
                )
                return identity

            for pair in records(validation["duplicate_pairs"], check):
                if any(side not in pair or pair[side] is None for side in ("left", "right")):
                    raise ConfigError("重复对必须包含非空 left 和 right ID")
                ids = sorted(canonical(pair[side]) for side in ("left", "right"))
                if ids[0] == ids[1] or any(
                    not connection.execute("SELECT 1 FROM source WHERE id=?", (i,)).fetchone() for i in ids
                ):
                    raise ConfigError("重复对必须引用两个不同的输入 ID")
                connection.execute("INSERT OR IGNORE INTO pairs VALUES (?, ?)", ids)
                connection.executemany("INSERT OR IGNORE INTO components VALUES (?, ?)", ((i, i) for i in ids))
                a, b = sorted(find(i) for i in ids)
                if a != b:
                    connection.execute("UPDATE components SET parent=? WHERE id=?", (a, b))
            for (identity,) in connection.execute("SELECT id FROM components"):
                root = find(identity)
                connection.execute("UPDATE components SET parent=? WHERE id=?", (root, identity))
            connection.execute(
                "CREATE TABLE clusters AS SELECT c.parent, COUNT(o.id) AS kept "
                "FROM components c LEFT JOIN output o ON c.id=o.id GROUP BY c.parent"
            )
            if connection.execute("SELECT 1 FROM clusters WHERE kept=0 LIMIT 1").fetchone():
                errors.append("重复组被全部删除，至少应保留一个代表样本")
            total, detected = 0, 0
            query = (
                "SELECT o1.id, o2.id, k.kept FROM pairs p JOIN components c ON c.id=p.a "
                "JOIN clusters k ON k.parent=c.parent LEFT JOIN output o1 ON o1.id=p.a "
                "LEFT JOIN output o2 ON o2.id=p.b"
            )
            for left, right, kept in connection.execute(query):
                check()
                total += 1
                detected += kept > 0 and (left is None or right is None)
            recall = detected / total if total else None
            if recall is None or recall < validation.get("min_duplicate_recall", 1.0):
                errors.append("重复对召回不足或夹具为空")
            if validation.get("duplicate_pairs_complete"):
                if connection.execute(
                    "SELECT id FROM source EXCEPT SELECT id FROM components " "EXCEPT SELECT id FROM output LIMIT 1"
                ).fetchone():
                    errors.append("完整重复夹具中的独有样本被误删")
                if (
                    validation.get("min_duplicate_recall", 1.0) == 1
                    and connection.execute("SELECT 1 FROM clusters WHERE kept<>1 LIMIT 1").fetchone()
                ):
                    errors.append("完整重复组未恰好保留一个代表样本")
        complete = bool(validation.get("filter_reference") or validation.get("duplicate_pairs_complete"))
        return not errors and complete, recall, errors
    except sqlite3.OperationalError:
        if interrupted:
            raise interrupted[0]
        raise
    finally:
        connection.close()
