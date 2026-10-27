"""版本化算子目录及可编辑模板；生成和预览均不导入核心算子或下载模型。"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .config import ConfigError
from .data import INTERNAL_HASH_FIELDS

# 参数来自当前构造器；阈值是标定起点，不宣称已在正式数据上冻结。
_SPECS = [
    ("punctuation_normalization_mapper", "text", 1, True, {}, "标点规范化"),
    ("fix_unicode_mapper", "text", 1, False, {}, "Unicode 修复"),
    ("whitespace_normalization_mapper", "text", 1, True, {}, "空白规范化"),
    ("clean_email_mapper", "text", 1, True, {}, "邮箱清洗"),
    ("clean_links_mapper", "text", 1, True, {}, "链接清洗"),
    ("language_id_score_filter", "text", 1, True, {"lang": "en", "min_score": 0.8}, "预下载 fastText 并登记模型 Hash"),
    (
        "character_repetition_filter",
        "text",
        1,
        False,
        {"rep_len": 10, "min_ratio": 0.0, "max_ratio": 0.5},
        "字符重复度",
    ),
    (
        "alphanumeric_filter",
        "text",
        1,
        False,
        {"tokenization": False, "min_ratio": 0.25, "max_ratio": 1.0},
        "字母数字比例",
    ),
    (
        "perplexity_filter",
        "text",
        1,
        False,
        {"lang": "en", "min_ppl": 0, "max_ppl": 1500},
        "预下载 KenLM 和 SentencePiece 并登记 Hash",
    ),
    (
        "word_repetition_filter",
        "text",
        1,
        False,
        {"lang": "en", "tokenization": False, "rep_len": 10, "min_ratio": 0.0, "max_ratio": 0.5},
        "词重复度",
    ),
    (
        "flagged_words_filter",
        "text",
        1,
        False,
        {"lang": "en", "tokenization": False, "min_ratio": 0.0, "max_ratio": 0.045, "use_words_aug": False},
        "冻结内置或自定义词表 Hash",
    ),
    ("maximum_line_length_filter", "text", 1, False, {"min_len": 10, "max_len": 100000}, "最大行长"),
    (
        "words_num_filter",
        "text",
        1,
        False,
        {"lang": "en", "tokenization": False, "min_num": 10, "max_num": 100000},
        "词数",
    ),
    ("average_line_length_filter", "text", 1, False, {"min_len": 10, "max_len": 100000}, "平均行长"),
    ("special_characters_filter", "text", 1, True, {"min_ratio": 0.0, "max_ratio": 0.25}, "特殊字符比例"),
    ("text_length_filter", "text", 1, True, {"min_len": 10, "max_len": 1000000}, "文本长度"),
    (
        "token_num_filter",
        "text",
        1,
        True,
        {"hf_tokenizer": "${DJ_BENCH_MODELS}/pythia-6.9b-deduped", "min_num": 10, "max_num": 100000},
        "参考 EleutherAI/pythia-6.9b-deduped 的固定本地快照",
    ),
    (
        "document_simhash_deduplicator",
        "text",
        1,
        False,
        {"tokenization": "space", "window_size": 6, "num_blocks": 6, "hamming_distance": 4, "lowercase": True},
        "无 Ray 对应实现；全局去重段为串行",
    ),
    (
        "document_deduplicator",
        "text",
        1,
        True,
        {"lowercase": False, "ignore_non_character": False},
        "真实文本及已知重复对；不能复制放大后当作自然重复率",
    ),
    (
        "document_minhash_deduplicator",
        "text",
        1,
        True,
        {
            "tokenization": "space",
            "window_size": 5,
            "num_permutations": 256,
            "jaccard_threshold": 0.7,
            "lowercase": True,
        },
        "MinHash LSH；全局去重段限制扩展",
    ),
    (
        "image_shape_filter",
        "image",
        1,
        True,
        {"min_width": 256, "min_height": 256, "max_width": 8192, "max_height": 8192, "any_or_all": "all"},
        "图片解码和分辨率",
    ),
    (
        "image_size_filter",
        "image",
        1,
        True,
        {"min_size": "1KB", "max_size": "20MB", "any_or_all": "all"},
        "图片文件大小",
    ),
    (
        "image_blur_mapper",
        "image",
        1,
        False,
        {"p": 1.0, "blur_type": "gaussian", "radius": 2, "save_dir": "${ARTIFACTS_DIR}"},
        "固定概率 1；独立产物目录和内容 Hash",
    ),
    (
        "image_deduplicator",
        "image",
        1,
        False,
        {"method": "phash", "consider_text": False},
        "当前是感知 Hash 去重，不是媒体文件字节精确去重",
    ),
    (
        "audio_duration_filter",
        "audio",
        1,
        False,
        {"min_duration": 1, "max_duration": 600, "any_or_all": "all"},
        "依赖音频解码及 torchcodec 等本地组件",
    ),
    (
        "audio_nmf_snr_filter",
        "audio",
        1,
        False,
        {"min_snr": 0, "max_snr": 100, "nmf_iter_num": 500, "any_or_all": "all"},
        "NMF 信噪比；固定迭代数，复核随机性",
    ),
    (
        "video_duration_filter",
        "video",
        1,
        False,
        {"min_duration": 1, "max_duration": 600, "any_or_all": "all", "video_backend": "ffmpeg"},
        "FFmpeg 解码时长",
    ),
    (
        "video_resolution_filter",
        "video",
        1,
        False,
        {"min_width": 256, "min_height": 256, "max_width": 8192, "max_height": 8192, "any_or_all": "all"},
        "视频分辨率",
    ),
    (
        "video_split_by_key_frame_mapper",
        "video",
        1,
        False,
        {
            "keep_original_sample": False,
            "save_dir": "${ARTIFACTS_DIR}",
            "video_backend": "ffmpeg",
            "ffmpeg_extra_args": "-c copy",
            "output_format": "path",
            "save_field": "split_videos",
            "legacy_split_by_text_token": False,
        },
        "源码没有关键帧阈值参数；关键帧取决于输入编码；输出可为嵌套列表",
    ),
    (
        "video_nsfw_filter",
        "video",
        1,
        False,
        {
            "hf_nsfw_model": "${DJ_BENCH_MODELS}/nsfw_image_detection",
            "trust_remote_code": False,
            "min_score": 0.0,
            "max_score": 0.5,
            "frame_sampling_method": "uniform",
            "frame_num": 3,
            "reduce_mode": "avg",
            "any_or_all": "all",
            "video_backend": "av",
            "accelerator": "cuda",
            "num_gpus": 1,
            "batch_size": 8,
        },
        "单卡 GPU；锁定 Falconsai/nsfw_image_detection 快照",
    ),
    ("clean_copyright_mapper", "text", 2, False, {}, "含版权文件头的代码文本"),
    ("clean_html_mapper", "text", 2, False, {}, "真实 HTML 标记文本"),
    ("remove_header_mapper", "text", 2, False, {"drop_no_head": True}, "带导言区的 LaTeX 源码"),
    (
        "remove_comments_mapper",
        "text",
        2,
        False,
        {"doc_type": "tex", "inline": True, "multiline": True},
        "含注释的 LaTeX 源码",
    ),
    ("remove_bibliography_mapper", "text", 2, False, {}, "含参考文献的 LaTeX 源码"),
    ("expand_macro_mapper", "text", 2, False, {}, "含宏定义的 LaTeX 源码"),
    (
        "remove_table_text_mapper",
        "text",
        2,
        False,
        {"min_col": 2, "max_col": 20},
        "源码匹配空格/制表符分列文本，不是 HTML DOM 表格解析",
    ),
    (
        "stopwords_filter",
        "text",
        2,
        False,
        {"lang": "en", "tokenization": False, "min_ratio": 0.3, "max_ratio": 1.0, "use_words_aug": False},
        "冻结停用词表 Hash",
    ),
    (
        "image_aesthetics_filter",
        "image",
        2,
        False,
        {
            "hf_scorer_model": "${DJ_BENCH_MODELS}/aesthetics-predictor",
            "trust_remote_code": False,
            "min_score": 0.5,
            "max_score": 1.0,
            "any_or_all": "all",
            "accelerator": "cuda",
            "num_gpus": 1,
            "batch_size": 8,
        },
        "固定美学模型快照",
    ),
    (
        "image_captioning_mapper",
        "image",
        2,
        False,
        {
            "hf_img2seq": "${DJ_BENCH_MODELS}/blip2-opt-2.7b",
            "trust_remote_code": False,
            "caption_num": 1,
            "keep_original_sample": False,
            "gpu_batch_size": 8,
            "accelerator": "cuda",
            "num_gpus": 1,
            "batch_size": 8,
        },
        "固定单候选；检查生成配置确定性及黄金结果",
    ),
    (
        "topk_specified_field_selector",
        "text",
        2,
        False,
        {"field_key": "score", "topk": 1000, "reverse": True},
        "输入提前含 score；预计算不计时；Ray 支持待实测",
    ),
    (
        "frequency_specified_field_selector",
        "text",
        2,
        False,
        {"field_key": "category", "topk": 3, "reverse": True},
        "输入提前含 category；Ray 支持待实测",
    ),
]

RAY_MAPPING = {
    "document_deduplicator": "ray_document_deduplicator",
    "document_minhash_deduplicator": "ray_bts_minhash_deduplicator",
    "image_deduplicator": "ray_image_deduplicator",
}
L2_OPERATORS = (
    "whitespace_normalization_mapper",
    "clean_links_mapper",
    "token_num_filter",
    "language_id_score_filter",
    "document_deduplicator",
    "document_minhash_deduplicator",
)
PIPELINES = {
    "P1": [
        "clean_email_mapper",
        "clean_links_mapper",
        "fix_unicode_mapper",
        "punctuation_normalization_mapper",
        "whitespace_normalization_mapper",
    ],
    "P2": [
        "language_id_score_filter",
        "alphanumeric_filter",
        "character_repetition_filter",
        "word_repetition_filter",
        "special_characters_filter",
        "perplexity_filter",
    ],
    "P3": ["document_deduplicator", "text_length_filter"],
    "P4": ["document_minhash_deduplicator"],
    "P5": ["image_shape_filter", "image_size_filter", "image_aesthetics_filter"],
    "P6": ["image_aesthetics_filter", "image_captioning_mapper"],
    "P7": ["audio_duration_filter", "audio_nmf_snr_filter"],
    "P8": ["video_duration_filter", "video_split_by_key_frame_mapper", "video_nsfw_filter"],
    "P9": ["text_length_filter", "image_shape_filter", "audio_duration_filter", "video_duration_filter"],
}


def catalog():
    result = []
    for name, modality, phase, mvp, params, note in _SPECS:
        kind = name.rsplit("_", 1)[-1]
        ray_name = (
            None if name == "document_simhash_deduplicator" or kind == "selector" else RAY_MAPPING.get(name, name)
        )
        result.append(
            {
                "name": name,
                "modality": modality,
                "kind": kind,
                "phase": phase,
                "mvp": mvp,
                "resource": "gpu" if params.get("accelerator") == "cuda" else "cpu",
                "params": copy.deepcopy(params),
                "status": "Stable",
                "ray_name": ray_name,
                "ray_status": "Beta" if name in RAY_MAPPING else ("待实测" if ray_name else "不提供模板"),
                "notes": note,
                "source": f"data_juicer/ops/{kind}/{name}.py",
            }
        )
    return result


def _operation(entry, executor="default"):
    name = entry["name"] if executor == "default" else entry["ray_name"]
    if not name:
        raise ConfigError(f"{entry['name']} 没有已确认的 Ray 映射")
    params = copy.deepcopy(entry["params"])
    if name == "ray_document_deduplicator":
        params.update(backend="ray_actor", dedup_set_num=4)
    elif name == "ray_bts_minhash_deduplicator":
        params.update(union_find_parallel_num=4, minhash_batch_size=1000)
    elif name == "ray_image_deduplicator":
        params.pop("consider_text", None)
        params["backend"] = "ray_actor"
    return {name: params}


def operator_template(entry, dual=False, level="L1"):
    name, modality, kind = entry["name"], entry["modality"], entry["kind"]
    media_key = {"image": "images", "audio": "audios", "video": "videos"}.get(modality)
    rules = {
        "kind": kind,
        "id_key": "id",
        "golden": f"golden/{name}.jsonl",
        "required_fields": ["id"],
        "exclude_fields": list(INTERNAL_HASH_FIELDS),
        "float_digits": 6,
    }
    if name == "document_deduplicator":
        rules["unique_fields"] = ["text"]
    if name in ("document_simhash_deduplicator", "document_minhash_deduplicator"):
        rules["duplicate_pairs"] = "data/duplicate_pairs.jsonl"
    if name == "image_blur_mapper":
        rules.update(
            artifact_fields=["images"],
            exclude_fields=["images"] + INTERNAL_HASH_FIELDS,
            artifact_modalities={"images": "image"},
            artifact_hashes={},
        )
    if name == "video_split_by_key_frame_mapper":
        rules.update(
            kind="pipeline",
            artifact_fields=["split_videos"],
            artifact_modalities={"split_videos": "video"},
            exclude_fields=["split_videos", "__dj__source_file__"] + INTERNAL_HASH_FIELDS,
        )
    if kind == "selector":
        rule = "topk" if name.startswith("topk_") else "frequency"
        rules[rule] = {
            "field": entry["params"]["field_key"],
            "k": entry["params"]["topk"],
            "reverse": entry["params"].get("reverse", True),
        }
    workload = {
        "metadata": {
            "status": "待提供许可、抽样规则、命中率并在 S 档标定；正式测量至少30秒",
            "operator_notes": entry["notes"],
        }
    }
    if media_key:
        workload.update(media_keys={modality: [media_key]}, probe_media=True)
    else:
        workload["metadata"][
            "reference_tokenizer"
        ] = "EleutherAI/pythia-6.9b-deduped；可设置 workload.tokenizer 为本地快照以实测 tokens"
    suite = {
        "schema_version": 1,
        "name": f"{level}-{name}",
        "level": level,
        "output_dir": f"results/{level}-{name}",
        "recipe": {
            "dataset_path": f"data/{modality}-M.jsonl",
            "text_keys": ["text"],
            "process": [_operation(entry)],
            "auto_op_parallelism": False,
            "adaptive_batch_size": False,
            "use_cache": False,
            "op_fusion": False,
            "open_tracer": False,
            "use_checkpoint": False,
        },
        "matrix": {"concurrency": [1] if entry["resource"] == "gpu" or kind == "selector" else [1, 4, 8, 16]},
        "execution": {
            "warmups": 1,
            "repeats": 5,
            "timeout_s": 1800,
            "offline": True,
            "page_cache_state": "warm",
            "gpu": entry["resource"] == "gpu",
        },
        "environment": {
            "instance_type": None,
            "model_files": {},
            "model_revisions": {},
            "template_status": "需填入硬件、数据与模型身份；未实测",
        },
        "validation": rules,
        "workload": workload,
    }
    domain = {
        "clean_copyright_mapper": "code",
        "clean_html_mapper": "html",
        "remove_table_text_mapper": "tables",
        "remove_header_mapper": "latex",
        "remove_comments_mapper": "latex",
        "remove_bibliography_mapper": "latex",
        "expand_macro_mapper": "latex",
        "topk_specified_field_selector": "scored",
        "frequency_specified_field_selector": "categorized",
    }
    if name in domain:
        suite["recipe"]["dataset_path"] = f"data/{domain[name]}-M.jsonl"
    if dual:
        suite["cases"] = [
            {"name": f"{name}-default", "recipe": {"executor_type": "default"}},
            {
                "name": f"{name}-ray",
                "recipe": {"executor_type": "ray", "process": [_operation(entry, "ray")]},
                "environment": {
                    "implementation_status": entry["ray_status"],
                    "notes": "拓扑需配置 ray_topology_address；远端停止请使用 ray_jobs",
                },
            },
        ]
    return suite


def templates(selection="phase1"):
    entries = catalog()
    by_name = {e["name"]: e for e in entries}
    output = {}
    if selection in ("phase1", "all", "mvp"):
        for entry in entries:
            if selection == "phase1" and entry["phase"] != 1:
                continue
            if selection == "mvp" and not entry["mvp"]:
                continue
            output[entry["name"] + ".yaml"] = operator_template(entry, dual=selection == "mvp")
    if selection == "all":
        for entry in entries:
            if entry["mvp"]:
                suite = operator_template(entry, dual=True)
                suite.update(name=f"MVP-{entry['name']}", output_dir=f"results/MVP-{entry['name']}")
                output[f"MVP-{entry['name']}.yaml"] = suite
    if selection in ("l2", "all"):
        for name in L2_OPERATORS:
            suite = operator_template(by_name[name], dual=True, level="L2")
            suite["matrix"]["concurrency"] = [1, 2, 4, 8, 16]
            suite["environment"]["ray_scaling_notes"] = "在1/2/4/8节点的实际集群分别运行；不能用声明节点数替代拓扑证据"
            output[f"L2-{name}.yaml"] = suite
    if selection in ("l0", "all"):
        for executor in ("default", "ray"):
            suite = operator_template(by_name["whitespace_normalization_mapper"], level="L0")
            suite.update(
                name=f"L0-{executor}",
                output_dir=f"results/L0-{executor}",
                validation={"kind": "noop", "id_key": "id", "exclude_fields": ["__dj__stats__"] + INTERNAL_HASH_FIELDS},
            )
            suite["recipe"].update(process=[], executor_type=executor)
            suite["datasets"] = [{"name": scale, "path": f"data/text-{scale}.jsonl"} for scale in ("S", "M")]
            suite["workload"]["metadata"][
                "operator_notes"
            ] = "空process只测加载导出，不等于并行map调度；冷缓存另配显式before_run，不自动提权"
            output[f"L0-{executor}.yaml"] = suite
    if selection in ("pipelines", "all"):
        for name, ops in PIPELINES.items():
            entry = by_name[ops[0]]
            suite = operator_template(entry, level="L3")
            suite.update(
                name=name,
                output_dir=f"results/{name}",
                validation={
                    "kind": "pipeline",
                    "id_key": "id",
                    "golden": f"golden/{name}.jsonl",
                    "exclude_fields": list(INTERNAL_HASH_FIELDS),
                },
            )
            suite["recipe"]["process"] = [_operation(by_name[op]) for op in ops]
            suite["matrix"]["op_fusion"] = [False, True]
            suite["execution"]["gpu"] = any(by_name[op]["resource"] == "gpu" for op in ops)
            if suite["execution"]["gpu"]:
                suite["matrix"]["concurrency"] = [1]
            suite["cases"] = [
                {
                    "name": f"{name}-{executor}",
                    "recipe": {"executor_type": executor, "process": [_operation(by_name[op], executor) for op in ops]},
                }
                for executor in ("default", "ray")
            ]
            if name == "P8":
                # 保留原视频字段供下游推理，切片单独存放并校验；不是对切片逐一推理。
                suite["validation"].update(
                    artifact_fields=["split_videos"],
                    artifact_modalities={"split_videos": "video"},
                    exclude_fields=["split_videos", "__dj__source_file__"] + INTERNAL_HASH_FIELDS,
                )
            if name == "P9":
                suite["recipe"]["dataset_path"] = "data/multimodal-M.jsonl"
                suite["workload"].update(
                    media_keys={"image": ["images"], "audio": ["audios"], "video": ["videos"]}, probe_media=True
                )
            output[f"{name}.yaml"] = suite
        custom = operator_template(by_name["whitespace_normalization_mapper"], level="L3")
        custom.update(name="P10-custom", output_dir="results/P10-custom")
        custom["workload"]["metadata"][
            "operator_notes"
        ] = "客户自定义模板：替换 process、匹配输入和黄金结果；非已冻结业务Pipeline"
        output["P10-custom.yaml"] = custom
    if selection in ("l4", "all"):
        for hours in (8, 24):
            suite = operator_template(by_name["whitespace_normalization_mapper"], level="L4")
            suite.update(name=f"L4-{hours}h", output_dir=f"results/L4-{hours}h")
            suite["matrix"] = {"concurrency": [1]}
            suite["execution"].update(timeout_s=1800, repeats=5, soak_duration_s=hours * 3600)
            suite["statistics"] = {"rerun_high_cv": False}
            suite["workload"]["metadata"][
                "operator_notes"
            ] = f"累计成功处理进程挂钟达到{hours}h；每轮独立进程，校验和轮间间隙另计；单进程泄漏见 L4-resident 模板。仍受deadline和max_runs限制。"
            output[f"L4-{hours}h.yaml"] = suite
        for hours in (2, 8):
            suite = operator_template(by_name["whitespace_normalization_mapper"], level="L4")
            suite.update(name=f"L4-resident-{hours}h", output_dir=f"results/L4-resident-{hours}h")
            suite["recipe"]["dataset_path"] = f"data/text-resident-{hours}h.jsonl"
            suite["matrix"] = {"concurrency": [1]}
            # 稳态窗口去掉前 20%/后 10%，超时按稳态目标反推并留出启动/导出余量。
            suite["execution"].update(
                warmups=0, repeats=1, timeout_s=int(hours * 3600 / 0.7) + 1800, resident_duration_s=hours * 3600
            )
            suite["statistics"] = {"rerun_high_cv": False}
            suite["workload"]["metadata"][
                "operator_notes"
            ] = f"单个 dj-process 进程常驻处理，稳态窗口需覆盖{hours}h；输入须按实测吞吐放大到足够记录数。判定 RSS/句柄/线程稳态漂移，不作性能基线。"
            output[f"L4-resident-{hours}h.yaml"] = suite
        suite = operator_template(by_name["whitespace_normalization_mapper"], level="L4")
        suite.update(name="L4-fault-recovery", output_dir="results/L4-fault-recovery")
        suite["recipe"]["process"] = [_operation(by_name["whitespace_normalization_mapper"]) for _ in range(3)]
        suite["matrix"] = {"concurrency": [1]}
        suite["execution"].update(timeout_s=1800, repeats=5)
        suite["statistics"] = {"rerun_high_cv": False}
        suite["cases"] = [
            {"name": "kill-restart", "fault": {"signal": "SIGKILL", "after_s": 60}},
            {
                "name": "sigint-checkpoint-resume",
                "recipe": {"use_checkpoint": True},
                "fault": {"signal": "SIGINT", "after_s": 120, "require_checkpoint_resume": True},
            },
        ]
        suite["workload"]["metadata"][
            "operator_notes"
        ] = "幂等算子三连便于复用单算子黄金结果；after_s 须先用无故障 L3 实测时间线后调整到首算子完成之后；故障组不作性能基线。"
        output["L4-fault-recovery.yaml"] = suite
    if not output:
        raise ConfigError(f"未知模板集合：{selection}")
    return output


def write_templates(root, selection="phase1", check=lambda: None):
    root = Path(root)
    values = templates(selection)
    paths = [root / name for name in values]
    if any(path.exists() for path in paths):
        raise ConfigError("模板目标文件已存在；拒绝覆盖，请使用新目录")
    root.mkdir(parents=True, exist_ok=True)
    for path, value in zip(paths, values.values()):
        check()
        with path.open("x", encoding="utf-8") as stream:
            stream.write("# 先替换数据/黄金结果路径，登记模型和硬件身份；--dry-run 只验证静态配置。\n")
            yaml.safe_dump(value, stream, allow_unicode=True, sort_keys=False)
    return paths


def write_fixtures(root, modalities=("text", "image", "audio", "video"), check=lambda: None):
    """生成自制小规模夹具与独立预期值；不启动算子，不将夹具冒充正式数据集。"""
    import json
    import math
    import struct
    import wave

    from .data import build_manifest
    from .execution import atomic_json

    root = Path(root).resolve()
    modalities = tuple(modalities)
    if not modalities or set(modalities) - {"text", "image", "audio", "video"}:
        raise ConfigError("夹具模态仅支持 text/image/audio/video")
    if root.exists():
        raise ConfigError("夹具目标目录已存在，拒绝覆盖")
    if set(modalities) & {"image", "video"}:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ConfigError("图片或视频夹具需要本地 Pillow；可先选择 text,audio，不会自动安装") from exc
    av = None
    if "video" in modalities:
        try:
            import av
        except ImportError as exc:
            raise ConfigError("生成自制视频需要本地 PyAV；可先选择其他模态，不会自动安装") from exc
    check()
    root.mkdir(parents=True)
    paths = []
    metadata = {
        "source": "dj-benchmark deterministic synthetic fixtures",
        "license": "CC0-1.0",
        "purpose": "small_correctness_fixture_not_performance_baseline",
        "golden_source": "independent_expected_values_not_generated_by_operator",
        "version": 1,
    }

    def dump_rows(path, rows):
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                check()
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    for modality in dict.fromkeys(modalities):
        check()
        folder = root / modality
        folder.mkdir()
        params, ranges, reference = {}, {}, None
        if modality == "text":
            pairs = [
                ("  Alpha  Beta  ", "Alpha  Beta"),
                ("A\u00a0B", "A B"),
                ("\u2003中文\u2003", "中文"),
                ("", ""),
                ("Plain", "Plain"),
                ("A\u2009B", "A B"),
            ]
            rows = [{"id": i, "text": pair[0]} for i, pair in enumerate(pairs)]
            golden = [{"id": i, "text": pair[1]} for i, pair in enumerate(pairs)]
            op, kind, includes, media_keys = "whitespace_normalization_mapper", "mapper", ["id", "text"], {}
        else:
            key = {"image": "images", "audio": "audios", "video": "videos"}[modality]
            media_keys = {modality: [key]}
            values = [16, 64, 128] if modality == "image" else [0.25, 1.25, 3.0]
            files = []
            for index, value in enumerate(values):
                check()
                suffix = {"image": ".png", "audio": ".wav", "video": ".mp4"}[modality]
                path = folder / f"media-{index}{suffix}"
                files.append(str(path))
                if modality == "image":
                    Image.new("RGB", (value, value), (30 + index * 40, 70, 120)).save(path)
                elif modality == "audio":
                    rate = 16000
                    samples = (int(8000 * math.sin(2 * math.pi * 440 * n / rate)) for n in range(int(value * rate)))
                    with wave.open(str(path), "wb") as audio:
                        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                        audio.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))
                else:
                    with av.open(str(path), "w") as container:
                        stream = container.add_stream("mpeg4", rate=8)
                        stream.width = stream.height = 64
                        stream.pix_fmt = "yuv420p"
                        stream.codec_context.thread_count = 1
                        for _ in range(int(value * 8)):
                            check()
                            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), (30 + index * 40, 70, 120)))
                            for packet in stream.encode(frame):
                                container.mux(packet)
                        for packet in stream.encode():
                            container.mux(packet)
            memberships = [[0], [1], [2], [], [1, 2], [1, 1]]
            rows = [
                {"id": i, "text": f"fixture-{i}", key: [files[j] for j in indices]}
                for i, indices in enumerate(memberships)
            ]
            op = "image_shape_filter" if modality == "image" else f"{modality}_duration_filter"
            params = {"any_or_all": "all"}
            if modality == "image":
                params.update(min_width=32, max_width=96, min_height=32, max_height=96)
                stats_keys, limits = ["image_width", "image_height"], [32, 96]
            else:
                params.update(min_duration=1, max_duration=2)
                if modality == "video":
                    params["video_backend"] = "av"
                stats_keys, limits = [f"{modality}_duration"], [1, 2]
            reference = [
                {**row, "__dj__stats__": {name: [values[j] for j in memberships[i]] for name in stats_keys}}
                for i, row in enumerate(rows)
            ]
            golden = [reference[i] for i in (1, 3, 5)]
            ranges = {f"__dj__stats__.{name}": limits for name in stats_keys}
            includes = ["id", "text"] + list(ranges)
            kind = "filter"
        source, gold_path = folder / "input.jsonl", folder / "golden.jsonl"
        dump_rows(source, rows)
        dump_rows(gold_path, golden)
        manifest = build_manifest(source, media_keys=media_keys, probe_media=bool(media_keys), check=check)
        manifest["provenance"] = {**metadata, "modality": modality, "expected_keep_ratio": len(golden) / len(rows)}
        atomic_json(folder / "manifest.json", manifest)
        validation = {
            "kind": kind,
            "id_key": "id",
            "golden": str(gold_path),
            "include_fields": includes,
            "required_fields": includes,
            "expected_records": len(golden),
        }
        if reference is not None:
            dump_rows(folder / "reference.jsonl", reference)
            validation.update(filter_reference=str(folder / "reference.jsonl"), stats_ranges=ranges)
        suite = {
            "schema_version": 1,
            "name": f"fixture-{modality}",
            "level": "L1",
            "output_dir": str(folder / "results"),
            "recipe": {"dataset_path": str(source), "text_keys": ["text"], "process": [{op: params}]},
            "matrix": {"concurrency": [1, 2]},
            "execution": {"warmups": 0, "repeats": 1, "timeout_s": 120, "gpu": False, "offline": True},
            "statistics": {"rerun_high_cv": False},
            "validation": validation,
            "workload": {"manifest": str(folder / "manifest.json"), "media_keys": media_keys, "metadata": metadata},
        }
        suite_path = folder / "suite.yaml"
        with suite_path.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(suite, stream, allow_unicode=True, sort_keys=False)
        paths.append(suite_path)
    atomic_json(root / "fixtures.json", {**metadata, "suites": [str(path) for path in paths]})
    return paths
