"""外置 Runner 的离线单元测试；不依赖算子模型或 Ray 集群。"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from dj_benchmark.config import ConfigError, deadline_timestamp, load_suite, render_recipe


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "suite.yaml"
        self.config = {
            "recipe": {"dataset_path": "input.jsonl", "process": [{"clean_email_mapper": None}]},
            "matrix": {"concurrency": [1, 4], "executor_type": ["local", "ray"]},
        }

    def load(self, config=None):
        self.path.write_text(yaml.safe_dump(self.config if config is None else config), encoding="utf-8")
        return load_suite(self.path)

    def test_matrix_isolation_and_stable_ids(self):
        suite = self.load()
        self.assertEqual(len(suite["groups"]), 4)
        self.assertEqual(suite, self.load())
        self.assertFalse(Path(suite["output_dir"]).exists())
        groups = suite["groups"]
        self.assertEqual(groups[0]["recipe"]["executor_type"], "default")
        self.assertEqual(groups[-1]["recipe"]["process"][0]["clean_email_mapper"]["num_proc"], 4)
        groups[0]["recipe"]["process"][0]["clean_email_mapper"]["num_proc"] = 7
        self.assertEqual(groups[1]["recipe"]["process"][0]["clean_email_mapper"]["num_proc"], 1)

    def test_dataset_validation_precedence_and_isolation(self):
        self.config["validation"] = {"kind": "mapper", "id_key": "id", "expected_records": 1}
        self.config["cases"] = [{"name": "case", "validation": {"expected_records": 2}}]
        self.config["datasets"] = [
            {"name": "S", "path": "s.jsonl", "validation": {"golden": "gold-s.jsonl", "expected_records": 3}},
            {"name": "M", "path": "m.jsonl", "validation": {"golden": "gold-m.jsonl"}},
        ]
        groups = self.load()["groups"]
        self.assertEqual(len(groups), 8)
        for group in groups:
            small = group["dataset_name"] == "S"
            self.assertEqual(group["validation"]["expected_records"], 3 if small else 2)
            self.assertEqual(
                group["validation"]["golden"], str(self.root / ("gold-s.jsonl" if small else "gold-m.jsonl"))
            )
            self.assertEqual(group["validation"]["id_key"], "id")
        groups[0]["validation"]["id_key"] = "changed"
        self.assertEqual(groups[1]["validation"]["id_key"], "id")
        self.config["matrix"]["dataset_path"] = ["other.jsonl"]
        with self.assertRaisesRegex(ConfigError, "不能混用"):
            self.load()

    def test_dataset_names_and_validation_are_checked(self):
        for datasets in (
            [{"name": "same"}, {"name": "same"}],
            [{"name": 12}],
            [{"validation": {"expected_records": -1}}],
            [{"validation": {"typo": True}}],
        ):
            self.config["datasets"] = datasets
            with self.subTest(datasets=datasets), self.assertRaises(ConfigError):
                self.load()

    def test_path_and_artifact_isolation(self):
        group = self.load()["groups"][0]
        self.assertEqual(group["recipe"]["dataset_path"], str(self.root / "input.jsonl"))
        group["recipe"]["process"][0]["clean_email_mapper"]["save_dir"] = "/do/not/write"
        rendered = render_recipe(group, self.root / "run")
        self.assertTrue(rendered["process"][0]["clean_email_mapper"]["save_dir"].startswith(str(self.root / "run")))
        self.assertNotEqual(rendered["ds_cache_dir"], render_recipe(group, self.root / "other")["ds_cache_dir"])

    def test_recipe_relative_to_own_file(self):
        sub = self.root / "recipes"
        sub.mkdir()
        (sub / "op.yaml").write_text("dataset_path: data.jsonl\nprocess: [{clean_email_mapper: {}}]\n")
        self.config["recipe"] = "recipes/op.yaml"
        self.assertEqual(self.load()["groups"][0]["recipe"]["dataset_path"], str(sub / "data.jsonl"))

    def test_deadline_requires_timezone(self):
        self.assertGreater(deadline_timestamp("2026-10-22T23:59:00+08:00"), 0)
        for value in ("2026-10-22T23:59:00", "tonight"):
            with self.assertRaises(ConfigError):
                deadline_timestamp(value)

    def test_invalid_configs(self):
        variants = [
            {"matrix": {"np": []}},
            {"typo": True},
            {"execution": {"repeats": 0}},
            {"execution": {"timeout_s": float("nan")}},
            {"execution": {"output_visibility_timeout_s": -1}},
            {"execution": {"output_visibility_timeout_s": float("inf")}},
            {"execution": {"output_visibility_poll_s": 0}},
            {"execution": {"output_visibility_poll_s": True}},
            {"execution": {"command": "echo bad"}},
            {"execution": {"page_cache_state": "cold"}},
            {"execution": {"gpu": "false"}},
            {"execution": {"max_runs": 1}},
            {"recipe": {"process": []}},
            {"matrix": {"np": [1, 1]}},
            {"matrix": {"process.3.missing.x": [1]}},
            {"recipe": {"process": [{"one": {}, "two": {}}]}},
        ]
        for patch in variants:
            with self.subTest(patch=patch), self.assertRaises(ConfigError):
                config = copy.deepcopy(self.config)
                config.update(patch)
                self.load(config)

    def test_duplicate_yaml_keys(self):
        self.path.write_text("name: one\nname: two\n", encoding="utf-8")
        with self.assertRaises(ConfigError):
            load_suite(self.path)

    def test_empty_l0_and_pipeline_l3(self):
        self.config.update({"level": "L0", "recipe": {"process": []}})
        self.assertEqual(self.load()["groups"][0]["level"], "L0")
        self.config.update({"level": "L3", "recipe": {"process": [{"one": {}}, {"two": {}}]}})
        self.assertEqual(len(self.load()["groups"][0]["recipe"]["process"]), 2)

    def test_controlled_matrix_and_validation_rejected_early(self):
        variants = [
            {
                "recipe": {"auto_op_parallelism": True, "process": [{"op": {}}]},
                "matrix": {"process.0.op.num_proc": [2]},
            },
            {"recipe": {"adaptive_batch_size": True, "process": [{"op": {}}]}, "matrix": {"batch_size": [2]}},
            {"validation": {"stats_ranges": {"score": [2, 1]}}},
            {"validation": {"topk": {"field": "score", "k": -1}}},
            {"validation": {"filter_reference": "all.jsonl"}},
            {"workload": {"input_tokens": float("nan")}},
            {"execution": {"ray_jobs": {"request_timeout_s": 0}}},
            {"recipe": {"process": [{"op": {"num_proc": 0}}]}, "matrix": {}},
        ]
        for patch in variants:
            config = copy.deepcopy(self.config)
            config.update(patch)
            with self.subTest(patch=patch), self.assertRaises(ConfigError):
                self.load(config)

    def test_deadline_extension_preserves_suite_identity(self):
        self.config["execution"] = {"deadline": "2026-10-22T23:58:00+08:00"}
        first = self.load()
        self.config["execution"]["deadline"] = "2026-10-22T23:59:00+08:00"
        second = self.load()
        self.assertEqual(first["suite_hash"], second["suite_hash"])
        self.assertNotEqual(first["execution"]["deadline"], second["execution"]["deadline"])

    def test_num_proc_alias_and_matrix_relative_dataset(self):
        self.config["matrix"] = {"num_proc": [2], "dataset_path": ["other.jsonl"]}
        recipe = self.load()["groups"][0]["recipe"]
        self.assertEqual(recipe["np"], 2)
        self.assertEqual(recipe["dataset_path"], str(self.root / "other.jsonl"))
        self.assertNotIn("num_proc", recipe)

    def test_temp_path_and_maximum_attempt_count(self):
        group = self.load()["groups"][0]
        recipe = render_recipe(group, self.root / "run", self.root / "t")
        self.assertEqual(recipe["temp_dir"], str(self.root / "t"))
        self.assertEqual(Path(recipe["work_dir"]).name, "run")
        self.config["execution"] = {"retries": 2, "max_runs": 30}
        with self.assertRaises(ConfigError):
            self.load()

    def test_ray_jobs_requires_shared_output(self):
        self.config["execution"] = {"backend": "ray_jobs", "ray_jobs": {"address": "http://localhost:8265"}}
        with self.assertRaises(ConfigError):
            self.load()
        self.config["execution"]["ray_jobs"]["shared_root"] = str(self.root)
        self.assertEqual(self.load()["execution"]["backend"], "ray_jobs")

    def test_parallel_alias_conflicts_and_adaptive_controls(self):
        for matrix in (
            {"np": [1], "concurrency": [1]},
            {"np": [1], "num_proc": [1]},
            {"concurrency": [1], "process.0.clean_email_mapper.num_proc": [2]},
            {"batch_size": [2], "process.0.clean_email_mapper.batch_size": [4]},
        ):
            self.config["matrix"] = matrix
            with self.subTest(matrix=matrix), self.assertRaises(ConfigError):
                self.load()
        self.config["matrix"] = {"concurrency": [1]}
        self.config["recipe"]["elastic_juicer_adaptive_batching"] = True
        with self.assertRaises(ConfigError):
            self.load()
        self.config["recipe"].pop("elastic_juicer_adaptive_batching")
        self.config["recipe"]["process"] = [{"clean_email_mapper": {"auto_op_parallelism": True}}]
        with self.assertRaises(ConfigError):
            self.load()

    def test_model_paths_matrix_and_regex_are_not_confused(self):
        import os
        from unittest.mock import patch

        self.config["recipe"]["process"] = [{"op": {"pattern": "x" * 1000, "hf_model": "./models/base"}}]
        self.config["matrix"] = {"process.0.op.hf_model": ["${DJ_TEST_MODEL}/model"]}
        with patch.dict(os.environ, {"DJ_TEST_MODEL": str(self.root)}):
            op = self.load()["groups"][0]["recipe"]["process"][0]["op"]
        self.assertEqual(op["hf_model"], str(self.root / "model"))
        self.assertEqual(len(op["pattern"]), 1000)
        self.config["matrix"] = {}
        self.assertEqual(
            self.load()["groups"][0]["recipe"]["process"][0]["op"]["hf_model"], str(self.root / "models/base")
        )

    def test_ray_checkpoint_and_media_shape_rejected(self):
        self.config["recipe"]["use_checkpoint"] = True
        with self.assertRaises(ConfigError):
            self.load()
        self.config["recipe"].pop("use_checkpoint")
        for patch in (
            {"workload": {"media_keys": {"image": "images"}}},
            {"environment": {"expected_ray_nodes": 0}},
            {"environment": {"model_files": {"a": "bad"}}},
        ):
            value = copy.deepcopy(self.config)
            value.update(patch)
            with self.subTest(patch=patch), self.assertRaises(ConfigError):
                self.load(value)


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input.jsonl"
        self.input.write_text('{"id":1,"text":"hello","images":[[],["image.png"]]}\n{}\n')
        (self.root / "image.png").write_bytes(b"not_decoded_by_static_check")
        self.path = self.root / "suite.yaml"
        self.config = {
            "recipe": {"dataset_path": str(self.input), "process": [{"op": {}}]},
            "matrix": {"concurrency": [1, 2]},
            "workload": {"media_keys": {"image": ["images"]}},
        }

    def suite(self):
        self.path.write_text(yaml.safe_dump(self.config))
        return load_suite(self.path)

    def test_read_only_check_does_not_probe_import_or_execute(self):
        from contextlib import ExitStack
        from unittest.mock import patch

        from dj_benchmark.cli import check_suite

        suite = self.suite()
        original_open = Path.open

        def read_only(path, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+"):
                raise AssertionError("check 不得写文件")
            return original_open(path, mode, *args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(Path, "open", read_only))
            for target in (
                "subprocess.Popen",
                "socket.socket",
                "sqlite3.connect",
                "pathlib.Path.mkdir",
                "dj_benchmark.data.probe_media_file",
                "dj_benchmark.data.build_manifest",
            ):
                stack.enter_context(patch(target, side_effect=AssertionError(f"check 禁止调用 {target}")))
            result = check_suite(suite)
        self.assertTrue(result["passed"], result)
        self.assertFalse(result["output_written"])
        self.assertEqual([row["json_input_records_checked"] for row in result["groups"]], [2, 2])
        self.assertIn("静态", result["passed_meaning"])
        self.assertFalse(Path(suite["output_dir"]).exists())

    def test_check_reports_missing_media_and_invalid_json(self):
        from dj_benchmark.cli import check_suite

        for text in ('{"images":["missing.png"]}\n', '{"images":null}\n', "{broken\n"):
            self.input.write_text(text)
            with self.subTest(text=text):
                self.assertFalse(check_suite(self.suite())["passed"])

    def test_check_model_hash_variables_and_hub_ids(self):
        from dj_benchmark.cli import check_suite

        self.config["recipe"]["process"] = [{"op": {"hf_model": "org/model", "save_dir": "${ARTIFACTS_DIR}"}}]
        result = check_suite(self.suite())
        self.assertTrue(result["passed"])
        self.assertTrue(any("Hub ID" in message for message in result["groups"][0]["unverified"]))
        for value in ("${UNSET_BENCH_MODEL_987}/weights", "./absent-model"):
            self.config["recipe"]["process"][0]["op"]["hf_model"] = value
            self.assertFalse(check_suite(self.suite())["passed"])
        self.config["recipe"]["process"][0]["op"]["hf_model"] = "org/model"
        self.config["environment"] = {"model_files": {str(self.root / "image.png"): "0" * 64}}
        self.assertFalse(check_suite(self.suite())["passed"])

    def test_check_manifest_binding_and_invalid_structure(self):
        from dj_benchmark.cli import check_suite
        from dj_benchmark.data import build_manifest

        manifest = build_manifest(self.input, media_keys={"image": ["images"]})
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest))
        self.config["workload"]["manifest"] = str(path)
        self.assertTrue(check_suite(self.suite())["passed"])
        self.config["recipe"]["text_keys"] = ["other"]
        result = check_suite(self.suite())
        self.assertFalse(result["passed"])
        self.assertTrue(any("text_keys" in e for e in result["groups"][0]["errors"]))
        for invalid in ([], {"files": [None]}, {**manifest, "media_keys": [1]}):
            path.write_text(json.dumps(invalid))
            self.assertFalse(check_suite(self.suite())["passed"])

    def test_check_cli_exit_codes_and_deadline(self):
        import contextlib
        import io

        from dj_benchmark.cli import main

        self.suite()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["check", "-c", str(self.path)]), 0)
            self.input.write_text("{broken\n")
            self.assertEqual(main(["check", "-c", str(self.path)]), 1)
            self.assertEqual(main(["-c", str(self.path), "--dry-run"]), 0)
            self.assertEqual(main(["check", "-c", str(self.path), "--deadline", "2000-01-01T00:00:00Z"]), 124)
            for option in ("--dry-run", "--resume", "--strict"):
                with self.assertRaises(SystemExit) as error:
                    main(["check", "-c", str(self.path), option])
                self.assertEqual(error.exception.code, 2)

    def test_check_json_scan_cache_and_parquet_scope(self):
        from unittest.mock import patch

        from dj_benchmark.cli import check_suite
        from dj_benchmark.data import json_records

        source = self.root / "data.json"
        source.write_text('[{"text":"' + "x" * 70000 + '"}]')
        self.config["recipe"]["dataset_path"] = str(source)
        suite = self.suite()
        with patch("dj_benchmark.data.json_records", wraps=json_records) as scan:
            result = check_suite(suite)
        self.assertTrue(result["passed"])
        self.assertEqual(scan.call_count, 1)
        parquet = self.root / "data.parquet"
        parquet.write_bytes(b"not_decoded")
        self.config["recipe"]["dataset_path"] = str(parquet)
        result = check_suite(self.suite())
        self.assertTrue(result["passed"])
        self.assertTrue(any("Parquet" in e for e in result["groups"][0]["unverified"]))


class WorkflowTest(unittest.TestCase):
    def test_ci_yaml_contract_and_shell_syntax(self):
        import re
        import shutil
        import subprocess

        root = Path(__file__).resolve().parents[2]
        workflow = yaml.load((root / ".github/workflows/perf-bench.yml").read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        self.assertIn("workflow_dispatch", workflow["on"])
        jobs = workflow["jobs"]
        self.assertEqual(jobs["yaml_baseline"]["needs"], "framework_contract")
        baseline = jobs["yaml_baseline"]
        self.assertEqual(baseline["concurrency"]["cancel-in-progress"], "false")
        script = next(step["run"] for step in baseline["steps"] if "--strict" in step.get("run", ""))
        self.assertIn("--deadline", script)
        upload = next(step for step in baseline["steps"] if "upload-artifact" in step.get("uses", ""))
        self.assertEqual(upload["if"], "always()")
        self.assertEqual(upload["with"]["path"], "${{ env.RESULT_DIR }}")
        if shutil.which("bash"):
            for job in jobs.values():
                for step in job["steps"]:
                    if "run" in step:
                        script = re.sub(r"\$\{\{.*?\}\}", "ci-placeholder", step["run"])
                        checked = subprocess.run(
                            ["bash", "-n"], input=script, text=True, capture_output=True, timeout=3
                        )
                        self.assertEqual(checked.returncode, 0, checked.stderr)


class CatalogTest(unittest.TestCase):
    def test_text_audio_fixtures_do_not_require_pillow(self):
        import sys
        from unittest.mock import patch

        from dj_benchmark.catalog import write_fixtures

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]) as folder:
            with patch.dict(sys.modules, {"PIL": None, "PIL.Image": None}):
                paths = write_fixtures(Path(folder) / "fixtures", ("text", "audio"))
                self.assertEqual(len(paths), 2)
                with self.assertRaisesRegex(ConfigError, "Pillow"):
                    write_fixtures(Path(folder) / "image", ("image",))

    def test_readme_matrix_example_loads(self):
        import re

        root = Path(__file__).resolve().parents[2]
        content = (root / "README_ZH.md").read_text(encoding="utf-8")
        examples = re.findall(r"```yaml\n(.*?)```", content, re.S)
        example = next(value for value in examples if "name: whitespace-benchmark" in value)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            path = Path(folder) / "suite.yaml"
            path.write_text(example, encoding="utf-8")
            suite = load_suite(path)
            self.assertEqual(len(suite["groups"]), 16)
            self.assertEqual({group["dataset_name"] for group in suite["groups"]}, {"S", "M"})
            # 故障片段合入同一示例后必须可加载，且不覆盖矩阵展开。
            fault = yaml.safe_load(next(value for value in examples if "kill-restart" in value))
            path.write_text(yaml.safe_dump({**yaml.safe_load(example), **fault}), encoding="utf-8")
            groups = load_suite(path)["groups"]
            self.assertEqual(len(groups), 32)
            self.assertEqual({g["fault"]["signal"] for g in groups}, {"SIGKILL", "SIGINT"})
            self.assertTrue(all(g["recipe"]["use_checkpoint"] for g in groups if g["fault"]["signal"] == "SIGINT"))

    def test_counts_and_all_templates_load_without_models(self):
        from collections import Counter

        from dj_benchmark.catalog import catalog, templates

        entries = catalog()
        self.assertEqual(len(entries), 42)
        self.assertEqual(
            Counter(e["modality"] for e in entries if e["phase"] == 1), {"text": 20, "image": 4, "audio": 2, "video": 4}
        )
        self.assertEqual(sum(e["mvp"] for e in entries), 12)
        self.assertEqual(len(templates("phase1")), 30)
        self.assertEqual(len(templates("mvp")), 12)
        all_templates = templates("all")
        self.assertEqual(len(all_templates), 77)
        resident = all_templates["L4-resident-2h.yaml"]
        self.assertEqual(resident["execution"]["resident_duration_s"], 7200)
        self.assertGreater(resident["execution"]["timeout_s"], 7200 / 0.7)
        self.assertEqual(
            {c["name"] for c in templates("l4")["L4-fault-recovery.yaml"]["cases"]},
            {"kill-restart", "sigint-checkpoint-resume"},
        )
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]) as folder:
            for name, template in all_templates.items():
                with self.subTest(template=name):
                    path = Path(folder) / name
                    path.write_text(yaml.safe_dump(template), encoding="utf-8")
                    suite = load_suite(path)
                    self.assertTrue(suite["groups"])
                    self.assertFalse(Path(suite["output_dir"]).exists())

    def test_catalog_parameters_match_core_ast(self):
        import ast

        from dj_benchmark.catalog import _operation, catalog
        from dj_benchmark.data import INTERNAL_HASH_FIELDS

        root = Path(__file__).resolve().parents[2]
        base = ast.parse((root / "data_juicer/ops/base_op.py").read_text())
        common = set()
        for node in ast.walk(base):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_BASE_PARAMS" for t in node.targets
            ):
                common.update(k.value for k in node.value.keys if isinstance(k, ast.Constant))
        constants = ast.parse((root / "data_juicer/utils/constant.py").read_text())
        hash_class = next(n for n in constants.body if isinstance(n, ast.ClassDef) and n.name == "HashKeys")
        actual_hashes = {"__dj__" + n.value.right.value for n in hash_class.body if isinstance(n, ast.Assign)}
        self.assertEqual(set(INTERNAL_HASH_FIELDS), actual_hashes)
        for entry in catalog():
            for mode in ("default", "ray") if entry["ray_name"] else ("default",):
                name, params = next(iter(_operation(entry, mode).items()))
                source = root / "data_juicer/ops" / entry["kind"] / f"{name}.py"
                with self.subTest(op=name):
                    tree = ast.parse(source.read_text())
                    constructors = [
                        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "__init__"
                    ]
                    allowed = common | {a.arg for n in constructors for a in n.args.args + n.args.kwonlyargs}
                    self.assertFalse(set(params) - allowed, f"未声明参数：{set(params) - allowed}")

    def test_template_cli_and_no_overwrite(self):
        import contextlib
        import io

        from dj_benchmark.cli import main

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]) as folder:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(["catalog"]), 0)
            self.assertEqual(len(json.loads(out.getvalue())), 42)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["init", "--output", folder, "--selection", "mvp"]), 0)
                path = next(Path(folder).glob("*.yaml"))
                self.assertEqual(main(["--config", str(path), "--dry-run"]), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["init", "--output", folder, "--selection", "mvp"]), 2)


class FixtureTest(unittest.TestCase):
    def test_offline_fixtures_have_complete_reference_and_integrity(self):
        from dj_benchmark.catalog import write_fixtures
        from dj_benchmark.data import validate_output, verify_manifest

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]) as folder:
            root = Path(folder) / "fixtures"
            paths = write_fixtures(root, ("text", "image", "audio"))
            self.assertEqual(len(paths), 3)
            for path in paths:
                suite = load_suite(path)
                group = suite["groups"][0]
                manifest = json.loads(Path(group["workload"]["manifest"]).read_text())
                self.assertEqual(verify_manifest(manifest), [])
                self.assertEqual(manifest["input_records"], 6)
                self.assertEqual(manifest["provenance"]["license"], "CC0-1.0")
                run = path.parent / "check"
                run.mkdir()
                outcome = validate_output(group["validation"]["golden"], manifest, group["validation"], run)
                self.assertTrue(outcome["semantic_verified"], outcome["correctness_detail"])
            self.assertEqual(json.loads((root / "audio/manifest.json").read_text())["input_media_seconds"], 11.25)
            with self.assertRaises(ConfigError):
                write_fixtures(root)

    def test_video_fixture_metadata_without_ffprobe(self):
        import importlib.util
        from unittest.mock import patch

        if importlib.util.find_spec("av") is None:
            self.skipTest("可选 PyAV 未安装；CI 不把跳过计为真实视频验证")
        from dj_benchmark.catalog import write_fixtures

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]) as folder:
            with patch("shutil.which", return_value=None):
                paths = write_fixtures(Path(folder) / "video-fixture", ("video",))
            manifest = json.loads((paths[0].parent / "manifest.json").read_text())
            self.assertAlmostEqual(manifest["input_media_seconds"], 11.25)
            self.assertTrue(
                all(e["probe"]["probe_backend"] == "pyav_container_metadata" for e in manifest["files"] if "probe" in e)
            )

    def test_list_stats_all_mode_and_corrupt_values(self):
        from dj_benchmark.data import in_stats_range

        self.assertTrue(in_stats_range([1, 2], [1, 2]))
        self.assertTrue(in_stats_range([], [1, 2]))
        for value in ([1, 3], [None], [True], [float("nan")], None):
            self.assertFalse(in_stats_range(value, [1, 2]))


class MetricsTest(unittest.TestCase):
    def test_default_exact_patterns_and_nulls(self):
        from dj_benchmark.metrics import parse_logs, throughput

        lines = [
            "2026-10-22 20:00:00.000 | INFO | x:1 - Loading dataset from dataset builder...",
            "2026-10-22 20:00:02.000 | INFO | x:1 - Preparing process operators...",
            "Op [op] running with number of procs:4",
            "Op [op] running with number of procs:4",
            "[1/1] OP [op] Done in 30.125s. Left 0 samples.",
            "All OPs are done in 31.125s.",
            "2026-10-22 20:01:00.000 | INFO | x:1 - Exporting dataset to disk...",
            "2026-10-22 20:01:03.000 | INFO | x:1 - Running executor took 63.00 seconds",
        ]
        result = parse_logs(lines, "default", ["op"])
        self.assertEqual(result["op_time_s"], 30.125)
        self.assertEqual(result["operations"][0]["effective_np"], 4)
        self.assertEqual(result["log_output_records"], 0)
        self.assertEqual(result["load_interval_s"], 2)
        self.assertEqual(result["export_interval_s"], 3)
        self.assertIsNone(result["load_time_s"])
        rates = throughput({"input_records": 100, "input_bytes": 1_000_000}, 2)
        self.assertEqual(rates["mb_per_s"], 0.5)
        self.assertEqual(rates["records_per_s"], 50)
        self.assertIsNone(rates["tokens_per_s"])

    def test_ray_group_not_per_operator(self):
        from dj_benchmark.metrics import parse_logs

        events = [
            {
                "event_type": "op_complete",
                "operation_idx": i,
                "metadata": {"duration_seconds": 10, "input_rows": 100 if i == 0 else None},
            }
            for i in range(2)
        ]
        logs = [
            "Op[one] will be executed with the following resources: num_cpus: 1, num_gpus: 0, concurrency: (1, 4), "
        ]
        result = parse_logs(logs, "ray", ["one", "two"], events)
        self.assertEqual(result["pipeline_time_s"], 20)
        self.assertIsNone(result["op_time_s"])
        self.assertTrue(all(op["op_time_s"] is None for op in result["operations"]))
        self.assertEqual(result["ray_resources"][0]["concurrency"], (1, 4))
        single = parse_logs([], "ray", ["one"], events[:1])
        self.assertEqual(single["op_time_s"], 10)
        self.assertIsNone(single["operations"][0]["effective_np"])

    def test_missing_and_conflicting_concurrency(self):
        from dj_benchmark.metrics import parse_logs

        result = parse_logs(
            [
                "Op [op] running with number of procs:4",
                "Op [op] running with number of procs:2",
                "[1/1] OP [op] Done in 0.000s. Left 2 samples.",
            ],
            "default",
            ["op"],
        )
        self.assertIsNone(result["operations"][0]["effective_np"])
        self.assertIsNone(parse_logs([], "default", ["op"])["pipeline_time_s"])

    def test_fusion_groups_and_serial_selector_concurrency(self):
        from dj_benchmark.metrics import parse_logs

        lines = [
            "Op [one] running with number of procs:4",
            "Op [two] running with number of procs:4",
            "[1/1] OP [GeneralFusedOP:(one,two)] Done in 30.000s. Left 2 samples.",
        ]
        result = parse_logs(lines, "default", ["one", "two"])
        self.assertEqual(result["pipeline_time_s"], 30)
        self.assertIsNone(result["op_time_s"])
        self.assertEqual(result["operations"][0]["effective_np"], 4)
        self.assertEqual(result["operations"][0]["members"], ["one", "two"])
        result = parse_logs(
            ["[1/1] OP [topk_specified_field_selector] Done in 30.000s. Left 1 samples."],
            "default",
            ["topk_specified_field_selector"],
        )
        self.assertEqual(result["operations"][0]["effective_np"], 1)
        self.assertIn("serial_selector", result["operations"][0]["effective_np_source"])
        result = parse_logs(["Try to fallback to the base runtime environment."], "ray", ["one"])
        self.assertTrue(any("异常日志" in warning for warning in result["warnings"]))


class DataTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input.jsonl"
        self.rows = [{"id": 2, "text": "你好", "score": 1.12345671}, {"id": 1, "text": "x", "score": 2.0}]
        self.write(self.input, self.rows)

    def write(self, path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def test_manifest_bytes_and_integrity(self):
        from dj_benchmark.data import build_manifest, verify_manifest

        manifest = build_manifest(self.input)
        self.assertEqual(manifest["input_records"], 2)
        self.assertEqual(manifest["input_bytes"], 7)
        self.assertEqual(verify_manifest(manifest), [])
        self.write(self.input, [])
        self.assertTrue(verify_manifest(manifest))

    def test_manifest_metadata_drift_and_legacy_are_rejected(self):
        from dj_benchmark.data import build_manifest, verify_manifest

        manifest = build_manifest(self.input)
        for key, value in (
            ("input_records", 999),
            ("input_bytes", 999999),
            ("dataset_sha256", "0" * 64),
            ("text_keys", ["other"]),
            ("input_tokens", 100),
        ):
            changed = {**manifest, key: value}
            with self.subTest(key=key):
                self.assertIn("manifest 工作量元数据或统计口径已变化", verify_manifest(changed))
        manifest.pop("workload_sha256")
        self.assertIn("manifest 缺少工作量完整性摘要，请重新生成 manifest", verify_manifest(manifest))

    def test_manifest_structure_and_runtime_binding(self):
        from dj_benchmark.data import build_manifest, manifest_binding_errors, verify_manifest
        from dj_benchmark.execution import Budget
        from dj_benchmark.runner import prepare_manifest

        manifest = build_manifest(self.input)
        for invalid in (
            [],
            {"files": [None]},
            {**manifest, "files": [{}]},
            {**manifest, "input_records": -1},
            {**manifest, "tokenizer": {"path": 42}},
        ):
            with self.subTest(invalid=invalid):
                self.assertTrue(verify_manifest(invalid))
        recipe = {"dataset_path": str(self.input), "text_keys": "text"}
        self.assertFalse(manifest_binding_errors(manifest, recipe, {}))
        for workload in (
            {"media_keys": {"image": ["images"]}},
            {"media_root": str(self.root / "other")},
            {"tokenizer": str(self.root / "tokenizer")},
        ):
            self.assertTrue(manifest_binding_errors(manifest, recipe, workload))
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest))
        group = {"recipe": {**recipe, "text_keys": ["other"]}, "workload": {"manifest": str(path)}}
        with self.assertRaisesRegex(ConfigError, "text_keys"):
            prepare_manifest(group, Budget())

    def test_golden_file_cannot_override_pinned_hash(self):
        from dj_benchmark.data import build_manifest, output_digest, validate_output

        golden = self.root / "golden.jsonl"
        self.write(golden, self.rows)
        rules = {"kind": "mapper", "golden": str(golden), "id_key": "id"}
        rules["expected_hash"] = output_digest(golden, rules, self.root / "pin.sqlite")["output_hash"]
        manifest = build_manifest(self.input)
        self.assertTrue(validate_output(golden, manifest, rules, self.root)["correctness_passed"])
        self.write(golden, [{**row, "text": "changed"} for row in self.rows])
        result = validate_output(golden, manifest, rules, self.root)
        self.assertFalse(result["correctness_passed"])
        self.assertFalse(result["semantic_verified"])
        self.assertIn("黄金文件 Hash 与固定 expected_hash 不一致", result["correctness_detail"])

    def test_validation_sqlite_is_local_ephemeral_and_hash_unchanged(self):
        from unittest import mock

        from dj_benchmark.data import build_manifest, output_digest, validate_output
        from dj_benchmark.execution import DeadlineExceeded

        scratch = self.root / "owned-local-temp"
        scratch.mkdir()
        rules = {"kind": "mapper", "id_key": "id", "golden": str(self.input)}
        manifest = build_manifest(self.input)
        expected = output_digest(self.input, rules, self.root / "pin.sqlite")["output_hash"]
        with mock.patch("dj_benchmark.data.output_digest", wraps=output_digest) as digest:
            outcome = validate_output(self.input, manifest, rules, self.root, scratch_dir=scratch)
        self.assertTrue(outcome["correctness_passed"])
        self.assertEqual(outcome["output_hash"], expected)
        self.assertEqual(len(digest.call_args_list), 2)
        for call in digest.call_args_list:
            database = Path(call.args[2])
            self.assertTrue(database.is_relative_to(scratch))
            self.assertFalse(database.exists())
        self.assertEqual(list(scratch.iterdir()), [])
        self.assertFalse((self.root / "validation.sqlite").exists())

        # 截止/异常同样释放派生数据库；输入和输出始终保留。
        def stop():
            raise DeadlineExceeded("测试截止")

        with self.assertRaises(DeadlineExceeded):
            validate_output(self.input, manifest, rules, self.root, stop, scratch_dir=scratch)
        self.assertEqual(list(scratch.iterdir()), [])
        self.assertTrue(self.input.exists())

    def visibility(self, path, on_sleep=lambda: None, check=lambda: None, **options):
        from unittest.mock import patch

        from dj_benchmark.data import build_manifest, validate_visible_output

        clock = [0.0]

        def sleep(delta):
            clock[0] += delta
            on_sleep()

        with (
            patch("dj_benchmark.data.time.monotonic", side_effect=lambda: clock[0]),
            patch("dj_benchmark.data.time.sleep", side_effect=sleep),
        ):
            return validate_visible_output(
                path,
                build_manifest(self.input),
                {"kind": "mapper", "id_key": "id", "golden": str(self.input)},
                self.root,
                check=check,
                timeout_s=0.3,
                poll_s=0.1,
                **options,
            )

    def test_output_visibility_retries_missing_shards_and_retains_failed_evidence(self):
        output = self.root / "export"
        output.mkdir()
        self.write(output / "a.jsonl", self.rows[:1])
        outcome = self.visibility(
            output, on_sleep=lambda: self.write(output / "b.jsonl", self.rows[1:]), log_output_records=2
        )
        self.assertTrue(outcome["correctness_passed"])
        self.assertTrue(outcome["golden_verified"])
        self.assertEqual(outcome["output_records"], 2)
        self.assertEqual(outcome["output_visibility"]["attempts"], 2)
        evidence = [json.loads(line) for line in (self.root / "output_visibility.jsonl").read_text().splitlines()]
        evidence = [entry for entry in evidence if entry["event"] == "finished"]
        self.assertEqual([e["output_records"] for e in evidence], [1, 2])
        self.assertEqual([e["accepted"] for e in evidence], [False, True])
        self.assertNotEqual(evidence[0]["output_hash"], evidence[1]["output_hash"])

    def test_output_visibility_missing_path_and_partial_json_can_recover(self):
        for name, partial in (
            ("not-yet-visible.jsonl", None),
            ("partial.jsonl", '{"id":'),
            ("partial.json", '{"id":'),
            ("partial-utf8.jsonl", b'{"text":"\xe4'),
        ):
            path = self.root / name
            if isinstance(partial, bytes):
                path.write_bytes(partial)
            elif partial is not None:
                path.write_text(partial)
            outcome = self.visibility(path, on_sleep=lambda: self.write(path, self.rows))
            self.assertTrue(outcome["correctness_passed"])
            self.assertEqual(outcome["output_visibility"]["attempts"], 2)

    def test_output_visibility_timeout_never_fabricates_rows_or_accepts_bad_content(self):
        path = self.root / "wrong.jsonl"
        self.write(path, [{**row, "text": "wrong"} for row in self.rows])
        outcome = self.visibility(path, log_output_records=2)
        self.assertFalse(outcome["correctness_passed"])
        self.assertFalse(outcome["semantic_verified"])
        self.assertTrue(outcome["output_visibility"]["timed_out"])
        self.assertEqual(outcome["output_records"], 2)
        self.assertTrue(any("Hash" in error for error in outcome["correctness_detail"]))
        self.write(path, self.rows[:1])
        outcome = self.visibility(path, log_output_records=2)
        self.assertFalse(outcome["correctness_passed"])
        self.assertEqual(outcome["output_records"], 1)
        self.assertTrue(any("日志" in error for error in outcome["correctness_detail"]))

    def test_output_visibility_log_mismatch_blocks_even_when_golden_matches(self):
        outcome = self.visibility(self.input, log_output_records=999)
        self.assertFalse(outcome["correctness_passed"])
        self.assertFalse(outcome["golden_verified"])
        self.assertTrue(outcome["output_visibility"]["timed_out"])
        self.assertEqual(outcome["output_records"], 2)

    def test_output_visibility_changes_during_validation_cannot_be_accepted(self):
        from unittest.mock import patch

        from dj_benchmark.data import validate_output

        path = self.root / "unstable.jsonl"
        self.write(path, self.rows)

        def mutate(*args, **kwargs):
            outcome = validate_output(*args, **kwargs)
            with path.open("a") as stream:
                stream.write("\n")
            return outcome

        with patch("dj_benchmark.data.validate_output", side_effect=mutate):
            outcome = self.visibility(path)
        self.assertFalse(outcome["correctness_passed"])
        self.assertTrue(any("元数据变化" in error for error in outcome["correctness_detail"]))

    def test_output_visibility_first_scan_interruption_is_recorded_without_fabricated_hash(self):
        from unittest.mock import patch

        from dj_benchmark.execution import DeadlineExceeded

        with patch("dj_benchmark.data.validate_output", side_effect=DeadlineExceeded("扫描到期")):
            with self.assertRaises(DeadlineExceeded):
                self.visibility(self.input)
        evidence = [json.loads(line) for line in (self.root / "output_visibility.jsonl").read_text().splitlines()]
        self.assertEqual([entry["event"] for entry in evidence], ["started", "snapshot", "interrupted"])
        self.assertEqual(len(evidence[-1]["before"]["files"]), 1)
        self.assertIsNone(evidence[-1]["output_hash"])
        self.assertIsNone(evidence[-1]["output_records"])
        self.assertIn("DeadlineExceeded", evidence[-1]["error"])

    def test_output_visibility_post_snapshot_failure_retains_completed_hash_and_rows(self):
        from unittest.mock import patch

        from dj_benchmark.data import data_files

        validated = [False]

        def digest(*args, **kwargs):
            validated[0] = True
            return {
                "output_records": 2,
                "output_hash": "a" * 64,
                "correctness_passed": True,
                "golden_verified": True,
                "semantic_verified": True,
                "correctness_detail": ["校验通过"],
            }

        def files(path):
            if validated[0]:
                raise OSError("后置清单读取失败")
            return data_files(path)

        with (
            patch("dj_benchmark.data.validate_output", side_effect=digest),
            patch("dj_benchmark.data.data_files", side_effect=files),
        ):
            outcome = self.visibility(self.input)
        self.assertFalse(outcome["correctness_passed"])
        evidence = [json.loads(line) for line in (self.root / "output_visibility.jsonl").read_text().splitlines()]
        completed = next(entry for entry in evidence if entry["event"] == "finished")
        self.assertEqual(completed["output_records"], 2)
        self.assertEqual(completed["output_hash"], "a" * 64)
        self.assertFalse(completed["accepted"])
        self.assertIn("OSError", completed["error"])

    def test_output_visibility_deadline_propagates_and_disabled_mode_is_one_scan(self):
        from unittest.mock import patch

        from dj_benchmark.data import build_manifest, validate_output, validate_visible_output
        from dj_benchmark.execution import DeadlineExceeded

        path = self.root / "incomplete.jsonl"
        self.write(path, self.rows[:1])
        stopped = [False]

        def check():
            if stopped[0]:
                raise DeadlineExceeded("全局截止")

        with self.assertRaises(DeadlineExceeded):
            self.visibility(path, on_sleep=lambda: stopped.__setitem__(0, True), check=check)
        self.assertTrue((self.root / "output_visibility.jsonl").exists())
        with patch("dj_benchmark.data.validate_output", wraps=validate_output) as validate:
            outcome = validate_visible_output(path, build_manifest(self.input), {"kind": "mapper"}, self.root)
        self.assertEqual(validate.call_count, 1)
        self.assertNotIn("output_visibility", outcome)
        self.assertFalse(outcome["correctness_passed"])

    def test_canonical_hash_sort_projection_and_floats(self):
        from dj_benchmark.data import build_manifest, validate_output

        output = self.root / "output.jsonl"
        rows = list(reversed(self.rows))
        for row in rows:
            row["runtime_path"] = "varies"
        rows[1]["score"] = 1.12345672
        self.write(output, rows)
        validation = {"kind": "mapper", "id_key": "id", "golden": str(self.input), "exclude_fields": ["runtime_path"]}
        outcome = validate_output(output, build_manifest(self.input), validation, self.root)
        self.assertTrue(outcome["correctness_passed"])
        self.assertTrue(outcome["golden_verified"])
        self.assertEqual(outcome["output_records"], 2)

    def test_corruption_and_duplicate_ids_rejected(self):
        from dj_benchmark.data import build_manifest, validate_output

        output = self.root / "output.jsonl"
        self.write(output, [self.rows[0], self.rows[0]])
        outcome = validate_output(
            output, build_manifest(self.input), {"id_key": "id", "golden": str(self.input)}, self.root
        )
        self.assertFalse(outcome["correctness_passed"])
        self.assertGreater(len(outcome["correctness_detail"]), 1)

    def test_zero_output_not_missing_and_unverified_not_passed(self):
        from dj_benchmark.data import build_manifest, validate_output

        output = self.root / "output.jsonl"
        output.touch()
        manifest = build_manifest(self.input)
        outcome = validate_output(output, manifest, {"kind": "filter", "expected_records": 0}, self.root)
        self.assertEqual(outcome["output_records"], 0)
        self.assertTrue(outcome["correctness_passed"])
        self.assertFalse(outcome["semantic_verified"])
        self.assertIsNone(validate_output(output, manifest, {}, self.root)["correctness_passed"])

    def test_manifest_detects_added_data_files(self):
        from dj_benchmark.data import build_manifest, verify_manifest

        manifest = build_manifest(self.root)
        self.write(self.root / "added.jsonl", [{"text": "new"}])
        self.assertIn("输入目录的数据文件集合已变化", verify_manifest(manifest))

    def test_image_probe_counts_repeated_workload(self):
        from PIL import Image

        from dj_benchmark.data import build_manifest

        Image.new("RGB", (10, 20)).save(self.root / "image.png")
        self.write(self.input, [{"id": 1, "images": ["image.png", "image.png"]}])
        value = build_manifest(self.input, media_keys={"image": ["images"]}, probe_media=True)
        self.assertEqual(value["input_images"], 2)
        self.assertEqual(value["input_pixels"], 400)
        self.assertEqual(value["input_bytes"], 2 * (self.root / "image.png").stat().st_size)
        self.assertIsNone(value["input_media_seconds"])

    def test_filter_full_reference_and_duplicate_recall(self):
        from dj_benchmark.data import build_manifest, validate_output

        manifest = build_manifest(self.input)
        output = self.root / "output.jsonl"
        self.write(output, [self.rows[1]])
        rules = {
            "kind": "filter",
            "id_key": "id",
            "filter_reference": str(self.input),
            "stats_ranges": {"score": [2, 3]},
        }
        self.assertTrue(validate_output(output, manifest, rules, self.root)["semantic_verified"])
        self.write(output, [])
        self.assertFalse(validate_output(output, manifest, rules, self.root)["correctness_passed"])
        pairs = self.root / "pairs.jsonl"
        self.write(pairs, [{"left": 1, "right": 2}])
        rules = {"kind": "deduplicator", "id_key": "id", "duplicate_pairs": str(pairs)}
        self.assertFalse(validate_output(output, manifest, rules, self.root)["correctness_passed"])
        self.write(output, [self.rows[1]])
        self.assertEqual(validate_output(output, manifest, rules, self.root)["duplicate_pair_recall"], 1.0)

    def test_duplicate_components_preserve_representatives_and_unique_rows(self):
        from dj_benchmark.data import build_manifest, validate_output

        rows = [{"id": i, "text": "duplicate" if i < 4 else "unique"} for i in range(1, 5)]
        self.write(self.input, rows)
        manifest = build_manifest(self.input)
        pairs, output = self.root / "pairs.jsonl", self.root / "output.jsonl"
        self.write(pairs, [{"left": a, "right": b} for a, b in ((1, 2), (2, 3), (1, 3), (2, 1))])
        rules = {
            "kind": "deduplicator",
            "id_key": "id",
            "duplicate_pairs": str(pairs),
            "duplicate_pairs_complete": True,
        }
        self.write(output, [rows[0], rows[-1]])
        result = validate_output(output, manifest, rules, self.root)
        self.assertTrue(result["semantic_verified"], result["correctness_detail"])
        self.assertEqual(result["duplicate_pair_recall"], 1)
        for selected, expected_error in (([rows[0]], "独有样本被误删"), ([rows[-1]], "重复组被全部删除")):
            self.write(output, selected)
            result = validate_output(output, manifest, rules, self.root)
            self.assertFalse(result["correctness_passed"])
            self.assertTrue(any(expected_error in text for text in result["correctness_detail"]))
        self.write(output, [rows[0], rows[-1]])
        rules["duplicate_pairs_complete"] = False
        result = validate_output(output, manifest, rules, self.root)
        self.assertTrue(result["correctness_passed"])
        self.assertFalse(result["semantic_verified"])
        self.assertEqual(result["duplicate_pairs_scope"], "partial_pairs_not_complete_correctness")

    def test_duplicate_chain_cannot_keep_two_representatives(self):
        from dj_benchmark.data import build_manifest, validate_output

        self.write(self.input, [{"id": i, "text": "same"} for i in range(3)])
        manifest = build_manifest(self.input)
        pairs, output = self.root / "pairs.jsonl", self.root / "output.jsonl"
        self.write(pairs, [{"left": 0, "right": 1}, {"left": 1, "right": 2}])
        self.write(output, [{"id": i, "text": "same"} for i in (0, 2)])
        rules = {
            "kind": "deduplicator",
            "id_key": "id",
            "duplicate_pairs": str(pairs),
            "duplicate_pairs_complete": True,
        }
        result = validate_output(output, manifest, rules, self.root)
        self.assertFalse(result["correctness_passed"])
        self.assertIn("完整重复组未恰好保留一个代表样本", result["correctness_detail"])

    def test_noop_golden_and_topk(self):
        from dj_benchmark.data import build_manifest, validate_output

        manifest = build_manifest(self.input)
        self.assertTrue(validate_output(self.input, manifest, {"kind": "noop"}, self.root)["golden_verified"])
        output = self.root / "top.jsonl"
        self.write(output, [self.rows[1]])
        result = validate_output(output, manifest, {"kind": "selector", "topk": {"field": "score", "k": 1}}, self.root)
        self.assertTrue(result["semantic_verified"])

    def test_json_array_object_and_ray_jsonl_shards(self):
        from dj_benchmark.data import records

        source = self.root / "shard.json"
        for text, expected in [
            (json.dumps(self.rows), self.rows),
            (json.dumps(self.rows[0], indent=2), self.rows[:1]),
            ("\n".join(json.dumps(row) for row in self.rows), self.rows),
            ("", []),
            ("[]", []),
        ]:
            source.write_text(text, encoding="utf-8")
            self.assertEqual(list(records(source)), expected)
        for text in ('[{"id":1},]', '[{"id":1} {"id":2}]', '[{"id":1}', "[] {}", "null"):
            source.write_text(text)
            with self.subTest(text=text), self.assertRaises(ConfigError):
                list(records(source))
        huge = [{"text": "字" * 70000}, {"text": "second"}]
        source.write_text(json.dumps(huge, ensure_ascii=False), encoding="utf-8")
        self.assertEqual(list(records(source)), huge)

    def test_nested_artifact_content_hash_and_directory_root(self):
        from dj_benchmark.data import build_manifest, validate_output

        artifacts = self.root / "artifacts"
        artifacts.mkdir()
        (artifacts / "a.bin").write_bytes(b"same")
        (artifacts / "b.bin").write_bytes(b"same")
        golden = self.root / "golden.jsonl"
        self.write(golden, [{"id": 1, "clips": [[str(artifacts / "a.bin")]]}])
        output = self.root / "ray-output"
        output.mkdir()
        self.write(output / "part.json", [{"id": 1, "clips": [["../artifacts/b.bin"]]}])
        rules = {"id_key": "id", "golden": str(golden), "artifact_fields": ["clips"], "exclude_fields": ["clips"]}
        result = validate_output(output, build_manifest(self.input), rules, self.root)
        self.assertTrue(result["golden_verified"])
        self.assertEqual(result["output_artifact_bytes"], 4)
        (artifacts / "b.bin").write_bytes(b"changed")
        self.assertFalse(validate_output(output, build_manifest(self.input), rules, self.root)["correctness_passed"])

    def test_selector_empty_and_forged_records_rejected(self):
        from dj_benchmark.data import build_manifest, validate_output

        output = self.root / "selected.jsonl"
        rules = {"kind": "selector", "frequency": {"field": "text", "k": 1}}
        manifest = build_manifest(self.input)
        self.write(output, [])
        self.assertFalse(validate_output(output, manifest, rules, self.root)["correctness_passed"])
        self.write(output, [{**self.rows[0], "id": 999}])
        self.assertFalse(validate_output(output, manifest, rules, self.root)["correctness_passed"])
        self.write(output, self.rows[:1])
        self.assertTrue(validate_output(output, manifest, rules, self.root)["semantic_verified"])
        rules = {"kind": "selector", "topk": {"field": "score", "k": 1, "reverse": False}}
        self.assertTrue(validate_output(output, manifest, rules, self.root)["semantic_verified"])

    def test_hash_columns_and_nested_media_subset(self):
        from dj_benchmark.data import INTERNAL_HASH_FIELDS, build_manifest, validate_output

        (self.root / "media.bin").write_bytes(b"media")
        self.write(self.input, [{"id": 1, "media": {"paths": [["media.bin"]]}}])
        manifest = build_manifest(self.input, media_keys={"video": ["media.paths"]})
        output = self.root / "dedup.jsonl"
        row = {"id": 1, "media": {"paths": [[str(self.root / "media.bin")]]}, **dict.fromkeys(INTERNAL_HASH_FIELDS, 1)}
        self.write(output, [row])
        self.assertTrue(validate_output(output, manifest, {"kind": "deduplicator"}, self.root)["correctness_passed"])
        row["id"] = 2
        self.write(output, [row])
        self.assertFalse(validate_output(output, manifest, {"kind": "deduplicator"}, self.root)["correctness_passed"])

    def test_tokenizer_manifest_mutation(self):
        from dj_benchmark.data import build_manifest, file_sha256, verify_manifest, workload_fingerprint

        manifest = build_manifest(self.input)
        root = self.root / "tokenizer"
        root.mkdir()
        token = root / "tokenizer.json"
        token.write_text("{}")
        manifest["tokenizer"] = {"path": str(root), "files": [{"path": str(token), "sha256": file_sha256(token)}]}
        manifest["workload_sha256"] = workload_fingerprint(manifest)
        self.assertEqual(verify_manifest(manifest), [])
        token.write_text('{"changed":true}')
        self.assertTrue(verify_manifest(manifest))
        (root / "extra.json").write_text("{}")
        self.assertIn("参考 tokenizer 文件集合已变化", verify_manifest(manifest))

    def test_multiplier_and_invalid_rules(self):
        from dj_benchmark.data import build_manifest, validate_output, validate_rules

        output = self.root / "doubled.jsonl"
        self.write(output, self.rows * 2)
        rules = {"kind": "mapper", "expected_record_multiplier": 2}
        self.assertTrue(validate_output(output, build_manifest(self.input), rules, self.root)["correctness_passed"])
        for rule in (
            {"min_records": 5, "max_records": 2},
            {"expected_hash": "bad"},
            {"expected_records": 5, "max_records": 2},
            {"artifact_modalities": {"images": "image"}},
        ):
            with self.subTest(rule=rule), self.assertRaises(ConfigError):
                validate_rules(rule)


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        import sys

        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.python = sys.executable
        self.execution = {
            "cwd": str(self.root),
            "timeout_s": 0.3,
            "cleanup_grace_s": 0.1,
            "gpu": False,
            "sample_interval_s": 0.02,
        }

    def test_timeout_reaps_process_tree(self):
        import time

        import psutil

        from dj_benchmark.execution import Budget, run_command

        script = (
            "import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
            "print(p.pid,flush=True); time.sleep(60)"
        )
        result = run_command([self.python, "-c", script], self.root, self.execution, Budget())
        self.assertEqual(result["status"], "timeout")
        pid = int((self.root / "console.log").read_text().strip())
        time.sleep(0.05)
        self.assertFalse(psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE)
        self.assertIsNotNone(result["resources"]["proc_tree_rss_peak_bytes"])
        self.assertLess(result["wall_time_s"], 2)

    def test_preexpired_deadline_never_spawns(self):
        from unittest.mock import patch

        from dj_benchmark.execution import Budget, DeadlineExceeded, run_command

        with patch("dj_benchmark.execution.subprocess.Popen") as spawn:
            with self.assertRaises(DeadlineExceeded):
                run_command([self.python, "-c", "pass"], self.root, self.execution, Budget("2000-01-01T00:00:00Z"))
            spawn.assert_not_called()

    def test_resource_disk_gpu_and_missing_process_metrics(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch

        from dj_benchmark.resources import ResourceSampler

        sampler = ResourceSampler(os.getpid(), self.root / "resources.jsonl", gpu=False)
        sampler.root = None
        sampler.processes.clear()
        self.assertIsNone(sampler.summary()["disk_free_min_bytes"])
        self.assertIsNone(sampler.summary()["gpu"])
        sampler.smi = "mock-nvidia-smi"
        output = "GPU-a, Device A, 50, 10, 100, 1.0\nGPU-b, Device B, 0, 20, 100, 1.0\n"
        with (
            patch(
                "dj_benchmark.resources.psutil.disk_usage",
                side_effect=[SimpleNamespace(free=n) for n in (1000, 800, 900)],
            ),
            patch("dj_benchmark.resources.subprocess.run", return_value=SimpleNamespace(stdout=output)),
        ):
            for _ in range(3):
                sampler.last_gpu = 0
                sampler.sample()
        summary = sampler.summary()
        self.assertEqual(summary["disk_free_min_bytes"], 800)
        self.assertEqual(summary["disk_free_change_bytes"], -100)
        self.assertIsNone(summary["proc_tree_cpu_seconds"])
        self.assertIsNone(summary["proc_tree_read_bytes"])
        self.assertIsNone(summary["proc_tree_rss_peak_bytes"])
        self.assertEqual(summary["gpu"][0]["util_avg"], 0.5)
        self.assertEqual(summary["gpu"][0]["sample_count"], 3)
        self.assertEqual(summary["gpu"][1]["memory_peak_bytes"], 20 * 1024**2)
        self.assertIn("whole_output_filesystem", summary["scope"]["disk"])
        samples = [json.loads(line) for line in sampler.path.read_text().splitlines()]
        self.assertEqual([row["disk_free_bytes"] for row in samples], [1000, 800, 900])
        self.assertIsNone(samples[0]["proc_tree_write_bytes"])

    def test_environment_tracks_media_versions_without_importing_them(self):
        from importlib.metadata import PackageNotFoundError
        from unittest.mock import patch

        from dj_benchmark.resources import environment_info

        def version(name):
            if name == "torchaudio":
                raise PackageNotFoundError(name)
            return "test-version"

        with (
            patch("dj_benchmark.resources.importlib.metadata.version", side_effect=version),
            patch("dj_benchmark.resources.subprocess.check_output", return_value=""),
            patch("importlib.import_module", side_effect=AssertionError("不得导入重型依赖")),
        ):
            info = environment_info(self.root)
        for name in ("torch", "torchcodec", "samplerate", "av", "Pillow", "soundfile", "click"):
            self.assertEqual(info["packages"][name], "test-version")
        self.assertIsNone(info["packages"]["torchaudio"])
        self.assertEqual(info["metadata_scope"], "runner_interpreter_and_local_source")

    def test_media_libraries_on_search_path_join_identity_by_hash_not_path(self):
        import hashlib

        from dj_benchmark.report import comparison_identity
        from dj_benchmark.resources import native_library_info

        empty = native_library_info({})
        self.assertEqual(set(empty["search_path"].values()), {None})
        self.assertEqual(empty["media_libraries"], {})
        self.assertTrue(empty["scope"].startswith("no_media_library"))
        roots = []
        for name in ("a", "b"):
            store, shim = self.root / name / "store", self.root / name / "shim"
            store.mkdir(parents=True)
            shim.mkdir()
            (store / "libavutil.59.39.100.dylib").write_bytes(b"ffmpeg-7")
            (shim / "libavutil.59.dylib").symlink_to(store / "libavutil.59.39.100.dylib")
            (shim / "libunrelated.dylib").write_bytes(b"x")
            roots.append(shim)
        missing = str(self.root / "missing")
        first = native_library_info(
            {"DYLD_LIBRARY_PATH": f"{missing}:{roots[0]}", "LD_LIBRARY_PATH": str(roots[1])}, system="darwin"
        )
        self.assertEqual(list(first["media_libraries"]), ["libavutil.59.dylib"])
        entry = first["media_libraries"]["libavutil.59.dylib"]
        self.assertEqual(entry["sha256"], hashlib.sha256(b"ffmpeg-7").hexdigest())
        self.assertEqual(entry["realpath"], str((roots[0].parent / "store" / "libavutil.59.39.100.dylib").resolve()))
        # Linux 动态链接器不读 DYLD_*：只采集 LD_LIBRARY_PATH，相对项按受测进程 cwd 解析。
        linux = native_library_info(
            {"DYLD_LIBRARY_PATH": str(roots[0]), "LD_LIBRARY_PATH": "b/shim"}, cwd=self.root, system="linux"
        )
        self.assertEqual(linux["effective_vars"], ["LD_LIBRARY_PATH"])
        self.assertEqual(
            linux["media_libraries"]["libavutil.59.dylib"]["realpath"],
            str((roots[1].parent / "store" / "libavutil.59.39.100.dylib").resolve()),
        )
        self.assertEqual(linux["search_path"]["DYLD_LIBRARY_PATH"], str(roots[0]))
        self.assertEqual(
            native_library_info({"LD_LIBRARY_PATH": ":"}, cwd=roots[0], system="linux")["media_libraries"].keys(),
            {"libavutil.59.dylib"},
        )
        self.assertEqual(
            native_library_info({"DYLD_LIBRARY_PATH": ":"}, cwd=roots[0], system="darwin")["media_libraries"], {}
        )
        second = native_library_info({"LD_LIBRARY_PATH": str(roots[1])}, system="linux")

        def result(native):
            return {"name": "x", "recipe": {"process": []}, "environment": {"native_libraries": native}}

        self.assertEqual(comparison_identity(result(first)), comparison_identity(result(second)))
        self.assertEqual(
            comparison_identity(result(empty)), comparison_identity({"name": "x", "recipe": {"process": []}})
        )
        (roots[1].parent / "store" / "libavutil.59.39.100.dylib").write_bytes(b"ffmpeg-6")
        changed = native_library_info({"LD_LIBRARY_PATH": str(roots[1])}, system="linux")
        self.assertNotEqual(comparison_identity(result(first)), comparison_identity(result(changed)))
        self.assertNotEqual(comparison_identity(result(first)), comparison_identity(result(empty)))

    def test_source_identity_does_not_use_working_directory_git(self):
        from unittest.mock import patch

        from dj_benchmark.resources import environment_info

        root = Path(__file__).resolve().parents[2]
        with patch("dj_benchmark.resources.subprocess.check_output", side_effect=[str(root), "commit", ""]) as git:
            info = environment_info(self.root)
        self.assertEqual(info["git_commit"], "commit")
        self.assertIs(info["git_dirty"], False)
        self.assertTrue(all(call.args[0][2] == str(root) for call in git.call_args_list))
        with patch("dj_benchmark.resources.subprocess.check_output", return_value=str(self.root)) as git:
            info = environment_info(self.root)
        self.assertIsNone(info["git_commit"])
        self.assertIsNone(info["git_dirty"])
        self.assertEqual(git.call_count, 1)

    def test_wheel_build_info_requires_verified_install_record(self):
        import base64
        import hashlib
        import importlib.metadata
        from unittest.mock import patch

        from dj_benchmark.resources import wheel_provenance

        site = self.root / "site"
        files = {
            "dj_benchmark/_build_info.json": json.dumps({"git_commit": "a" * 40, "git_dirty": False}),
            "dj_benchmark/core.py": "x = 1\n",
            "data_juicer/resource.txt": "words\n",
        }
        for name, text in files.items():
            (site / name).parent.mkdir(parents=True, exist_ok=True)
            (site / name).write_text(text)
        info = site / "py_data_juicer-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text("Name: py-data-juicer\nVersion: 1.0\n")
        rows = []
        for name, text in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=").decode()
            rows.append(f"{name},sha256={digest},{len(text)}")
        (info / "RECORD").write_text("\n".join(rows + ["dj_benchmark/__pycache__/core.pyc,,"]) + "\n")
        distribution = importlib.metadata.PathDistribution(info)
        with patch("importlib.metadata.distribution", return_value=distribution):
            verified, scope = wheel_provenance(site)
            self.assertEqual(verified["git_commit"], "a" * 40)
            self.assertIs(verified["git_dirty"], False)
            self.assertEqual(scope, "wheel_build_info_record_verified")
            (site / "data_juicer/resource.txt").write_text("changed\n")
            self.assertEqual(wheel_provenance(site), (None, "installed_files_modified_after_wheel_install"))
            (site / "data_juicer/resource.txt").write_text("words\n")
            (site / "dj_benchmark/injected.py").write_text("")
            self.assertEqual(wheel_provenance(site), (None, "installed_files_not_in_wheel_record"))
            (site / "dj_benchmark/injected.py").unlink()
            self.assertEqual(wheel_provenance(self.root / "other"), (None, "unavailable_not_inferred_from_cwd"))

    def test_source_identity_includes_native_code_and_declared_version(self):
        from unittest.mock import patch

        from dj_benchmark.resources import environment_info

        source = self.root / "data_juicer"
        source.mkdir()
        (source / "__init__.py").write_text('__version__ = "9.8.7"\n')
        native = source / "native.cpp"
        native.write_text("first")
        with (
            patch("dj_benchmark.resources.__file__", str(self.root / "dj_benchmark/resources.py")),
            patch("dj_benchmark.resources.subprocess.check_output", return_value=""),
        ):
            before = environment_info(self.root)
            native.write_text("second")
            after = environment_info(self.root)
        self.assertEqual(before["dj_version"], "9.8.7")
        self.assertEqual(before["source_file_count"], 2)
        self.assertNotEqual(before["source_sha256"], after["source_sha256"])
        self.assertIsNone(before["git_commit"])

    def test_success_and_nonzero(self):
        from dj_benchmark.execution import Budget, run_command

        self.execution["timeout_s"] = 2
        self.assertEqual(
            run_command([self.python, "-c", "pass"], self.root, self.execution, Budget())["status"], "success"
        )
        self.assertEqual(
            run_command([self.python, "-c", "raise SystemExit(3)"], self.root, self.execution, Budget())["returncode"],
            3,
        )

    def owned_directories(self):
        from dj_benchmark.execution import atomic_json

        for name in ("cache", "tmp", "artifacts", "output"):
            folder = self.root / name
            folder.mkdir()
            (folder / "payload").write_bytes(b"evidence")
            if name != "output":
                atomic_json(
                    folder / ".benchmark-owner", {"run_id": self.root.name, "token": "owned", "path": str(folder)}
                )
        (self.root / "console.log").write_text("audit")

    def test_success_cleanup_preserves_output_logs_and_symlink_targets(self):
        from dj_benchmark.execution import cleanup_run_directories

        self.owned_directories()
        outside = self.root / "input"
        outside.mkdir()
        (outside / "keep").write_text("input")
        (self.root / "cache" / "external").symlink_to(outside, target_is_directory=True)
        result = cleanup_run_directories(self.root, self.root / "tmp", "owned", "scratch")
        self.assertFalse(result["errors"])
        self.assertEqual(len(result["deleted"]), 2)
        self.assertGreater(result["bytes_removed"], 0)
        for path in (
            outside / "keep",
            self.root / "output" / "payload",
            self.root / "console.log",
            self.root / "artifacts" / "payload",
        ):
            self.assertTrue(path.exists())

    def test_cleanup_identity_mismatch_and_symlink_root_refuse_all_deletion(self):
        from dj_benchmark.execution import cleanup_run_directories

        self.owned_directories()
        bad = cleanup_run_directories(self.root, self.root / "tmp", "wrong", "scratch")
        self.assertTrue(bad["errors"])
        self.assertFalse(bad["deleted"])
        cache = self.root / "cache"
        moved = self.root / "not-owned"
        cache.rename(moved)
        cache.symlink_to(moved, target_is_directory=True)
        rejected = cleanup_run_directories(self.root, self.root / "tmp", "owned", "scratch")
        self.assertFalse(rejected["deleted"])
        self.assertTrue((self.root / "tmp" / "payload").exists())
        self.assertTrue((moved / "payload").exists())

    def test_cleanup_deadline_and_artifact_policy(self):
        from dj_benchmark.execution import DeadlineExceeded, cleanup_run_directories

        self.owned_directories()

        def expired():
            raise DeadlineExceeded

        with self.assertRaises(DeadlineExceeded):
            cleanup_run_directories(self.root, self.root / "tmp", "owned", "scratch_and_artifacts", expired)
        self.assertTrue((self.root / "artifacts").exists())
        result = cleanup_run_directories(self.root, self.root / "tmp", "owned", "scratch_and_artifacts")
        self.assertEqual(len(result["deleted"]), 3)
        self.assertTrue((self.root / "output" / "payload").exists())

    def test_remote_stop_requires_terminal_confirmation(self):
        from unittest.mock import Mock

        from dj_benchmark.execution import Budget, stop_ray_job

        client = Mock()
        client.budget = Budget()
        client.status.side_effect = ["RUNNING", "STOPPED"]
        self.assertTrue(stop_ray_job(client, "submission-id", 1)["confirmed"])
        client.stop.assert_called_once_with("submission-id")
        client.status.side_effect = OSError("unreachable")
        self.assertFalse(stop_ray_job(client, "submission-id", 1)["confirmed"])

    def test_deadline_guard_interrupts_blocking_work(self):
        import signal
        import time

        from dj_benchmark.execution import Budget, DeadlineExceeded, deadline_guard

        budget = Budget()
        budget.end = time.monotonic() + 0.08
        previous = signal.getsignal(signal.SIGALRM)
        started = time.monotonic()
        with self.assertRaises(DeadlineExceeded), deadline_guard(budget):
            time.sleep(5)
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0, 0))

    def test_deadline_cleanup_and_post_loss_confirmation(self):
        import time
        from unittest.mock import Mock

        from dj_benchmark.execution import Budget, deadline_guard, run_command, stop_ray_job

        budget = Budget()
        budget.end = time.monotonic() + 0.3
        self.execution["timeout_s"] = 60
        with deadline_guard(budget, 0.1):
            result = run_command([self.python, "-c", "import time; time.sleep(60)"], self.root, self.execution, budget)
        self.assertEqual(result["status"], "deadline")
        self.assertTrue(result["cleanup_confirmed"])
        client = Mock()
        client.budget = Budget()
        original = client.budget.end
        client.stop.side_effect = OSError("response lost")
        client.status.return_value = "STOPPED"
        self.assertTrue(stop_ray_job(client, "known-id", 0.1)["confirmed"])
        self.assertEqual(client.budget.end, original)

    def test_ray_http_schema_and_auth(self):
        import io
        import os
        from unittest.mock import patch

        from dj_benchmark.execution import Budget, RayJobsClient

        client = RayJobsClient(
            {"address": "http://cluster:8265", "headers_env": {"Authorization": "DJ_TEST_TOKEN"}}, Budget()
        )
        with (
            patch.dict(os.environ, {"DJ_TEST_TOKEN": "secret"}),
            patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"submission_id":"one"}')) as request,
        ):
            client.submit("one", "python -m dj_benchmark")
        sent = request.call_args.args[0]
        self.assertEqual(sent.full_url, "http://cluster:8265/api/jobs/")
        self.assertEqual(json.loads(sent.data)["submission_id"], "one")
        self.assertEqual(sent.get_header("Authorization"), "secret")

    def test_repeated_signals_are_ignored_only_during_cleanup(self):
        import os
        import signal

        from dj_benchmark.execution import cleanup_signals

        previous = signal.getsignal(signal.SIGTERM)
        with cleanup_signals():
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGINT)
            self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_sampler_failure_cleans_spawned_process(self):
        from unittest.mock import patch

        from dj_benchmark.execution import Budget, run_command

        with patch("dj_benchmark.execution.ResourceSampler", side_effect=ValueError("probe failed")):
            result = run_command(
                [self.python, "-c", "import time; time.sleep(30)"], self.root, self.execution, Budget()
            )
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["cleanup_confirmed"])
        self.assertIn("probe failed", result["error"])

    def test_deadline_at_cleanup_entry_still_reaps_process(self):
        from unittest.mock import patch

        from dj_benchmark.execution import Budget, DeadlineExceeded, cleanup_signals, run_command

        calls = []

        def interrupted_entry():
            calls.append(1)
            if len(calls) == 1:
                raise DeadlineExceeded("清理入口竞态")
            return cleanup_signals()

        self.execution["timeout_s"] = 0.1
        with patch("dj_benchmark.execution.cleanup_signals", side_effect=interrupted_entry):
            result = run_command(
                [self.python, "-c", "import time; time.sleep(60)"], self.root, self.execution, Budget()
            )
        self.assertEqual(result["status"], "deadline")
        self.assertTrue(result["cleanup_confirmed"])
        self.assertEqual(len(calls), 2)


class RayTraceTest(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock

        from dj_benchmark.execution import Budget, RayJobsClient

        self.client = RayJobsClient({"address": "http://cluster:8265"}, Budget())
        self.process = {"pid": 123, "started_at": 2}
        self.details = {
            "type": "SUBMISSION",
            "submission_id": "bench/one",
            "job_id": "01000000",
            "status": "SUCCEEDED",
            "start_time": 1000,
            "end_time": 3000,
            "driver_node_id": "node-a",
            "driver_info": {"id": "01000000", "pid": "123", "node_ip_address": "127.0.0.1"},
        }
        task = {
            "task_id": "task-a",
            "attempt_number": 0,
            "job_id": "01000000",
            "type": "NORMAL_TASK",
            "state": "FINISHED",
            "node_id": "node-a",
            "worker_id": "worker-a",
            "worker_pid": 456,
            "parent_task_id": "driver-task",
            "required_resources": {"CPU": 1},
            "name": "MapBatches(fn)",
            "start_time_ms": 1100,
            "end_time_ms": 1600,
        }
        self.response = {
            "total": 2,
            "num_after_truncation": 2,
            "num_filtered": 2,
            "warnings": [],
            "partial_failure_warning": None,
            "result": [
                task,
                {
                    **task,
                    "attempt_number": 1,
                    "worker_id": "worker-b",
                    "worker_pid": 789,
                    "required_resources": {"CPU": 1, "memory": 10},
                    "start_time_ms": 1500,
                    "end_time_ms": 2500,
                },
            ],
        }
        self.workers = {
            worker_id: {
                "worker_id": worker_id,
                "pid": pid,
                "node_id": "node-a",
                "is_alive": False,
                "worker_launch_time_ms": 1050,
                "start_time_ms": 1080,
                "end_time_ms": 3010,
                "exit_type": "INTENDED_USER_EXIT",
                "exit_detail": "Worker force exited because its job has finished",
            }
            for worker_id, pid in (("worker-a", 456), ("worker-b", 789))
        }
        self.actors = {}

        def state(path):
            from urllib.parse import parse_qs, urlsplit

            parts = urlsplit(path)
            value = parse_qs(parts.query)["filter_values"][0]
            resource = parts.path.rsplit("/", 1)[1]
            if resource == "tasks":
                return self.response
            table = self.workers if resource == "workers" else self.actors
            return {"result": [table[value]] if value in table else []}

        self.client.request = Mock(
            side_effect=lambda method, path, **kwargs: (
                {"result": True, "data": {"result": state(path)}} if path.startswith("/api/v0/") else self.details
            )
        )

    def test_trace_binds_driver_and_preserves_attempts_and_api_contract(self):
        from urllib.parse import parse_qs, urlsplit

        trace = self.client.task_trace("bench/one", self.process)
        self.assertTrue(trace["identity_verified"])
        self.assertTrue(trace["api_snapshot_complete"])
        self.assertTrue(trace["lifetime_complete"])
        self.assertEqual(trace["execution_worker_count"], 2)
        self.assertEqual(trace["observed_worker_count"], 2)
        self.assertEqual(trace["observed_node_count"], 1)
        self.assertEqual(trace["task_attempt_count"], 2)
        self.assertEqual({w["worker_id"]: w["busy_ms"] for w in trace["workers"]}, {"worker-a": 500, "worker-b": 1000})
        (stage,) = trace["stages"]
        self.assertEqual(stage["max_concurrent_tasks"], 2)
        self.assertEqual(stage["worker_count"], 2)
        self.assertEqual(stage["span_s"], 1.4)
        self.assertEqual(stage["required_resources"], {"CPU": {"min": 1, "max": 1}, "memory": {"min": 10, "max": 10}})
        calls = self.client.request.call_args_list
        self.assertEqual(calls[0].args[1], "bench%2Fone")
        query = parse_qs(urlsplit(calls[1].args[1]).query)
        self.assertEqual(query["filter_keys"], ["job_id"])
        self.assertEqual(query["filter_values"], ["01000000"])
        self.assertEqual(query["exclude_driver"], ["false"])
        self.assertTrue(calls[1].kwargs["absolute_path"])

    def test_live_missing_or_abnormal_execution_workers_block_lifetime(self):
        for patch in ({"is_alive": True}, {"exit_type": "SYSTEM_ERROR"}, {"pid": 999}, None):
            original = dict(self.workers["worker-b"])
            if patch is None:
                del self.workers["worker-b"]
            else:
                self.workers["worker-b"].update(patch)
            trace = self.client.task_trace("bench/one", self.process)
            self.assertTrue(trace["api_snapshot_complete"])
            self.assertFalse(trace["lifetime_complete"])
            self.assertTrue(trace["lifetime_reasons"])
            self.workers["worker-b"] = original

    def test_detached_ray_data_actor_is_classified_but_foreign_detached_actor_blocks(self):
        self.response["result"][1]["actor_id"] = "actor-1"
        actor = {"class_name": "_StatsActor", "is_detached": True, "state": "ALIVE", "pid": 789, "node_id": "node-a"}
        self.actors["actor-1"] = {**actor, "ray_namespace": "_dataset_stats_actor", "name": "datasets_stats_actor"}
        self.workers["worker-b"]["is_alive"] = True
        trace = self.client.task_trace("bench/one", self.process)
        self.assertTrue(trace["lifetime_complete"])
        self.assertEqual(trace["execution_worker_count"], 1)
        roles = {w["worker_id"]: w["role"] for w in trace["workers"]}
        self.assertEqual(roles, {"worker-a": "execution", "worker-b": "detached_system_actor"})
        self.assertTrue(trace["actors"]["actor-1"]["ray_data_system_actor"])
        self.actors["actor-1"] = {**actor, "ray_namespace": "user", "name": "cache"}
        trace = self.client.task_trace("bench/one", self.process)
        self.assertFalse(trace["lifetime_complete"])
        self.assertTrue(any("detached actor" in reason for reason in trace["lifetime_reasons"]))

    def test_local_driver_job_requires_pid_and_registration_after_process_start(self):
        local = {
            **self.details,
            "type": "DRIVER",
            "submission_id": None,
            "driver_node_id": None,
            "start_time": 2100,
            "end_time": 2900,
        }
        stale = {**local, "job_id": "00000000", "start_time": 500, "end_time": 900}
        remote = {
            **local,
            "job_id": "04000000",
            "driver_info": {"id": "04000000", "pid": "123", "node_ip_address": "203.0.113.9"},
        }
        jobs = [stale, local, remote, {**local, "job_id": "02000000", "driver_info": {"pid": "7"}}]
        self.client.request.side_effect = lambda method, path, **kwargs: jobs
        self.assertEqual(self.client.driver_job(self.process)["job_id"], "01000000")
        jobs.append({**local, "job_id": "03000000"})
        with self.assertRaises(ValueError):
            self.client.driver_job(self.process)
        with self.assertRaises(ValueError):
            self.client.driver_job({"pid": 123})

    def test_identity_mismatch_never_queries_tasks(self):
        for patch in (
            {"job_id": None},
            {"submission_id": "other"},
            {"status": "RUNNING"},
            {"driver_info": {"id": "01000000", "pid": "999"}},
            {"start_time": 2500},
        ):
            original = dict(self.details)
            self.details.update(patch)
            self.client.request.reset_mock()
            trace = self.client.task_trace("bench/one", self.process)
            self.assertFalse(trace["identity_verified"])
            self.assertIsNone(trace["observed_worker_count"])
            self.assertEqual(self.client.request.call_count, 1)
            self.details = original

    def test_truncation_partial_failure_and_missing_counts_fail_closed(self):
        for patch in (
            {"total": 3},
            {"num_filtered": 3},
            {"num_filtered": None},
            {"total": True},
            {"warnings": ["events dropped"]},
            {"partial_failure_warning": "node unavailable"},
        ):
            original = dict(self.response)
            self.response.update(patch)
            trace = self.client.task_trace("bench/one", self.process)
            self.assertFalse(trace["api_snapshot_complete"])
            self.assertTrue(trace["reasons"])
            self.response = original

    def test_foreign_jobs_missing_workers_and_duplicate_attempts_fail_closed(self):
        for patch in (
            {"job_id": "other"},
            {"worker_id": None},
            {"attempt_number": 0},
            {"state": "RUNNING"},
            {"start_time_ms": None},
            {"end_time_ms": 1000},
        ):
            original = dict(self.response["result"][1])
            self.response["result"][1].update(patch)
            trace = self.client.task_trace("bench/one", self.process)
            self.assertFalse(trace["api_snapshot_complete"])
            self.assertTrue(trace["reasons"])
            self.response["result"][1] = original
        self.response["result"] = []
        self.assertIsNone(self.client.task_trace("bench/one", self.process)["observed_worker_count"])

    def test_incomplete_trace_preserves_known_lifetimes_without_claiming_total_coverage(self):
        from dj_benchmark.execution import summarize_ray_worker_resources

        self.response["result"][1].update(worker_pid=None, start_time_ms=None)
        trace = self.client.task_trace("bench/one", self.process)
        self.assertFalse(trace["api_snapshot_complete"])
        self.assertFalse(trace["lifetime_complete"])
        self.assertTrue(trace["known_workers_lifetime_complete"])
        self.assertEqual(trace["known_execution_worker_count"], 1)
        self.assertIsNone(trace["execution_worker_count"])
        self.assertTrue(trace["workers"][0]["lifecycle_verified"])
        self.assertTrue(any("worker_pid" in item["fields"] for item in trace["task_diagnostics"]))
        self.assertTrue(any("start_time_ms" in item["fields"] for item in trace["task_diagnostics"]))
        samples = [{"pid": 456, "node_id": "node-a", "reported_at": 1.2, "rss_bytes": 5, "cpu_time_s": 0.1}]
        resource = summarize_ray_worker_resources(samples, trace)
        self.assertEqual(resource["known_execution_worker_count"], 1)
        self.assertEqual(resource["sampled_worker_count"], 1)
        self.assertEqual(resource["observed_busy_coverage"], 1.0)
        self.assertIsNone(resource["execution_worker_count"])
        self.assertIsNone(resource["busy_coverage"])
        self.assertFalse(resource["complete"])

    def test_task_api_settle_rereads_and_preserves_missing_first_snapshot(self):
        from unittest.mock import patch

        initial = copy.deepcopy(self.response)
        initial["result"][1].update(worker_pid=None, start_time_ms=None)
        responses = [initial, self.response]
        original = self.client.state
        clock = [0.0]

        def state(resource, *args, **kwargs):
            return responses.pop(0) if resource == "tasks" else original(resource, *args, **kwargs)

        with (
            patch.object(self.client, "state", side_effect=state),
            patch("dj_benchmark.execution.time.monotonic", side_effect=lambda: clock[0]),
            patch("dj_benchmark.execution.time.sleep", side_effect=lambda n: clock.__setitem__(0, clock[0] + n)),
        ):
            trace = self.client.task_trace("bench/one", self.process, settle_s=1)
        self.assertTrue(trace["api_snapshot_complete"])
        self.assertTrue(trace["lifetime_complete"])
        self.assertEqual(trace["task_api_poll_count"], 2)
        self.assertFalse(trace["settle_exhausted"])
        first, last = trace["task_api_snapshots"]
        self.assertIsNone(first["tasks"][1]["start_time_ms"])
        self.assertEqual(last["tasks"][1]["start_time_ms"], 1500)
        self.assertNotEqual(first["tasks_sha256"], last["tasks_sha256"])
        self.assertFalse(trace["task_api_observations"][0]["api_snapshot_complete"])

    def test_settle_query_failure_preserves_trace_and_deadline_propagates(self):
        from unittest.mock import patch

        from dj_benchmark.execution import DeadlineExceeded, summarize_ray_worker_resources

        self.response["total"] = None
        initial = self.client._task_trace_snapshot("bench/one", self.process)
        clock = [0.0]
        with (
            patch.object(self.client, "_task_trace_snapshot", side_effect=[initial, OSError("离线"), OSError("离线")]),
            patch("dj_benchmark.execution.time.monotonic", side_effect=lambda: clock[0]),
            patch("dj_benchmark.execution.time.sleep", side_effect=lambda n: clock.__setitem__(0, clock[0] + n)),
        ):
            trace = self.client.task_trace("bench/one", self.process, settle_s=0.5)
        self.assertEqual(trace["task_api_poll_count"], 3)
        self.assertEqual(len(trace["task_api_snapshots"]), 1)
        self.assertEqual(trace["tasks"], self.response["result"])
        self.assertTrue(trace["workers"][0]["lifecycle_verified"])
        self.assertIn("离线", trace["task_api_observations"][-1]["query_error"])
        self.assertFalse(trace["lifetime_complete"])
        samples = [{"pid": 456, "node_id": "node-a", "reported_at": 1.2, "rss_bytes": 5, "cpu_time_s": 0.1}]
        self.assertEqual(summarize_ray_worker_resources(samples, trace)["sampled_worker_count"], 1)
        with patch.object(self.client, "_task_trace_snapshot", side_effect=DeadlineExceeded("截止")):
            with self.assertRaises(DeadlineExceeded):
                self.client.task_trace("bench/one", self.process, settle_s=1)

    def test_settle_recovers_from_initial_query_failure(self):
        from unittest.mock import patch

        final = self.client._task_trace_snapshot("bench/one", self.process)
        clock = [0.0]
        with (
            patch.object(self.client, "_task_trace_snapshot", side_effect=[OSError("暂不可读"), final]),
            patch("dj_benchmark.execution.time.monotonic", side_effect=lambda: clock[0]),
            patch("dj_benchmark.execution.time.sleep", side_effect=lambda n: clock.__setitem__(0, clock[0] + n)),
        ):
            trace = self.client.task_trace("bench/one", self.process, settle_s=1)
        self.assertTrue(trace["lifetime_complete"])
        self.assertEqual(trace["task_api_poll_count"], 2)
        self.assertIn("query_error", trace["task_api_observations"][0])

    def test_duplicate_attempt_pid_conflict_cannot_attribute_resources(self):
        from dj_benchmark.execution import summarize_ray_worker_resources

        for patch in ({"worker_pid": 999}, {"worker_pid": 999, "parent_task_id": None}, {"node_id": "other"}):
            with self.subTest(patch=patch):
                self.response["result"].append({**self.response["result"][0], **patch})
                self.response.update(total=3, num_filtered=3, num_after_truncation=3)
                trace = self.client.task_trace("bench/one", self.process)
                worker = next(w for w in trace["workers"] if w["worker_id"] == "worker-a")
                self.assertEqual(worker["role"], "ambiguous_identity")
                self.assertFalse(worker["lifecycle_verified"])
                self.assertEqual(worker["task_attempts"], 1)
                samples = [{"pid": 456, "node_id": "node-a", "reported_at": 1.2, "rss_bytes": 5, "cpu_time_s": 0.1}]
                self.assertEqual(summarize_ray_worker_resources(samples, trace)["sampled_worker_count"], 0)
                self.response["result"].pop()

    def test_missing_all_task_times_keeps_resources_but_busy_coverage_unknown(self):
        from dj_benchmark.execution import summarize_ray_worker_resources

        for task in self.response["result"]:
            task.update(start_time_ms=None, end_time_ms=None)
        trace = self.client.task_trace("bench/one", self.process)
        samples = [
            {"pid": pid, "node_id": "node-a", "reported_at": 1.2, "rss_bytes": 5, "cpu_time_s": 0.1}
            for pid in (456, 789)
        ]
        resource = summarize_ray_worker_resources(samples, trace)
        self.assertEqual(resource["sampled_worker_count"], 2)
        self.assertEqual(resource["worker_peak_rss_bytes_max"], 5)
        for key in ("observed_busy_coverage", "observed_rss_busy_coverage", "observed_cpu_busy_coverage"):
            self.assertIsNone(resource[key])
        self.assertFalse(resource["complete"])

    def test_permanently_missing_task_time_exhausts_settle_and_keeps_partial_scope(self):
        from unittest.mock import patch

        self.response["result"][1]["start_time_ms"] = 2**64 - 1
        clock = [0.0]
        with (
            patch("dj_benchmark.execution.time.monotonic", side_effect=lambda: clock[0]),
            patch("dj_benchmark.execution.time.sleep", side_effect=lambda n: clock.__setitem__(0, clock[0] + n)),
        ):
            trace = self.client.task_trace("bench/one", self.process, settle_s=0.5)
        self.assertEqual(trace["task_api_poll_count"], 3)
        self.assertTrue(trace["settle_exhausted"])
        self.assertFalse(trace["lifetime_complete"])
        self.assertEqual(trace["known_execution_worker_count"], 2)
        self.assertEqual(trace["workers"][1]["busy_ms"], 0)
        self.assertFalse(trace["stages"][0]["snapshot_complete"])
        self.assertTrue(any("起止时间" in reason for reason in trace["reasons"]))

    def test_conflicting_worker_pid_and_missing_actor_do_not_receive_resources(self):
        task = {**self.response["result"][0], "task_id": "conflict", "worker_pid": 999}
        self.response["result"].append(task)
        self.response.update(total=3, num_filtered=3, num_after_truncation=3)
        trace = self.client.task_trace("bench/one", self.process)
        worker = next(w for w in trace["workers"] if w["worker_id"] == "worker-a")
        self.assertEqual(worker["role"], "ambiguous_identity")
        self.assertFalse(worker["lifecycle_verified"])
        self.assertNotIn("lifecycle", worker)
        self.response["result"].pop()
        self.response.update(total=2, num_filtered=2, num_after_truncation=2)
        self.response["result"][1]["actor_id"] = "missing"
        trace = self.client.task_trace("bench/one", self.process)
        self.assertEqual(trace["workers"][1]["role"], "unknown_actor_role")
        self.assertFalse(trace["known_workers_lifetime_complete"])

    def test_mismatched_worker_lifecycle_is_not_attributed_and_query_failure_keeps_trace(self):
        from unittest.mock import patch

        from dj_benchmark.execution import summarize_ray_worker_resources

        self.workers["worker-a"]["pid"] = 999
        trace = self.client.task_trace("bench/one", self.process)
        worker = trace["workers"][0]
        self.assertFalse(worker["lifecycle_verified"])
        self.assertNotIn("lifecycle", worker)
        samples = [{"pid": 456, "node_id": "node-a", "reported_at": 1.2, "rss_bytes": 5, "cpu_time_s": 0.1}]
        self.assertEqual(summarize_ray_worker_resources(samples, trace)["sampled_worker_count"], 0)
        with patch.object(self.client, "worker_lifecycle", side_effect=OSError("节点不可读")):
            trace = self.client.task_trace("bench/one", self.process)
        self.assertTrue(trace["api_snapshot_complete"])
        self.assertFalse(trace["lifetime_complete"])
        self.assertEqual(len(trace["tasks"]), 2)
        self.assertTrue(any("查询失败" in reason for reason in trace["lifetime_reasons"]))

    def test_ray_baseline_gate_follows_trace_lifetime_and_resource_evidence(self):
        from dj_benchmark.execution import summarize_ray_worker_resources
        from dj_benchmark.runner import _gates

        recipe = {"process": [{"op": {"num_proc": 1}}], "executor_type": "ray", "np": 1, "auto_op_parallelism": False}
        trace = self.client.task_trace("bench/one", self.process)
        samples = [
            {
                "tick": 0,
                "source": "local_psutil",
                "reported_at": 1.2,
                "node_id": "node-a",
                "pid": pid,
                "rss_bytes": 5,
                "cpu_time_s": 0.5,
            }
            for pid in (456, 789)
        ]

        def gate(trace, samples):
            result = {
                "status": "success",
                "correctness_passed": True,
                "input_unchanged": True,
                "cleanup_confirmed": True,
                "recipe": recipe,
                "semantic_verified": True,
                "wall_time_s": 40,
                "op_time_s": 31,
                "environment": {"instance_type": "test", "git_commit": "abc", "git_dirty": False},
                "is_warmup": False,
                "process_environment_verified": True,
                "validation_identity": "abc",
                "validation_unchanged": True,
                "ray_topology": {"alive_node_count": 1},
                "ray_task_trace": trace,
                "ray_worker_resources": summarize_ray_worker_resources(samples, trace),
            }
            _gates(result, {"level": "L1", "environment": {}}, {"min_op_time_s": 30})
            self.assertTrue(result["valid"])
            return [reason for reason in result["baseline_exclusion_reasons"] if "Ray" in reason]

        self.assertEqual(gate(trace, samples), [])
        self.assertTrue(any("覆盖率" in reason for reason in gate(trace, samples[:1])))
        self.assertTrue(any("生命周期" in reason for reason in gate({**trace, "lifetime_complete": False}, samples)))
        self.assertTrue(any("完整性" in reason for reason in gate({**trace, "api_snapshot_complete": False}, samples)))


class RayWorkerResourceTest(unittest.TestCase):
    def setUp(self):
        life = {"worker_launch_time_ms": 1000, "start_time_ms": 1100, "end_time_ms": 3000}
        self.trace = {
            "identity_verified": True,
            "api_snapshot_complete": True,
            "lifetime_complete": True,
            "job_window_ms": [900, 2900],
            "workers": [
                {"worker_id": "a", "pid": 10, "node_id": "n", "role": "execution", "busy_ms": 900, "lifecycle": life},
                {"worker_id": "b", "pid": 11, "node_id": "n", "role": "execution", "busy_ms": 100, "lifecycle": life},
                {"worker_id": "s", "pid": 12, "node_id": "n", "role": "detached_system_actor", "busy_ms": 5},
            ],
        }

    @staticmethod
    def sample(pid, moment, tick=0):
        return {"tick": tick, "source": "local_psutil", "reported_at": moment, "node_id": "n", "pid": pid}

    def test_attribution_requires_node_pid_and_worker_lifetime(self):
        from dj_benchmark.execution import summarize_ray_worker_resources

        samples = [
            {**self.sample(10, 1.5), "rss_bytes": 100, "cpu_time_s": 1.0},
            {**self.sample(10, 2.5, tick=1), "rss_bytes": 300, "cpu_time_s": 3.5},
            {**self.sample(11, 2.5, tick=1), "rss_bytes": 50, "cpu_time_s": 9.0},
            # PID 复用：同 PID 在 worker 退出后的采样不归属。
            {**self.sample(11, 3.5, tick=2), "rss_bytes": 10**9, "cpu_time_s": 99.0},
            {**self.sample(12, 2.0), "rss_bytes": 10**9},
            {**self.sample(10, 2.0), "node_id": "other", "rss_bytes": 10**9},
            {**self.sample(10, 2.0), "source": "dashboard", "worker_id": "x", "rss_bytes": 10**9},
        ]
        summary = summarize_ray_worker_resources(samples, self.trace, {"ticks": 3})
        self.assertEqual(summary["execution_worker_count"], 2)
        self.assertEqual(summary["sampled_worker_count"], 2)
        self.assertEqual(summary["busy_coverage"], 1.0)
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["worker_peak_rss_bytes_max"], 300)
        self.assertEqual(summary["workers_rss_sum_peak_bytes"], 350)
        self.assertEqual(summary["cpu_time_lower_bound_s"], 2.5)
        self.assertEqual(summary["sampler"], {"ticks": 3})

    def test_incomplete_or_unknown_trace_never_claims_full_resource_coverage(self):
        from dj_benchmark.execution import summarize_ray_worker_resources

        samples = [{**self.sample(pid, 2.0), "rss_bytes": 5, "cpu_time_s": 1} for pid in (10, 11)]
        trace = {**self.trace, "api_snapshot_complete": False}
        summary = summarize_ray_worker_resources(samples, trace)
        self.assertEqual(summary["known_execution_worker_count"], 2)
        self.assertEqual(summary["observed_busy_coverage"], 1.0)
        self.assertIsNone(summary["execution_worker_count"])
        self.assertIsNone(summary["busy_coverage"])
        self.assertFalse(summary["complete"])
        summary = summarize_ray_worker_resources([], {"workers": []})
        self.assertIsNone(summary["execution_worker_count"])
        self.assertEqual(summary["known_execution_worker_count"], 0)
        self.assertFalse(summary["trace_complete"])

    def test_zero_busy_time_does_not_fallback_to_worker_count_coverage(self):
        from dj_benchmark.execution import summarize_ray_worker_resources

        for worker in self.trace["workers"]:
            worker["busy_ms"] = 0
        samples = [{**self.sample(pid, 2.0), "rss_bytes": 5, "cpu_time_s": 1} for pid in (10, 11)]
        summary = summarize_ray_worker_resources(samples, self.trace)
        self.assertIsNone(summary["busy_coverage"])
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["sampled_worker_count"], 2)

    def test_coverage_is_weighted_by_busy_time(self):
        from dj_benchmark.execution import summarize_ray_worker_resources

        summary = summarize_ray_worker_resources(
            [{**self.sample(11, 2.0), "rss_bytes": 1, "cpu_time_s": 0}], self.trace
        )
        self.assertAlmostEqual(summary["busy_coverage"], 0.1)
        self.assertFalse(summary["complete"])
        self.assertEqual([w["worker_id"] for w in summary["unsampled_workers"]], ["a"])
        summary = summarize_ray_worker_resources(
            [{**self.sample(10, 2.0), "rss_bytes": 1, "cpu_time_s": 0}], self.trace
        )
        self.assertAlmostEqual(summary["busy_coverage"], 0.9)
        self.assertFalse(summary["complete"])
        self.assertFalse(summarize_ray_worker_resources([], {"workers": []})["complete"])

    def test_samples_without_rss_or_cpu_do_not_count_as_coverage(self):
        from dj_benchmark.execution import summarize_ray_worker_resources

        bare = [self.sample(10, 2.0), self.sample(11, 2.0)]
        summary = summarize_ray_worker_resources(bare, self.trace)
        self.assertEqual(summary["busy_coverage"], 0)
        self.assertFalse(summary["complete"])
        rss_only = [{**s, "rss_bytes": 5} for s in bare]
        summary = summarize_ray_worker_resources(rss_only, self.trace)
        self.assertEqual(summary["rss_busy_coverage"], 1.0)
        self.assertEqual(summary["cpu_busy_coverage"], 0)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["sampled_worker_count"], 0)

    def test_missing_time_sentinels_and_older_process_are_not_attributed(self):
        from dj_benchmark.execution import summarize_ray_worker_resources

        missing = {"worker_launch_time_ms": 2**64 - 1, "worker_launched_time_ms": 0, "start_time_ms": 1100}
        self.trace["workers"][0]["lifecycle"] = {**missing, "end_time_ms": 3000}
        metrics = {"rss_bytes": 5, "cpu_time_s": 1.0}
        summary = summarize_ray_worker_resources([{**self.sample(10, 0.5), **metrics}], self.trace)
        self.assertEqual(summary["sampled_worker_count"], 0)
        summary = summarize_ray_worker_resources([{**self.sample(10, 1.2), **metrics}], self.trace)
        self.assertEqual(summary["sampled_worker_count"], 1)
        # 启动请求后仍存活、占用同一 PID 的旧进程不归属。
        old = {**self.sample(11, 1.01), **metrics, "create_time": 0.2}
        new = {**self.sample(11, 1.5), **metrics, "create_time": 1.02}
        summary = summarize_ray_worker_resources([old, new], self.trace)
        (worker,) = summary["workers"]
        self.assertEqual((worker["worker_id"], worker["samples"]), ("b", 1))
        self.trace["workers"][1]["lifecycle"] = {"start_time_ms": 2**64 - 1, "end_time_ms": 0}
        self.assertEqual(summarize_ray_worker_resources([new], self.trace)["sampled_worker_count"], 0)

    def test_sampler_stops_between_nodes(self):
        from unittest.mock import Mock

        from dj_benchmark.execution import RayWorkerSampler

        client = Mock()
        client.topology.return_value = {"nodes": [{"raylet": {"nodeId": "n", "state": "ALIVE"}}]}
        with tempfile.TemporaryDirectory() as folder:
            sampler = RayWorkerSampler(client, Path(folder) / "samples.jsonl", 0.1)
            sampler._stop.set()
            with sampler.path.open("a") as stream:
                sampler._tick(stream)
        client.request.assert_not_called()

    def test_dashboard_sampler_keeps_workers_without_core_stats_and_dedupes_reports(self):
        from unittest.mock import Mock

        from dj_benchmark.execution import RayWorkerSampler, ray_node_state

        node = {"raylet": {"nodeId": "n", "state": "ALIVE", "nodeManagerAddress": "10.255.0.1"}}
        self.assertEqual(ray_node_state(node), "ALIVE")
        self.assertEqual(ray_node_state({"state": "DEAD", **node}), "DEAD")
        detail = {
            "now": 2.0,
            "workers": [
                {"pid": 10, "memoryInfo": {"rss": 7}, "cpuTimes": {"user": 1, "system": 2}},
                {"pid": 12, "coreWorkerStats": [{"workerId": "s", "jobId": "01"}]},
            ],
        }
        client = Mock()
        client.topology.return_value = {"nodes": [node, {"raylet": {"nodeId": "d", "state": "DEAD"}}]}
        client.request.return_value = {"data": {"detail": detail}}
        with tempfile.TemporaryDirectory() as folder:
            sampler = RayWorkerSampler(client, Path(folder) / "samples.jsonl", 0.1)
            sampler.DASHBOARD_MIN_INTERVAL_S = 0
            with sampler.path.open("a") as stream:
                sampler._tick(stream)
                sampler._tick(stream)
            lines = sampler.path.read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual([(s["pid"], s["worker_id"]) for s in sampler.samples], [(10, None), (12, "s")])
        self.assertEqual(sampler.samples[0]["cpu_time_s"], 3)
        self.assertEqual(sampler.meta()["dashboard_nodes"], ["n"])
        self.assertEqual(sampler.meta()["local_psutil_nodes"], [])
        self.assertEqual(sampler.interval, 0.2)

    def test_local_sampler_reads_raylet_children(self):
        import subprocess
        import sys
        from unittest.mock import Mock, patch

        import psutil

        from dj_benchmark.execution import RayWorkerSampler

        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        node = {"raylet": {"nodeId": "n", "state": "ALIVE", "nodeManagerAddress": "127.0.0.1"}}
        client = Mock()
        client.topology.return_value = {"nodes": [node]}
        with tempfile.TemporaryDirectory() as folder:
            sampler = RayWorkerSampler(client, Path(folder) / "samples.jsonl", 0.5)
            with patch.object(sampler, "_raylet", return_value=psutil.Process()):
                with sampler.path.open("a") as stream:
                    sampler._tick(stream)
        client.request.assert_not_called()
        sample = next(s for s in sampler.samples if s["pid"] == child.pid)
        self.assertEqual(sample["source"], "local_psutil")
        self.assertGreater(sample["rss_bytes"], 0)
        self.assertEqual(sampler.meta()["local_psutil_nodes"], ["n"])


class RunnerTest(unittest.TestCase):
    def setUp(self):
        import sys

        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input.jsonl"
        self.input.write_text('{"id":1,"text":"a"}\n', encoding="utf-8")
        self.fake = self.root / "fake.py"
        self.fake.write_text(
            """import argparse, pathlib, shutil, yaml
parser = argparse.ArgumentParser()
parser.add_argument('--config')
parser.add_argument('--debug', action='store_true')
args = parser.parse_args()
cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
shutil.copyfile(cfg['dataset_path'], cfg['export_path'])
print('Op [fake_mapper] running with number of procs:1')
print('[1/1] OP [fake_mapper] Done in 31.000s. Left 1 samples.')
""",
            encoding="utf-8",
        )
        self.config = {
            "name": "unit-test",
            "output_dir": str(self.root / "results"),
            "recipe": {"dataset_path": str(self.input), "process": [{"fake_mapper": {}}]},
            "execution": {
                "command": [sys.executable, str(self.fake)],
                "warmups": 1,
                "repeats": 2,
                "gpu": False,
                "timeout_s": 3,
                "cleanup_grace_s": 0.1,
                "temp_root": str(self.root),
            },
            "validation": {"kind": "mapper", "golden": str(self.input), "id_key": "id"},
        }
        self.path = self.root / "suite.yaml"

    def suite(self):
        self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        return load_suite(self.path)

    def test_runner_outputs_report_and_resume(self):
        from dj_benchmark.report import write_reports
        from dj_benchmark.runner import run_suite

        suite = self.suite()
        self.assertEqual(run_suite(suite), 0)
        root = Path(suite["output_dir"])
        self.assertEqual(len(list(root.glob("runs/*/result.json"))), 3)
        report = write_reports(root)
        self.assertEqual(report["groups"][0]["n_valid"], 2)
        self.assertEqual(report["groups"][0]["n_warmup"], 1)
        self.assertFalse(report["passed"])
        self.assertTrue((root / "summary.csv").exists())
        self.assertEqual(run_suite(suite, resume=True), 0)
        self.assertEqual(len(list(root.glob("runs/*/result.json"))), 3)
        with self.assertRaises(ConfigError):
            run_suite(suite)

    def test_soak_runs_until_actual_duration_and_enforces_run_cap(self):
        from dj_benchmark.report import write_reports
        from dj_benchmark.runner import run_suite

        self.config["level"] = "L4"
        self.config["execution"].update(warmups=0, repeats=1, soak_duration_s=0.5, max_runs=10)
        self.config["statistics"] = {"rerun_high_cv": False}
        suite = self.suite()
        self.assertEqual(run_suite(suite), 0)
        root = Path(suite["output_dir"])
        summary = write_reports(root)["groups"][0]["stability"]
        self.assertTrue(summary["duration_achieved"])
        self.assertGreaterEqual(summary["successful_processing_s"], 0.5)
        count = len(list(root.glob("runs/*/result.json")))
        self.assertEqual(run_suite(suite, resume=True), 0)
        self.assertEqual(len(list(root.glob("runs/*/result.json"))), count)
        self.config["output_dir"] = str(self.root / "capped")
        self.config["execution"].update(soak_duration_s=10, max_runs=2)
        capped = self.suite()
        self.assertEqual(run_suite(capped), 1)
        report = write_reports(Path(capped["output_dir"]))
        self.assertEqual(report["totals"]["runs"], 2)
        self.assertFalse(report["groups"][0]["stability"]["duration_achieved"])
        self.assertFalse(report["passed"])

    def _identity_source(self):
        folder = self.root / "identity-source" / "dj_benchmark"
        folder.mkdir(parents=True)
        source = folder / "resources.py"
        source.write_text("# 原始源码\n", encoding="utf-8")
        return source

    def test_actual_source_change_during_process_aborts_without_retry_and_keeps_evidence(self):
        from unittest.mock import patch

        from dj_benchmark.report import write_reports
        from dj_benchmark.runner import run_suite

        source = self._identity_source()
        self.fake.write_text(self.fake.read_text() + f"\npathlib.Path({str(source)!r}).write_text('# 已变化')\n")
        self.config["execution"].update(warmups=0, repeats=3, retries=2, fail_fast=False)
        suite = self.suite()
        with patch("dj_benchmark.resources.__file__", str(source)):
            self.assertEqual(run_suite(suite), 1)
            with self.assertRaisesRegex(ConfigError, "漂移"):
                run_suite(suite, resume=True)
        root = Path(suite["output_dir"])
        paths = list(root.glob("runs/*/result.json"))
        self.assertEqual(len(paths), 1)
        row = json.loads(paths[0].read_text())
        self.assertEqual(row["status"], "identity_drift")
        self.assertFalse(row["valid"])
        self.assertFalse(row["source_environment_unchanged"])
        self.assertTrue((paths[0].parent / "console.log").exists())
        self.assertTrue((paths[0].parent / "output" / "data.jsonl").exists())
        self.assertTrue((paths[0].parent / "cache").exists())
        checks = [json.loads(line) for line in (paths[0].parent / "identity_checks.jsonl").read_text().splitlines()]
        self.assertEqual(checks[-1]["phase"], "after_process")
        self.assertIn("source_sha256", checks[-1]["changed_fields"])
        report = write_reports(root)
        self.assertFalse(report["passed"])
        self.assertTrue(report["identity_drift"])
        self.assertTrue(any("禁止正式聚合" in reason for reason in report["groups"][0]["exclusion_reasons"]))

    def test_source_change_by_setup_prevents_operator_launch(self):
        import sys
        from unittest.mock import patch

        from dj_benchmark.runner import run_suite

        source = self._identity_source()
        self.config["execution"].update(
            warmups=0,
            repeats=2,
            before_run=[
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(source)!r}).write_text('# setup改变源码')",
            ],
        )
        suite = self.suite()
        with patch("dj_benchmark.resources.__file__", str(source)):
            self.assertEqual(run_suite(suite), 1)
        path = next(Path(suite["output_dir"]).glob("runs/*/result.json"))
        self.assertEqual(json.loads(path.read_text())["status"], "identity_drift")
        self.assertTrue((path.parent / "before_run.log").exists())
        self.assertFalse((path.parent / "console.log").exists())

    def test_coordinator_drift_between_slots_preserves_prior_result_and_blocks_resume(self):
        from unittest.mock import patch

        from dj_benchmark.runner import check_environment_identity, run_suite

        source = self._identity_source()
        self.config["execution"].update(warmups=1, repeats=2, retries=2, fail_fast=False)
        suite = self.suite()
        calls = []

        def check(*args, **kwargs):
            if args[4] == "coordinator_before_run":
                calls.append(args[4])
                if len(calls) == 2:
                    source.write_text("# 下一槽位前漂移")
            return check_environment_identity(*args, **kwargs)

        with (
            patch("dj_benchmark.resources.__file__", str(source)),
            patch("dj_benchmark.runner.check_environment_identity", side_effect=check),
        ):
            self.assertEqual(run_suite(suite), 1)
        root = Path(suite["output_dir"])
        rows = [json.loads(path.read_text()) for path in root.glob("runs/*/result.json")]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["valid"])
        self.assertTrue(rows[0]["is_warmup"])
        self.assertTrue((root / "identity_drift.json").exists())
        checks = [json.loads(line) for line in (root / "identity_checks.jsonl").read_text().splitlines()]
        self.assertEqual(checks[-1]["phase"], "coordinator_before_run")
        self.assertFalse(checks[-1]["passed"])

    def test_identity_read_failure_after_process_is_not_treated_as_unchanged(self):
        from unittest.mock import patch

        from dj_benchmark.runner import environment_info, run_suite

        changed = self.root / "identity-unreadable"
        self.fake.write_text(self.fake.read_text() + f"\npathlib.Path({str(changed)!r}).touch()\n")
        self.config["execution"].update(warmups=0, repeats=2, retries=2, fail_fast=False)
        suite = self.suite()

        def detect(*args, **kwargs):
            if changed.exists():
                raise OSError("源码暂时不可读")
            return environment_info(*args, **kwargs)

        with patch("dj_benchmark.runner.environment_info", side_effect=detect):
            self.assertEqual(run_suite(suite), 1)
        root = Path(suite["output_dir"])
        path = next(root.glob("runs/*/result.json"))
        row = json.loads(path.read_text())
        self.assertEqual(row["status"], "identity_drift")
        self.assertFalse(row["valid"])
        self.assertIn("不可读", row["error"])
        self.assertTrue((root / "identity_drift.json").exists())

    def test_fault_source_drift_prevents_checkpoint_recovery_launch(self):
        from unittest.mock import patch

        from dj_benchmark.runner import inject_fault, run_suite

        source = self._identity_source()
        self._fault_fake()
        self.config["execution"]["warmups"] = 0
        self.config["recipe"]["use_checkpoint"] = True
        self.config["fault"] = {"signal": "SIGINT", "after_s": 0.5, "require_checkpoint_resume": True}
        suite = self.suite()

        def inject(*args, **kwargs):
            row = inject_fault(*args, **kwargs)
            source.write_text("# 故障后恢复前漂移")
            return row

        with (
            patch("dj_benchmark.resources.__file__", str(source)),
            patch("dj_benchmark.runner.inject_fault", side_effect=inject),
        ):
            self.assertEqual(run_suite(suite), 1)
        path = next(Path(suite["output_dir"]).glob("runs/*/result.json"))
        row = json.loads(path.read_text())
        self.assertEqual(row["status"], "identity_drift")
        self.assertTrue(row["fault"]["cleanup_confirmed"])
        self.assertTrue((path.parent / "fault_console.log").exists())
        self.assertFalse((path.parent / "console.log").exists())

    def test_remote_environment_is_separately_pinned_and_drift_stops_new_submissions(self):
        from unittest.mock import patch

        from dj_benchmark.execution import atomic_json
        from dj_benchmark.runner import environment_identity, environment_info, run_suite

        self.config["execution"].update(
            backend="ray_jobs",
            warmups=1,
            repeats=2,
            retries=2,
            fail_fast=False,
            ray_jobs={"address": "http://cluster:8265", "shared_root": str(self.root)},
        )
        suite = self.suite()
        remote = environment_info(self.root)
        remote.update(source_root="/remote/frozen-source", packages={"ray": "remote-version"})
        calls = []

        def run(group, execution, statistics, run_dir, budget, index, warmup, attempt):
            calls.append(copy.deepcopy(execution.get("_worker_environment")))
            actual = copy.deepcopy(remote)
            if len(calls) == 2:
                actual["packages"]["ray"] = "different-version"
            row = {
                "run_id": run_dir.name,
                "group_id": group["group_id"],
                "status": "success",
                "valid": True,
                "baseline_eligible": False,
                "repeat_index": index,
                "is_warmup": warmup,
                "cleanup_confirmed": True,
                "environment": actual,
                "source_environment_unchanged": True,
            }
            atomic_json(run_dir / "result.json", row)
            return row

        with patch("dj_benchmark.runner._remote_run", side_effect=run):
            self.assertEqual(run_suite(suite), 1)
        self.assertEqual(len(calls), 2)
        self.assertIsNone(calls[0])
        self.assertEqual(calls[1], environment_identity(remote))
        rows = [json.loads(path.read_text()) for path in Path(suite["output_dir"]).glob("runs/*/result.json")]
        self.assertEqual(sorted(row["status"] for row in rows), ["identity_drift", "success"])

    def test_remote_worker_drift_flag_stops_even_when_job_status_is_failed(self):
        from unittest.mock import patch

        from dj_benchmark.execution import atomic_json
        from dj_benchmark.runner import run_suite

        self.config["execution"].update(
            backend="ray_jobs",
            warmups=0,
            repeats=2,
            retries=2,
            fail_fast=False,
            ray_jobs={"address": "http://cluster:8265", "shared_root": str(self.root)},
        )
        suite = self.suite()

        def run(group, execution, statistics, run_dir, budget, index, warmup, attempt):
            row = {
                "run_id": run_dir.name,
                "group_id": group["group_id"],
                "status": "failed",
                "valid": False,
                "repeat_index": index,
                "is_warmup": warmup,
                "cleanup_confirmed": True,
                "source_environment_unchanged": False,
                "error": "远端身份漂移",
            }
            atomic_json(run_dir / "result.json", row)
            return row

        with patch("dj_benchmark.runner._remote_run", side_effect=run) as submit:
            self.assertEqual(run_suite(suite), 1)
        self.assertEqual(submit.call_count, 1)
        self.assertTrue((Path(suite["output_dir"]) / "identity_drift.json").exists())

    def test_initial_identity_read_failures_abort_instead_of_retrying(self):
        from unittest.mock import patch

        from dj_benchmark.runner import environment_info, run_suite

        self.config["execution"].update(warmups=0, repeats=2, retries=2, fail_fast=False)
        for target in (1, 4):
            with self.subTest(call=target):
                self.config["output_dir"] = str(self.root / f"initial-error-{target}")
                suite = self.suite()
                calls = []

                def detect(*args, **kwargs):
                    calls.append(1)
                    if len(calls) == target:
                        raise OSError("首次身份读取失败")
                    return environment_info(*args, **kwargs)

                with patch("dj_benchmark.runner.environment_info", side_effect=detect):
                    self.assertEqual(run_suite(suite), 1)
                root = Path(suite["output_dir"])
                self.assertTrue((root / "identity_drift.json").exists())
                paths = list(root.glob("runs/*/result.json"))
                self.assertEqual(len(paths), 0 if target == 1 else 1)
                if paths:
                    self.assertEqual(json.loads(paths[0].read_text())["status"], "identity_drift")
                    self.assertFalse((paths[0].parent / "console.log").exists())

    def test_initial_native_library_read_failure_is_identity_drift(self):
        from unittest.mock import patch

        from dj_benchmark.runner import run_suite

        self.config["execution"].update(warmups=0, repeats=2, retries=2, fail_fast=False)
        suite = self.suite()
        with patch("dj_benchmark.runner.native_library_info", side_effect=OSError("动态库不可读")):
            self.assertEqual(run_suite(suite), 1)
        root = Path(suite["output_dir"])
        paths = list(root.glob("runs/*/result.json"))
        self.assertEqual(len(paths), 1)
        self.assertEqual(json.loads(paths[0].read_text())["status"], "identity_drift")
        self.assertTrue((root / "identity_drift.json").exists())

    def test_invalid_source_syntax_is_persisted_as_identity_drift(self):
        from unittest.mock import patch

        from dj_benchmark.runner import run_suite

        source = self._identity_source()
        package = source.parent.parent / "data_juicer"
        package.mkdir()
        init = package / "__init__.py"
        init.write_text("__version__ = '1.0'\n")
        self.fake.write_text(self.fake.read_text() + f"\npathlib.Path({str(init)!r}).write_text('invalid : :')\n")
        self.config["execution"].update(warmups=0, repeats=2, retries=2, fail_fast=False)
        suite = self.suite()
        with patch("dj_benchmark.resources.__file__", str(source)):
            self.assertEqual(run_suite(suite), 1)
        root = Path(suite["output_dir"])
        path = next(root.glob("runs/*/result.json"))
        self.assertEqual(json.loads(path.read_text())["status"], "identity_drift")
        checks = [json.loads(line) for line in (path.parent / "identity_checks.jsonl").read_text().splitlines()]
        self.assertIn("SyntaxError", checks[-1]["error"])
        self.assertFalse(checks[-1]["passed"])
        self.assertTrue((root / "identity_drift.json").exists())

    def test_failed_remote_first_run_still_pins_identity_before_preparation(self):
        from unittest.mock import patch

        from dj_benchmark.runner import environment_info, prepare_manifest, run_once, run_suite

        self.config["execution"].update(
            backend="ray_jobs",
            warmups=1,
            repeats=2,
            retries=2,
            fail_fast=False,
            ray_jobs={"address": "http://cluster:8265", "shared_root": str(self.root)},
        )
        suite = self.suite()
        remote = environment_info(self.root)
        remote.update(source_root="/remote/frozen-source", packages={"ray": "A"})
        submissions = []

        def run(group, execution, statistics, run_dir, budget, index, warmup, attempt):
            submissions.append(copy.deepcopy(execution.get("_worker_environment")))
            current = copy.deepcopy(remote)
            if len(submissions) > 1:
                current["packages"]["ray"] = "B"
            child = {**execution, "backend": "local", "ray_trace_by_coordinator": True}

            def manifest(*args):
                if len(submissions) == 1:
                    raise OSError("测量准备失败但身份已读到")
                return prepare_manifest(*args)

            with (
                patch("dj_benchmark.runner.environment_info", return_value=current),
                patch("dj_benchmark.runner.prepare_manifest", side_effect=manifest),
            ):
                return run_once(group, child, statistics, run_dir, budget, index, warmup, attempt)

        with patch("dj_benchmark.runner._remote_run", side_effect=run):
            self.assertEqual(run_suite(suite), 1)
        self.assertEqual(len(submissions), 2)
        self.assertEqual(submissions[1]["packages"], {"ray": "A"})
        root = Path(suite["output_dir"])
        self.assertEqual(
            json.loads((root / "execution_environment_binding.json").read_text())["packages"], {"ray": "A"}
        )
        rows = [json.loads(path.read_text()) for path in root.glob("runs/*/result.json")]
        self.assertEqual(sorted(row["status"] for row in rows), ["failed", "identity_drift"])
        self.assertTrue((root / "identity_drift.json").exists())

    def test_coordinator_worker_anchor_write_failure_aborts_without_retry(self):
        from unittest.mock import patch

        from dj_benchmark.execution import atomic_json
        from dj_benchmark.runner import environment_info, run_suite

        self.config["execution"].update(
            backend="ray_jobs",
            warmups=0,
            repeats=2,
            retries=2,
            fail_fast=False,
            ray_jobs={"address": "http://cluster:8265", "shared_root": str(self.root)},
        )
        suite = self.suite()
        remote = environment_info(self.root)

        def run(group, execution, statistics, run_dir, budget, index, warmup, attempt):
            row = {
                "run_id": run_dir.name,
                "group_id": group["group_id"],
                "status": "failed",
                "valid": False,
                "baseline_eligible": False,
                "repeat_index": index,
                "is_warmup": warmup,
                "cleanup_confirmed": True,
                "environment": remote,
                "execution_environment_identity": remote,
            }
            atomic_json(run_dir / "result.json", row)
            return row

        def write(path, value):
            if Path(path).name == "execution_environment_binding.json":
                raise OSError("协调端锚点不可写")
            return atomic_json(path, value)

        with (
            patch("dj_benchmark.runner._remote_run", side_effect=run) as submit,
            patch("dj_benchmark.runner.atomic_json", side_effect=write),
        ):
            self.assertEqual(run_suite(suite), 1)
        self.assertEqual(submit.call_count, 1)
        root = Path(suite["output_dir"])
        self.assertTrue((root / "identity_drift.json").exists())
        row = json.loads(next(root.glob("runs/*/result.json")).read_text())
        self.assertEqual(row["status"], "identity_drift")
        self.assertFalse(row["source_environment_unchanged"])

    def test_actual_explicit_media_library_change_aborts_and_keeps_evidence(self):
        from dj_benchmark.runner import run_suite

        folder = self.root / "media-libraries"
        folder.mkdir()
        library = folder / "libavutil-test.dylib"
        library.write_bytes(b"initial media library")
        self.fake.write_text(self.fake.read_text() + f"\npathlib.Path({str(library)!r}).write_bytes(b'changed')\n")
        self.config["execution"].update(
            warmups=0,
            repeats=2,
            retries=2,
            fail_fast=False,
            env={"DYLD_LIBRARY_PATH": str(folder), "LD_LIBRARY_PATH": str(folder)},
        )
        suite = self.suite()
        self.assertEqual(run_suite(suite), 1)
        root = Path(suite["output_dir"])
        paths = list(root.glob("runs/*/result.json"))
        self.assertEqual(len(paths), 1)
        row = json.loads(paths[0].read_text())
        self.assertEqual(row["status"], "identity_drift")
        events = [json.loads(line) for line in (paths[0].parent / "identity_checks.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["changed_fields"], ["native_libraries"])
        self.assertEqual(events[-1]["phase"], "after_process")
        self.assertTrue((paths[0].parent / "output" / "data.jsonl").exists())
        self.assertTrue((paths[0].parent / "cache").exists())

    def test_identity_checks_ignore_load_and_fail_closed_without_input_scans(self):
        from unittest.mock import patch

        from dj_benchmark.execution import Budget, DeadlineExceeded
        from dj_benchmark.runner import (
            SourceEnvironmentDrift,
            check_environment_identity,
            environment_identity,
            environment_info,
        )

        before = environment_info(self.root)
        expected = environment_identity(before)
        after = {**before, "background_load": [99], "disk_free_bytes": 1, "cpu_frequency_mhz": 1}
        execution = {"cwd": str(self.root)}
        path = self.root / "checks.jsonl"
        with (
            patch("dj_benchmark.runner.prepare_manifest", side_effect=AssertionError("身份检查不得扫描输入")),
            patch("dj_benchmark.runner.environment_info", return_value=after),
        ):
            self.assertEqual(check_environment_identity(expected, execution, Budget(), path, "same"), expected)
        for changed in (
            {"source_sha256": None},
            {"packages": {"ray": "other"}},
            {"git_dirty": None},
            {"lockfiles": {}},
        ):
            with self.subTest(changed=changed), self.assertRaises(SourceEnvironmentDrift):
                check_environment_identity(expected, execution, Budget(), path, "changed", actual={**before, **changed})
        with patch("dj_benchmark.runner.environment_info", side_effect=DeadlineExceeded("硬截止")):
            with self.assertRaises(DeadlineExceeded):
                check_environment_identity(expected, execution, Budget(), path, "deadline")

    def test_manual_workload_override_is_traceable_not_measured(self):
        from dj_benchmark.runner import run_suite

        self.config["execution"].update(warmups=0, repeats=1)
        self.config["workload"] = {"input_tokens": 9999}
        suite = self.suite()
        self.assertEqual(run_suite(suite), 0)
        result = json.loads(next(Path(suite["output_dir"]).glob("runs/*/result.json")).read_text())
        self.assertTrue(result["input_unchanged"])
        self.assertFalse(result["workload_verified"])
        self.assertFalse(result["baseline_eligible"])
        self.assertEqual(result["workload_overrides"], {"input_tokens": {"measured": None, "declared": 9999}})
        self.assertIn("工作量存在未经离线实测验证的手动覆盖或缺失验证证据", result["baseline_exclusion_reasons"])

    def test_high_cv_adds_one_round_and_resume_does_not_repeat_it(self):
        from unittest.mock import patch

        from dj_benchmark.execution import atomic_json
        from dj_benchmark.runner import run_suite

        self.config["execution"].update(warmups=1, repeats=3)
        suite = self.suite()
        calls = []

        def fake_run(group, execution, statistics, run_dir, budget, repeat_index, warmup, attempt):
            calls.append((warmup, repeat_index))
            row = {
                "group_id": group["group_id"],
                "run_id": run_dir.name,
                "status": "success",
                "valid": True,
                "is_warmup": warmup,
                "repeat_index": repeat_index,
                "cleanup_confirmed": True,
                "op_time_s": 1 if repeat_index % 2 else 4,
            }
            atomic_json(run_dir / "result.json", row)
            return row

        with patch("dj_benchmark.runner.run_once", side_effect=fake_run):
            self.assertEqual(run_suite(suite), 0)
            self.assertEqual(calls, [(True, 0)] + [(False, i) for i in range(6)])
            self.assertEqual(run_suite(suite, resume=True), 0)
            self.assertEqual(len(calls), 7)

    def test_resource_warnings_propagate_to_persisted_result(self):
        from unittest.mock import patch

        from dj_benchmark.runner import run_suite

        self.config["execution"].update(warmups=0, repeats=1)
        suite = self.suite()
        warning = "采样不可用；缺失指标不能补零"
        with patch("dj_benchmark.resources.ResourceSampler.summary", return_value={"warnings": [warning]}):
            self.assertEqual(run_suite(suite), 0)
        path = next(Path(suite["output_dir"]).glob("runs/*/result.json"))
        result = json.loads(path.read_text())
        self.assertIn(warning, result["warnings"])
        self.assertIn(warning, result["resources"]["warnings"])

    def test_failure_preserves_logs_and_never_validates(self):
        import sys

        from dj_benchmark.runner import run_suite

        self.config["execution"].update(
            command=[sys.executable, "-c", "print('failure'); raise SystemExit(7)"], warmups=0, repeats=1
        )
        suite = self.suite()
        self.assertEqual(run_suite(suite), 1)
        path = next(Path(suite["output_dir"]).glob("runs/*/result.json"))
        result = json.loads(path.read_text())
        self.assertFalse(result["valid"])
        self.assertEqual(result["returncode"], 7)
        self.assertIn("failure", (path.parent / "console.log").read_text())
        self.assertTrue((path.parent / "cache").exists())
        self.assertTrue(Path(result["temp_dir"]).exists())

    def test_post_validation_cleanup_failure_is_not_a_valid_result(self):
        from unittest.mock import patch

        from dj_benchmark.runner import run_suite

        self.config["execution"].update(warmups=0, repeats=1)
        suite = self.suite()
        with patch("dj_benchmark.runner.cleanup_run_directories", side_effect=OSError("cleanup failed")):
            self.assertEqual(run_suite(suite), 1)
        path = next(Path(suite["output_dir"]).glob("runs/*/result.json"))
        row = json.loads(path.read_text())
        self.assertFalse(row["valid"])
        self.assertFalse(row["baseline_eligible"])
        self.assertEqual(row["directory_cleanup"]["state"], "interrupted_or_failed")
        self.assertTrue((path.parent / "output" / "data.jsonl").exists())

    def _fault_fake(self):
        # 故障阶段尚无 console.log：写部分输出后挂起；SIGINT 时按 Data-Juicer 语义写 ckpt/latest 与 ckpt_op.json。
        self.fake.write_text(
            """import argparse, json, os, pathlib, shutil, signal, sys, time, yaml
parser = argparse.ArgumentParser()
parser.add_argument('--config')
parser.add_argument('--debug', action='store_true')
args = parser.parse_args()
cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
export = pathlib.Path(cfg['export_path'])
ckpt = pathlib.Path(cfg['work_dir']) / 'ckpt'
produced = pathlib.Path(os.environ['DJ_PRODUCED_DATA_DIR']) / 'done.bin'
if not (export.parent.parent / 'console.log').exists():
    export.write_text('partial')
    produced.write_text('referenced by checkpoint')
    (pathlib.Path(cfg['work_dir']) / 'fault_DEBUG.txt').write_text('fault phase')
    (pathlib.Path(cfg['ds_cache_dir']) / 'partial.arrow').write_text('x')
    def stop(*_):
        if cfg.get('use_checkpoint'):
            (ckpt / 'latest').mkdir(parents=True, exist_ok=True)
            (ckpt / 'ckpt_op.json').write_text(json.dumps([{'fake_mapper': {}}]))
        sys.exit(130)
    signal.signal(signal.SIGINT, stop)
    print('Op [fake_mapper] running with number of procs:1', flush=True)
    time.sleep(30)
if cfg.get('use_checkpoint') and (ckpt / 'latest').is_dir():
    # 检查点里的记录引用已完成算子的产物，缺失即与真实续跑一样失败。
    if not produced.is_file():
        sys.exit(3)
    print('Loading dataset from checkpoint...')
else:
    print('Op [fake_mapper] running with number of procs:1')
    print('[1/1] OP [fake_mapper] Done in 31.000s. Left 1 samples.')
shutil.copyfile(cfg['dataset_path'], export)
""",
            encoding="utf-8",
        )
        self.config["level"] = "L4"
        self.config["execution"].update(warmups=1, repeats=1, timeout_s=10)
        self.config["statistics"] = {"rerun_high_cv": False}

    def test_fault_checkpoint_resume_archives_partial_state(self):
        from dj_benchmark.report import write_reports
        from dj_benchmark.runner import run_suite

        self._fault_fake()
        self.config["recipe"]["use_checkpoint"] = True
        self.config["fault"] = {"signal": "SIGINT", "after_s": 0.5, "require_checkpoint_resume": True}
        suite = self.suite()
        self.assertEqual(run_suite(suite), 0)
        root = Path(suite["output_dir"])
        rows = [json.loads(p.read_text()) for p in root.glob("runs/*/result.json")]
        warmup = next(r for r in rows if r["is_warmup"])
        row = next(r for r in rows if not r["is_warmup"])
        self.assertNotIn("fault", warmup)
        self.assertTrue(row["valid"], row.get("invalid_reasons"))
        self.assertFalse(row["baseline_eligible"])
        self.assertIn("故障注入组用于恢复验证，不作为性能基线", row["baseline_exclusion_reasons"])
        fault = row["fault"]
        self.assertIsNotNone(fault["fault_injected_at_s"])
        self.assertTrue(fault["cleanup_confirmed"])
        self.assertEqual((fault["checkpoint_ops"], fault["resumed_ops"]), (1, 1))
        self.assertTrue(fault["checkpoint_resumed"])
        self.assertGreater(fault["total_with_fault_s"], fault["recovery_wall_time_s"])
        run_dir = root / "runs" / row["run_id"]
        self.assertEqual((run_dir / "fault_phase" / "output" / "data.jsonl").read_text(), "partial")
        self.assertIn("fault_phase/work/fault_DEBUG.txt", fault["archived"])
        self.assertIn("cache/.fault_phase/partial.arrow", fault["archived"])
        self.assertTrue(fault["artifacts_retained_for_checkpoint"])
        self.assertFalse(any(path.startswith("fault_phase/artifacts") for path in fault["archived"]))
        # 校验通过后 scratch 清理连同归档的缓存一起删除，其余故障证据保留。
        self.assertFalse((run_dir / "cache").exists())
        self.assertTrue((run_dir / "fault_console.log").exists())
        report = write_reports(root)
        summary = report["groups"][0]["fault"]
        self.assertEqual((summary["trials"], summary["injected"], summary["checkpoint_resumed"]), (1, 1, 1))
        self.assertEqual(summary["recovered_valid"], 1)
        self.assertIsNone(report["groups"][0]["stability"])
        self.assertIn("故障注入组用于恢复验证，不作为性能基线", report["groups"][0]["exclusion_reasons"])
        self.assertIn("故障注入与恢复", (root / "report.html").read_text(encoding="utf-8"))
        # 故障组不进并发扩展曲线，且与同配方的无故障组身份不同。
        from dj_benchmark.report import comparison_identity, scaling_curves

        group = dict(report["groups"][0], effective_np=1, n_valid=1)
        group["metrics"] = {group["primary_metric"]: {"median": 1.0}}
        self.assertEqual(scaling_curves([group]), [])
        self.assertEqual(len(scaling_curves([dict(group, fault=None)])), 1)
        plain = {k: v for k, v in row.items() if k != "fault"}
        self.assertNotEqual(comparison_identity(row), comparison_identity(plain))
        later = copy.deepcopy(row)
        later["fault"]["after_s"] = 9
        self.assertNotEqual(comparison_identity(row), comparison_identity(later))
        later = copy.deepcopy(row)
        later["fault"]["recovery_wall_time_s"] = 99
        self.assertEqual(comparison_identity(row), comparison_identity(later))

    def test_fault_kill_restarts_from_scratch_and_unresumed_checkpoint_is_invalid(self):
        from dj_benchmark.runner import run_suite

        self._fault_fake()
        self.config["fault"] = {"after_s": 0.5}
        suite = self.suite()
        self.assertEqual(run_suite(suite), 0)
        row = next(
            json.loads(p.read_text())
            for p in Path(suite["output_dir"]).glob("runs/*/result.json")
            if not json.loads(p.read_text())["is_warmup"]
        )
        self.assertTrue(row["valid"], row.get("invalid_reasons"))
        self.assertEqual(row["fault"]["signal"], "SIGKILL")
        self.assertEqual(row["fault"]["returncode"], -9)
        self.assertFalse(row["fault"]["checkpoint_resumed"])
        self.assertEqual(row["fault"]["resumed_ops"], 0)
        self.assertEqual(row["effective_np"], 1)
        self.assertFalse(row["fault"]["artifacts_retained_for_checkpoint"])
        self.assertIn("fault_phase/artifacts/done.bin", row["fault"]["archived"])
        # 未启用检查点却要求续跑：配置阶段拒绝；若启用但未写检查点，则恢复轮无效。
        self.config["output_dir"] = str(self.root / "unresumed")
        self.config["recipe"]["use_checkpoint"] = True
        self.config["fault"] = {"signal": "SIGINT", "after_s": 0.5, "require_checkpoint_resume": True}
        self.fake.write_text(
            self.fake.read_text().replace("if cfg.get('use_checkpoint'):", "if False:"), encoding="utf-8"
        )
        suite = self.suite()
        self.assertEqual(run_suite(suite), 1)
        row = next(
            json.loads(p.read_text())
            for p in Path(suite["output_dir"]).glob("runs/*/result.json")
            if not json.loads(p.read_text())["is_warmup"]
        )
        self.assertFalse(row["valid"])
        self.assertIn("要求从检查点续跑，但恢复运行未加载故障前写入的检查点", row["invalid_reasons"])

    def test_fault_config_is_rejected_outside_controlled_local_l4(self):
        self._fault_fake()
        valid = copy.deepcopy(self.config)
        cases = [
            ({"level": "L1"}, {"after_s": 0.5}, "L4"),
            ({}, {"signal": "SIGHUP", "after_s": 0.5}, "signal"),
            ({}, {"signal": "SIGKILL"}, "after_s"),
            ({}, {"after_s": 10}, "timeout_s"),
            ({}, {"signal": "SIGKILL", "after_s": 0.5, "require_checkpoint_resume": True}, "SIGINT"),
            ({}, {"signal": "SIGINT", "after_s": 0.5, "require_checkpoint_resume": True}, "use_checkpoint"),
            ({}, {"after_s": 0.5, "extra": 1}, "extra"),
            ({"recipe": {**valid["recipe"], "executor_type": "ray"}}, {"after_s": 0.5}, "L4"),
        ]
        for override, fault, message in cases:
            self.config = {**copy.deepcopy(valid), **override, "fault": fault}
            with self.subTest(fault=fault, override=override), self.assertRaisesRegex(ConfigError, message):
                self.suite()
        self.config = {**copy.deepcopy(valid), "fault": {"after_s": 0.5}}
        self.config["execution"]["soak_duration_s"] = 1
        with self.assertRaisesRegex(ConfigError, "soak_duration_s"):
            self.suite()
        for execution, message in (
            ({"resident_duration_s": 1}, "resident_duration_s"),
            ({"resident_duration_s": 1, "soak_duration_s": 1}, "分开套件"),
        ):
            self.config = {**copy.deepcopy(valid), "fault": {"after_s": 0.5}}
            self.config["execution"].update(execution)
            with self.subTest(execution=execution), self.assertRaisesRegex(ConfigError, message):
                self.suite()
        self.config = copy.deepcopy(valid)
        self.config["execution"]["resident_duration_s"] = self.config["execution"].get("timeout_s", 60)
        with self.assertRaisesRegex(ConfigError, "小于 timeout_s"):
            self.suite()
        self.config = {**copy.deepcopy(valid), "level": "L3"}
        self.config["execution"]["resident_duration_s"] = 1
        with self.assertRaisesRegex(ConfigError, "仅用于 L4"):
            self.suite()
        # 未配置 fault 时组标识不变，配置后必须产生新的组。
        self.config = copy.deepcopy(valid)
        plain = self.suite()["groups"][0]
        self.assertNotIn("fault", plain)
        self.config["fault"] = {"after_s": 0.5}
        self.assertNotEqual(self.suite()["groups"][0]["group_id"], plain["group_id"])

    def test_resume_rejects_changed_input_and_unconfirmed_job(self):
        from dj_benchmark.runner import run_suite

        self.config["execution"].update(warmups=0, repeats=1)
        suite = self.suite()
        self.assertEqual(run_suite(suite), 0)
        self.input.write_text('{"id":1,"text":"changed"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "已变化"):
            run_suite(suite, resume=True)
        root = Path(suite["output_dir"])
        path = next(root.glob("runs/*/result.json"))
        (path.parent / "ray_job.json").write_text('{"state":"SUBMITTING","stop":null}')
        with self.assertRaisesRegex(ConfigError, "状态不明"):
            run_suite(suite, resume=True)

    def test_cli_skips_report_after_deadline(self):
        import contextlib
        import io
        from unittest.mock import patch

        from dj_benchmark.cli import main

        self.suite()
        with (
            contextlib.redirect_stderr(io.StringIO()),
            patch("dj_benchmark.runner.run_suite", return_value=124),
            patch("dj_benchmark.report.write_reports") as report,
        ):
            self.assertEqual(main(["--config", str(self.path)]), 124)
            report.assert_not_called()

    def test_cli_dry_run_has_no_side_effects(self):
        import contextlib
        import io

        from dj_benchmark.cli import main

        self.suite()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--config", str(self.path), "--dry-run"]), 0)
        self.assertFalse(Path(self.config["output_dir"]).exists())

    def test_preparation_failure_is_persisted_without_spawning(self):
        from unittest.mock import patch

        from dj_benchmark.execution import Budget
        from dj_benchmark.runner import run_once

        suite = self.suite()
        run_dir = self.root / "prepare-failed"
        with (
            patch("dj_benchmark.runner.render_recipe", side_effect=OSError("prepare failed")),
            patch("dj_benchmark.runner.run_command") as spawn,
        ):
            result = run_once(suite["groups"][0], suite["execution"], suite["statistics"], run_dir, Budget())
        spawn.assert_not_called()
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["cleanup_confirmed"])
        persisted = json.loads((run_dir / "result.json").read_text())
        self.assertIn("prepare failed", persisted["error"])
        self.assertFalse(persisted["valid"])

    def test_validation_identity_and_preexpired_preparation(self):
        from dj_benchmark.execution import Budget
        from dj_benchmark.runner import run_once, validation_identity

        suite = self.suite()
        rules = suite["groups"][0]["validation"]
        before = validation_identity(rules)
        self.input.write_text('{"id":1,"text":"changed"}\n')
        self.assertNotEqual(before, validation_identity(rules))
        result = run_once(
            suite["groups"][0],
            suite["execution"],
            suite["statistics"],
            self.root / "expired",
            Budget("2000-01-01T00:00:00Z"),
        )
        self.assertEqual(result["status"], "deadline")
        self.assertTrue(result["cleanup_confirmed"])
        self.assertFalse((self.root / "expired" / "process.json").exists())

    def test_fusion_gate_and_ray_topology_expectation(self):
        from dj_benchmark.metrics import parse_logs
        from dj_benchmark.runner import _gates

        suite = self.suite()
        group = suite["groups"][0]
        recipe = group["recipe"]
        recipe["process"] = [{"one": {"num_proc": 1}}, {"two": {"num_proc": 1}}]
        group["level"] = "L3"
        result = {
            "status": "success",
            "correctness_passed": True,
            "input_unchanged": True,
            "cleanup_confirmed": True,
            "recipe": recipe,
            "wall_time_s": 35,
            "environment": {},
            "is_warmup": False,
            "semantic_verified": True,
            "output_records": 1,
        }
        result.update(
            parse_logs(
                [
                    "Op [one] running with number of procs:1",
                    "Op [two] running with number of procs:1",
                    "[1/1] OP [GeneralFusedOP:(one,two)] Done in 30.000s. Left 1 samples.",
                ],
                "default",
                ["one", "two"],
            )
        )
        _gates(result, group, suite["statistics"])
        self.assertTrue(result["valid"])
        result["operations"][0]["effective_np"] = 2
        _gates(result, group, suite["statistics"])
        self.assertFalse(result["valid"])
        recipe["executor_type"] = "ray"
        group["environment"]["expected_ray_nodes"] = 2
        result["ray_topology"] = {"alive_node_count": 1}
        _gates(result, group, suite["statistics"])
        self.assertIn("Ray 实测存活节点数与预期不一致", result["baseline_exclusion_reasons"])


class ReportTest(unittest.TestCase):
    def rows(self, p=1, fusion=False):
        recipe = {
            "executor_type": "default",
            "np": p,
            "op_fusion": fusion,
            "process": [{"whitespace_normalization_mapper": {"num_proc": p}}],
        }
        group = {
            "name": "whitespace",
            "group_id": f"g{p}-{fusion}",
            "level": "L1",
            "parameters": {"concurrency": p, "op_fusion": fusion},
            "recipe": recipe,
        }
        suite = {
            "name": "report-test",
            "suite_hash": "suite",
            "groups": [group],
            "execution": {"warmups": 1, "repeats": 5},
            "statistics": {"min_repeats": 5, "max_cv": 0.05, "bootstrap_samples": 50, "regression_threshold": 0.05},
        }
        rows = []
        for i in range(6):
            rows.append(
                {
                    "run_id": f"r{p}-{fusion}-{i}",
                    "group_id": group["group_id"],
                    "name": group["name"],
                    "level": "L1",
                    "is_warmup": i == 0,
                    "repeat_index": max(0, i - 1),
                    "status": "success",
                    "valid": True,
                    "baseline_eligible": i > 0,
                    "baseline_exclusion_reasons": [],
                    "recipe": recipe,
                    "environment": {"instance_type": "fixed", "git_commit": "a"},
                    "validation_identity": "golden",
                    "dataset_sha256": "dataset",
                    "output_hash": "output",
                    "input_records": 1000,
                    "input_bytes": 10000,
                    "output_records": 1000,
                    "semantic_verified": True,
                    "wall_time_s": 40 / p,
                    "op_time_s": 30 / p,
                    "effective_np": p,
                    "requested_np": p,
                    "operations": [],
                    "backend": "local",
                }
            )
        return suite, rows

    def test_suite_drift_marker_blocks_current_and_baseline_report_even_with_complete_slots(self):
        from dj_benchmark.execution import atomic_json
        from dj_benchmark.report import write_reports

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]) as folder:
            suite, rows = self.rows()
            roots = [Path(folder) / name for name in ("current", "baseline")]
            for root in roots:
                root.mkdir()
                atomic_json(root / "suite.json", suite)
                for row in rows:
                    run = root / "runs" / row["run_id"]
                    run.mkdir(parents=True)
                    atomic_json(run / "result.json", row)
            self.assertTrue(write_reports(roots[0])["passed"])
            for marker in ('{"error":"漂移"}', "{broken"):
                (roots[1] / "identity_drift.json").write_text(marker)
                report = write_reports(roots[0], baseline=roots[1])
                self.assertFalse(report["passed"])
                self.assertEqual(report["groups"][0]["regression"]["status"], "incomparable_or_ineligible")
            (roots[0] / "identity_drift.json").write_text('{"error":"漂移"}')
            report = write_reports(roots[0])
            self.assertFalse(report["passed"])
            self.assertFalse(report["groups"][0]["baseline_eligible"])
            self.assertEqual(report["groups"][0]["n_valid"], 5)
            self.assertTrue(any("禁止正式聚合" in reason for reason in report["groups"][0]["exclusion_reasons"]))
            page = (roots[0] / "report.html").read_text()
            self.assertIn("源码 / 环境身份异常：套件已停止", page)
            self.assertIn("href='identity_drift.json'", page)
            self.assertIn("href='identity_checks.jsonl'", page)

    def test_implementation_status_preserves_ray_mapping_and_unknowns(self):
        from dj_benchmark.report import implementation_summary

        recipe = {
            "executor_type": "ray",
            "process": [
                {"ray_bts_minhash_deduplicator": {}},
                {"whitespace_normalization_mapper": {}},
                {"custom_op": {}},
            ],
        }
        mapped, same_name, unknown = implementation_summary(recipe)
        self.assertEqual(mapped["reference_name"], "document_minhash_deduplicator")
        self.assertEqual(mapped["status"], "Beta")
        self.assertTrue(mapped["different_implementation"])
        self.assertEqual(same_name["status"], "待实测")
        self.assertFalse(same_name["different_implementation"])
        self.assertEqual(unknown["status"], "未登记")
        self.assertIsNone(unknown["reference_name"])
        self.assertEqual(implementation_summary({"process": []}), [])

    def test_formal_attempt_failure_rate_and_legacy_resource_warnings(self):
        from dj_benchmark.report import aggregate, comparison_identity

        suite, rows = self.rows()
        rows[0]["valid"] = False
        rows[0]["status"] = "failed"
        retry = {**rows[-1], "run_id": "failed-retry", "attempt": 2, "valid": False, "status": "failed"}
        invalid = {**rows[-1], "run_id": "invalid", "valid": False}
        rows[1]["resources"] = {"warnings": ["IO 不可用"]}
        rows[1]["warnings"] = ["IO 不可用", "独立告警"]
        group = aggregate(rows + [retry, invalid], suite)[0]
        self.assertEqual(group["formal_attempts"], 7)
        self.assertEqual(group["failed_formal_attempts"], 2)
        self.assertAlmostEqual(group["failure_or_invalid_rate"], 2 / 7)
        self.assertEqual(group["n_valid"], 5)
        self.assertEqual(group["warnings"].count("IO 不可用"), 1)
        self.assertIn("独立告警", group["warnings"])
        self.assertIn("not_per_record_error_rate", group["failure_rate_scope"])
        self.assertIsNone(aggregate([], suite)[0]["failure_or_invalid_rate"])
        self.assertIsNone(aggregate(rows[:1], suite)[0]["failure_or_invalid_rate"])
        changed = copy.deepcopy(rows[-1])
        changed["environment"]["packages"] = {"samplerate": "different-version"}
        self.assertNotEqual(comparison_identity(rows[-1]), comparison_identity(changed))

    def test_identity_separates_data_rules_environment_not_commit(self):
        from dj_benchmark.report import comparison_identity

        _, rows = self.rows()
        original = rows[-1]
        changed = copy.deepcopy(original)
        changed["environment"]["git_commit"] = "new-version"
        changed["recipe"].update(work_dir="/other", export_path="/other/data.jsonl")
        self.assertEqual(comparison_identity(original), comparison_identity(changed))
        for field, value in (("validation_identity", "other-golden"), ("dataset_sha256", "other-data")):
            changed = copy.deepcopy(original)
            changed[field] = value
            self.assertNotEqual(comparison_identity(original), comparison_identity(changed))
        changed = copy.deepcopy(original)
        changed["environment"]["instance_type"] = "different"
        self.assertNotEqual(comparison_identity(original), comparison_identity(changed))
        _, parallel = self.rows(2)
        self.assertEqual(comparison_identity(original, True), comparison_identity(parallel[-1], True))
        self.assertNotEqual(comparison_identity(original), comparison_identity(parallel[-1]))

    def test_planned_slots_warmups_hashes_and_cv_gates(self):
        from dj_benchmark.report import aggregate

        suite, rows = self.rows()
        self.assertTrue(aggregate(rows, suite)[0]["baseline_eligible"])
        self.assertFalse(aggregate(rows[1:], suite)[0]["baseline_eligible"])
        partial = rows[:-1] + [{**rows[-1], "repeat_index": 10}]
        reasons = aggregate(partial, suite)[0]["exclusion_reasons"]
        self.assertIn("计划内正式槽位缺失，追加复测不能替代", reasons)
        rows[-1]["output_hash"] = "wrong"
        self.assertIn("同组重复输出不一致", aggregate(rows, suite)[0]["exclusion_reasons"])
        rows[-1]["op_time_s"] = 100
        self.assertIn("高波动或样本不足，CV 门未通过", aggregate(rows, suite)[0]["exclusion_reasons"])

    def test_same_group_cannot_mix_source_versions(self):
        from dj_benchmark.report import aggregate, comparison_identity, measurement_identity

        for key, value in (
            ("git_commit", "b"),
            ("source_sha256", "other"),
            ("lockfiles", {"uv.lock": "other"}),
            ("packages", {"py-data-juicer": "new"}),
        ):
            suite, rows = self.rows()
            original = copy.deepcopy(rows[-1])
            rows[-1]["environment"] = {**rows[-1]["environment"], key: value}
            with self.subTest(key=key):
                self.assertEqual(comparison_identity(original), comparison_identity(rows[-1]))
                self.assertNotEqual(measurement_identity(original), measurement_identity(rows[-1]))
                result = aggregate(rows, suite)[0]
                self.assertFalse(result["baseline_eligible"])
                self.assertIn("同组运行的源码版本、输入、环境或测量身份不一致", result["exclusion_reasons"])

    def test_primary_measurements_must_be_present_finite_and_positive(self):
        from dj_benchmark.report import aggregate

        for value in (None, 0, -1, True, float("nan"), float("inf")):
            suite, rows = self.rows()
            for row in rows[1:4]:
                row["op_time_s"] = value
            with self.subTest(value=value):
                group = aggregate(rows, suite)[0]
                self.assertFalse(group["baseline_eligible"])
                self.assertIn("主指标缺失、非正数或有效测量样本数不足", group["exclusion_reasons"])

    def test_success_state_is_required_even_with_stale_valid_flag(self):
        from dj_benchmark.report import aggregate

        suite, rows = self.rows()
        rows[-1]["status"] = "failed"
        group = aggregate(rows, suite)[0]
        self.assertFalse(group["baseline_eligible"])
        self.assertEqual(group["n_valid"], 4)
        self.assertIn("计划内正式槽位缺失，追加复测不能替代", group["exclusion_reasons"])

    def test_scaling_equivalence_and_mismatch(self):
        from dj_benchmark.report import aggregate, annotate_comparisons, scaling_curves

        suite, rows = self.rows()
        second, more = self.rows(2)
        suite["groups"] += second["groups"]
        groups = aggregate(rows + more, suite)
        self.assertEqual(annotate_comparisons(groups)[0]["status"], "equal")
        curve = scaling_curves(groups)[0]
        self.assertEqual(curve["points"][-1]["speedup"], 2)
        self.assertEqual(curve["points"][-1]["efficiency"], 1)
        groups[-1]["output_hashes"] = ["different"]
        self.assertEqual(annotate_comparisons(groups)[0]["status"], "mismatch")
        self.assertTrue(all(not g["baseline_eligible"] for g in groups))

    def test_l0_reference_is_e2e_not_net_operator(self):
        from dj_benchmark.report import aggregate, annotate_comparisons

        suite, rows = self.rows()
        noop_group = copy.deepcopy(suite["groups"][0])
        noop_group.update(name="noop", group_id="noop", level="L0")
        noop_group["recipe"]["process"] = []
        suite["groups"].append(noop_group)
        noops = [
            {
                **r,
                "name": "noop",
                "group_id": "noop",
                "level": "L0",
                "recipe": noop_group["recipe"],
                "wall_time_s": 35,
                "op_time_s": None,
            }
            for r in rows
        ]
        groups = aggregate(rows + noops, suite)
        annotate_comparisons(groups)
        ref = groups[0]["framework_reference"]
        self.assertEqual(ref["e2e_net_estimate_s"], 5)
        self.assertTrue(ref["framework_dominated_e2e"])
        self.assertIn("not_parallel_map", ref["scope"])

    def test_html_escapes_values_and_report_regression(self):
        import re

        from dj_benchmark.execution import atomic_json
        from dj_benchmark.report import write_reports

        suite, rows = self.rows()
        suite["name"] = "<script>alert('unsafe')</script>"
        suite["groups"][0]["dataset_name"] = "Dataset-needle"
        for row in rows:
            row["resources"] = {
                "gpu": [
                    {"uuid": "GPU-proof", "name": "test", "driver": "1", "util_avg": 0.5, "memory_peak_bytes": 1024}
                ],
                "scope": {"gpu": "whole_device_not_process"},
            }
            row["directory_cleanup"] = {"state": "complete", "policy": "scratch", "bytes_removed": 42}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]) as folder:
            root = Path(folder)
            for name in ("before", "after"):
                atomic_json(root / name / "suite.json", suite)
                for row in rows:
                    value = {**row, "op_time_s": row["op_time_s"] * (2 if name == "after" else 1)}
                    atomic_json(root / name / "runs" / row["run_id"] / "result.json", value)
            report = write_reports(root / "after", root / "before")
            self.assertEqual(report["totals"]["regressions"], 1)
            self.assertFalse(report["passed"])
            page = (root / "after" / "report.html").read_text()
            self.assertNotIn("<script>alert", page)
            self.assertIn("&lt;script&gt;", page)
            self.assertIn("id='search'", page)
            search = re.search(r"data-search='([^']*)'", page).group(1)
            self.assertIn("dataset-needle", search)
            operator = next(iter(suite["groups"][0]["recipe"]["process"][0]))
            self.assertIn(operator.lower(), search)
            self.assertIn("<svg", page)
            self.assertIn("逐次运行与原始日志", page)
            self.assertIn("GPU 逐设备资源", page)
            self.assertIn("GPU-proof", page)
            self.assertIn("whole_device_not_process", page)
            self.assertIn("删除逻辑字节数 42", page)
            self.assertIn("实际算子", page)
            self.assertIn("Default 参考名", page)
            self.assertIn("正式尝试（含重试）：5", page)
            self.assertIn("非记录级错误率", page)
            self.assertNotIn("https://", page)

    def test_stability_does_not_join_sessions_failures_or_warmups(self):
        from dj_benchmark.report import stability_summary

        _, rows = self.rows()
        for row in rows:
            row["session_id"] = "first"
        self.assertTrue(stability_summary(rows, 200)["duration_achieved"])
        rows[-1]["session_id"] = "second"
        self.assertFalse(stability_summary(rows, 200)["duration_achieved"])
        rows[-1]["session_id"] = "first"
        rows[3]["valid"] = False
        self.assertEqual(stability_summary(rows, 200)["successful_processing_s"], 80)
        self.assertFalse(stability_summary(rows, 200)["duration_achieved"])

    def test_stability_reports_degradation_not_unproven_leak(self):
        from dj_benchmark.report import stability_summary

        rows = [
            {
                "session_id": "one",
                "run_id": str(i),
                "status": "success",
                "valid": True,
                "input_records": 100,
                "wall_time_s": 10 if i < 3 else 20,
                "resources": {"proc_tree_rss_peak_bytes": 100 if i < 3 else 150},
            }
            for i in range(6)
        ]
        summary = stability_summary(rows, 80)
        self.assertTrue(summary["duration_achieved"])
        self.assertEqual(summary["throughput_change_ratio"], -0.5)
        self.assertEqual(summary["rss_peak_change_ratio"], 0.5)
        self.assertIn("not_single_worker_lifetime", summary["scope"])

    def test_in_run_trend_excludes_startup_and_measures_steady_drift(self):
        from dj_benchmark.resources import in_run_trend, private_memory

        def points(rss, private=lambda i: None, handles=lambda i: 10, threads=lambda i: 4, n=100):
            return [
                {"t": i, "rss": rss(i), "private": private(i), "handles": handles(i), "threads": threads(i)}
                for i in range(n)
            ]

        self.assertIsNone(in_run_trend([]))
        self.assertFalse(in_run_trend(points(lambda i: 100, n=10))["complete"])
        # 启动段内存暴涨不算漂移；稳态段平稳时变化为 0。
        trend = in_run_trend(points(lambda i: 10_000 if i < 15 else 1000))
        self.assertTrue(trend["complete"])
        self.assertEqual(trend["memory_metric"], "rss_including_file_backed")
        self.assertEqual(trend["memory_change_ratio"], 0)
        self.assertEqual(trend["handle_growth"], 0)
        self.assertAlmostEqual(trend["memory_slope_bytes_per_hour"], 0)
        trend = in_run_trend(points(lambda i: 1000 + 10 * i, handles=lambda i: 10 + i, threads=lambda i: 4 + i // 10))
        self.assertGreater(trend["memory_change_ratio"], 0.25)
        self.assertAlmostEqual(trend["memory_slope_bytes_per_hour"], 36000)
        self.assertGreater(trend["handle_growth"], 40)
        self.assertIsNone(in_run_trend(points(lambda i: 1000, handles=lambda i: None))["handle_growth"])
        # mmap 文件页抬高 RSS，但私有内存平稳：判定使用私有内存。
        trend = in_run_trend(points(lambda i: 1000 + 10 * i, private=lambda i: 500))
        self.assertEqual(trend["memory_metric"], "private_excluding_file_backed")
        self.assertEqual(trend["memory_change_ratio"], 0)
        self.assertGreater(trend["rss_change_ratio"], 0.25)
        import os

        import psutil

        value = private_memory(psutil.Process(os.getpid()))
        if value is not None:
            self.assertGreater(value, 0)

    def test_in_run_trend_tracks_each_process_when_children_exit(self):
        from dj_benchmark.resources import in_run_trend

        def point(i, child=True):
            procs = {"1-0": {"rss": 1000, "private": 500, "handles": 10 + 2 * i, "threads": 4}}
            if child:
                procs["2-0"] = {"rss": 1000, "private": 500, "handles": 200, "threads": 40}
            return {
                "t": i,
                "rss": sum(p["rss"] for p in procs.values()),
                "private": sum(p["private"] for p in procs.values()),
                "handles": sum(p["handles"] for p in procs.values()),
                "threads": sum(p["threads"] for p in procs.values()),
                "procs": procs,
            }

        # 持有 200 句柄的子进程中途退出，不能抵消根进程的句柄增长。
        trend = in_run_trend([point(i, child=i < 60) for i in range(100)])
        self.assertTrue(trend["process_set_changed"])
        self.assertEqual(trend["processes_evaluated"], 2)
        self.assertGreater(trend["handle_growth"], 64)
        self.assertEqual(trend["thread_growth"], 0)
        self.assertEqual(trend["memory_change_ratio"], 0)
        # 进程集合不变时取进程树合计与单进程最大增长中的较大者。
        trend = in_run_trend([point(i) for i in range(100)])
        self.assertFalse(trend["process_set_changed"])
        self.assertGreater(trend["handle_growth"], 64)
        # 长寿进程缺少某项时该项不可判定。
        points = [point(i, child=i < 60) for i in range(100)]
        points[50]["procs"]["1-0"]["threads"] = None
        self.assertIsNone(in_run_trend(points)["thread_growth"])
        # 窗口中段整进程不可读不能被逐进程可见子集掩盖。
        points[50]["threads"] = None
        self.assertIsNone(in_run_trend(points)["thread_growth"])
        points[50]["rss"] = points[50]["private"] = None
        self.assertIsNone(in_run_trend(points)["memory_change_ratio"])
        self.assertIsNone(in_run_trend(points)["memory_slope_bytes_per_hour"])

    def test_sampler_marks_partial_process_metrics_unavailable(self):
        import os
        from unittest import mock

        import psutil

        from dj_benchmark.resources import ResourceSampler

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "resources.jsonl"
            sampler = ResourceSampler(os.getpid(), path, gpu=False)
            with mock.patch.object(psutil.Process, "num_threads", side_effect=psutil.AccessDenied(os.getpid())):
                sampler.sample()
            with mock.patch("dj_benchmark.resources.private_memory", return_value=None):
                sampler.sample()
            with mock.patch.object(psutil.Process, "cpu_times", side_effect=psutil.AccessDenied(os.getpid())):
                sampler.sample()
            first, second, third = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertIsNone(first["proc_tree_threads"])
            self.assertIsNotNone(first["proc_tree_handles"])
            self.assertIsNone(second["proc_tree_private_bytes"])
            self.assertIsNotNone(second["proc_tree_threads"])
            self.assertIsNone(third["proc_tree_private_bytes"])
            self.assertIsNone(third["proc_tree_handles"])
            self.assertIsNone(third["proc_tree_threads"])
            self.assertIn("部分进程线程数不可用；常驻线程漂移为空", sampler.summary()["warnings"])

    def test_processing_trend_uses_log_marker_window(self):
        from dj_benchmark.resources import processing_trend

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "resources.jsonl"
            rows = [
                {
                    "timestamp": 1000 + i,
                    "proc_tree_rss_bytes": 100 if 20 <= i < 80 else 100 + 50 * i,
                    "proc_tree_private_bytes": None,
                    "proc_tree_handles": 5,
                    "proc_tree_threads": 3,
                }
                for i in range(100)
            ]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            trend = processing_trend(path, 1020, 1079)
            self.assertEqual(trend["window"], "processing_log_markers")
            self.assertTrue(trend["complete"])
            self.assertEqual(trend["memory_change_ratio"], 0)
            self.assertFalse(processing_trend(path, 1020, 1030)["complete"])
            self.assertIsNone(processing_trend(path, 5000, 6000))

    def test_resident_gate_requires_duration_and_flags_worst_drift(self):
        from dj_benchmark.report import aggregate
        from dj_benchmark.resources import in_run_trend

        def trend(rss, handles, private=None):
            return in_run_trend(
                [
                    {"t": i, "rss": rss(i), "private": private and private(i), "handles": handles(i), "threads": 4}
                    for i in range(100)
                ]
            )

        suite, rows = self.rows()
        suite["groups"][0]["level"] = "L4"
        suite["execution"]["resident_duration_s"] = 60
        for row in rows:
            row["resources"] = {"in_run_trend": trend(lambda i: 1000, lambda i: 10, lambda i: 800)}
        group = aggregate(rows, suite)[0]
        self.assertTrue(group["resident"]["duration_achieved"])
        self.assertIsNone(group["stability"])
        self.assertFalse([r for r in group["exclusion_reasons"] if "常驻" in r or "单进程" in r or "会话" in r])
        rows[-1]["resources"]["in_run_trend"] = trend(lambda i: 1000 + 10 * i, lambda i: 10 + 2 * i)
        reasons = aggregate(rows, suite)[0]["exclusion_reasons"]
        self.assertIn("L4 单进程内内存稳态增长超过阈值，疑似内存泄漏（指标含文件映射页，需复核）", reasons)
        self.assertIn("L4 单进程内句柄数增长超过阈值，疑似句柄泄漏", reasons)
        rows[-1]["resources"]["in_run_trend"] = trend(lambda i: 1000 + 10 * i, lambda i: 10, lambda i: 800)
        self.assertFalse([r for r in aggregate(rows, suite)[0]["exclusion_reasons"] if "单进程" in r])
        # 句柄缺失不能视为通过，即使其他轮有值。
        rows[-1]["resources"]["in_run_trend"] = trend(lambda i: 1000, lambda i: None, lambda i: 800)
        group = aggregate(rows, suite)[0]
        self.assertEqual(group["resident"]["unobserved_runs"], [rows[-1]["run_id"]])
        self.assertIn(
            "L4 单进程常驻漂移观测不完整（有效轮缺少稳态采样或内存/句柄/线程指标）", group["exclusion_reasons"]
        )
        rows[-1]["resources"]["in_run_trend"] = trend(lambda i: 1000, lambda i: 10, lambda i: 800)
        suite["execution"]["resident_duration_s"] = 1000
        self.assertIn(
            "L4 单进程常驻未达到目标稳态时长（数据量不足或运行中断）", aggregate(rows, suite)[0]["exclusion_reasons"]
        )
        suite["groups"][0]["level"] = "L1"
        self.assertIsNone(aggregate(rows, suite)[0]["resident"])

    def test_resource_aggregation_keeps_device_identity_missing_values_and_scope(self):
        from dj_benchmark.report import aggregate, distribution

        suite, rows = self.rows()
        for row in rows:
            row["resources"] = {
                "host_mem_peak_bytes": 1000,
                "proc_tree_read_bytes": None,
                "disk_free_min_bytes": 2000,
                "disk_free_change_bytes": -10,
                "scope": {"host": "whole_host"},
                "gpu": [{"uuid": "GPU-a", "name": "a", "driver": "1", "util_avg": 0.5, "memory_peak_bytes": 100}],
            }
            row["directory_cleanup"] = {"bytes_removed": 50}
        rows[0]["resources"]["host_mem_peak_bytes"] = 999999
        rows[1]["resources"]["gpu"].append({"uuid": "GPU-b", "name": "b", "util_avg": 0.8, "memory_peak_bytes": 200})
        rows[-1]["resources"]["gpu"] = None
        group = aggregate(rows, suite)[0]
        self.assertEqual(group["metrics"]["resource.host_mem_peak_bytes"]["median"], 1000)
        self.assertEqual(group["metrics"]["resource.proc_tree_read_bytes"]["n"], 0)
        self.assertEqual(group["metrics"]["cleanup.bytes_removed"]["n"], 5)
        devices = {gpu["uuid"]: gpu for gpu in group["gpu_metrics"]}
        self.assertEqual(devices["GPU-a"]["runs_observed"], 4)
        self.assertEqual(devices["GPU-a"]["runs_expected"], 5)
        self.assertEqual(devices["GPU-a"]["metrics"]["util_avg"]["median"], 0.5)
        self.assertEqual(devices["GPU-b"]["metrics"]["memory_peak_bytes"]["values"], [200])
        self.assertEqual(group["resource_scopes"], [{"host": "whole_host"}])
        self.assertEqual(distribution([True, False, None, float("nan"), float("inf"), 0])["values"], [0])

    def test_statistics_and_bootstrap_regression(self):
        from dj_benchmark.report import compare, distribution

        self.assertIsNone(distribution([])["median"])
        self.assertIsNone(distribution([1])["cv"])
        stats = distribution([1, 2, 3, 4, 5])
        self.assertEqual(stats["median"], 3)
        self.assertEqual(stats["iqr"], 2)
        self.assertTrue(compare([1] * 5, [2] * 5)["regression"])
        self.assertFalse(compare([1] * 5, [1.01] * 5)["regression"])
        self.assertEqual(compare([1], [2])["status"], "insufficient_samples")


class CoverageTest(unittest.TestCase):
    """覆盖审计契约夹具，不执行 42 个真实算子。"""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, name="whitespace_normalization_mapper", mode="default", level="L1", version="a"):
        suite, rows = ReportTest().rows()
        group = suite["groups"][0]
        group.update(group_id=f"{name}-{mode}-{level}", name="用户自定义别名", level=level)
        recipe = group["recipe"]
        recipe.update(executor_type=mode, process=[{name: {"num_proc": 1}}])
        for i, row in enumerate(rows):
            row.update(
                group_id=group["group_id"],
                run_id=f"{group['group_id']}-{i}",
                level=level,
                name=group["name"],
                recipe=recipe,
                measurement_contract="external-v3",
            )
            row["environment"].update(
                git_commit=version * 40,
                git_dirty=False,
                source_sha256=version * 64,
                source_hash_scope="test_sources_v2",
                lockfiles={},
            )
        return suite, rows

    def save(self, name, fixtures):
        from dj_benchmark.execution import atomic_json

        root = self.root / name
        suite = copy.deepcopy(fixtures[0][0])
        suite["groups"] = [group for item, _ in fixtures for group in item["groups"]]
        atomic_json(root / "suite.json", suite)
        for _, rows in fixtures:
            for row in rows:
                atomic_json(root / "runs" / row["run_id"] / "result.json", row)
        return root

    def read(self, roots, **kwargs):
        from dj_benchmark.report import read_operator_coverage

        return read_operator_coverage(roots, **kwargs)

    def operator(self, coverage, name="whitespace_normalization_mapper", mode="default"):
        return next(op for op in coverage["operators"] if op["name"] == name)["executors"][mode]

    def test_missing_catalog_and_selection_sizes(self):
        for selection, count in (("all", 42), ("phase1", 30), ("mvp", 12)):
            coverage = self.read([], selection=selection)
            self.assertEqual(coverage["totals"]["operators"], count)
            self.assertEqual(len(coverage["missing_slots_any_source"]), count * 2)
            self.assertFalse(coverage["passed"])
        with self.assertRaises(ValueError):
            self.read([], selection="pipelines")

    def test_actual_operator_not_alias_and_duplicate_roots_do_not_count_twice(self):
        root = self.save("one", [self.fixture()])
        coverage = self.read([root, root / "."])
        state = self.operator(coverage)
        self.assertEqual(state["state"], "qualified_single_operator")
        self.assertEqual(len(state["qualified_evidence_ids"]), 1)
        self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 1)
        self.assertEqual(len(coverage["evidence"]), 1)
        evidence = coverage["evidence"][0]
        self.assertEqual((evidence["n_valid"], len(evidence["valid_run_ids"])), (5, 5))
        self.assertEqual(evidence["group_name"], "用户自定义别名")
        self.assertFalse(coverage["passed"])

    def test_pipeline_even_one_operator_and_multioperator_never_fill_single_slot(self):
        for level, multiple in (("L3", False), ("L3", True), ("L1", True)):
            suite, rows = self.fixture(level=level)
            if multiple:
                suite["groups"][0]["recipe"]["process"].append({"text_length_filter": {}})
            root = self.save(f"{level}-{multiple}", [(suite, rows)])
            coverage = self.read([root])
            self.assertEqual(self.operator(coverage)["state"], "valid_observation")
            self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)
            self.assertFalse(coverage["evidence"][0]["qualified_single_operator"])

    def test_fault_and_l4_and_empty_l0_are_separate_observations(self):
        for role in ("fault", "sustained_load", "resident", "l0_reference"):
            suite, rows = self.fixture(level="L0" if role == "l0_reference" else "L4")
            if role == "fault":
                suite["groups"][0]["fault"] = {"signal": "SIGINT", "after_s": 1}
                for row in rows:
                    row["fault"] = {"signal": "SIGINT", "after_s": 1}
            if role == "resident":
                suite["execution"]["resident_duration_s"] = 100
            if role == "l0_reference":
                suite["groups"][0]["recipe"]["process"] = []
            root = self.save(role, [(suite, rows)])
            coverage = self.read([root])
            self.assertEqual(coverage["read_errors"], [])
            self.assertEqual(coverage["evidence"][0]["role"], role)
            self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)

    def test_ray_mapping_is_distinct_and_unsupported_slots_are_not_removed(self):
        root = self.save("ray", [self.fixture("ray_bts_minhash_deduplicator", "ray")])
        coverage = self.read([root])
        state = self.operator(coverage, "document_minhash_deduplicator", "ray")
        self.assertEqual(state["state"], "qualified_single_operator")
        self.assertTrue(state["different_implementation"])
        self.assertEqual(state["catalog_status"], "Beta")
        self.assertEqual(self.operator(coverage, "document_minhash_deduplicator")["state"], "missing")
        unsupported = self.operator(coverage, "document_simhash_deduplicator", "ray")
        self.assertIsNone(unsupported["actual_name"])
        self.assertTrue(unsupported["required"])
        self.assertEqual(coverage["totals"]["required_slots"], 84)

    def test_two_incomplete_suites_cannot_pool_repeats(self):
        roots = []
        for name in ("first", "second"):
            suite, rows = self.fixture()
            roots.append(self.save(name, [(suite, rows[:4])]))
        coverage = self.read(roots)
        self.assertEqual([item["n_valid"] for item in coverage["evidence"]], [3, 3])
        self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)
        self.assertTrue(all("正式有效重复数不足" in item["exclusion_reasons"] for item in coverage["evidence"]))

    def test_source_bundles_prevent_cross_version_completion_but_preserve_same_source_presence(self):
        from dj_benchmark.catalog import catalog

        names = [entry["name"] for entry in catalog()]
        first = self.save("first", [self.fixture(name) for name in names[:21]])
        second = self.save("second", [self.fixture(name, version="b") for name in names[21:]])
        coverage = self.read([first, second], executor="default")
        self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 42)
        self.assertEqual(coverage["totals"]["qualified_slots_same_source_max"], 21)
        self.assertFalse(coverage["passed"])
        self.assertTrue(all(len(source["missing_slots"]) == 21 for source in coverage["source_bundles"]))
        same = self.save("same", [self.fixture(name) for name in names[21:]])
        coverage = self.read([first, same], executor="default")
        self.assertTrue(coverage["passed"])
        self.assertIn("不代表完整参数矩阵", coverage["passed_meaning"])
        self.assertEqual(coverage["missing_slots_any_source"], [])
        self.assertFalse(self.read([first, same])["passed"])

    def test_unknown_dirty_mixed_source_and_contract_do_not_qualify(self):
        for name, patch in (
            ("unknown", {"source_sha256": None}),
            ("dirty", {"git_dirty": True}),
            ("unknown_scope", {"source_hash_scope": None}),
            ("mixed", {"source_sha256": "b" * 64}),
        ):
            suite, rows = self.fixture()
            rows[-1]["environment"].update(patch)
            coverage = self.read([self.save(name, [(suite, rows)])])
            self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)
            self.assertIsNone(coverage["evidence"][0]["source"])
        suite, rows = self.fixture()
        rows[0]["measurement_contract"] = "external-v2"
        coverage = self.read([self.save("warmup-other-contract", [(suite, rows)])])
        self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)

    def test_marker_or_any_run_drift_disqualifies_entire_suite(self):
        for kind in ("marker", "row"):
            fixtures = [self.fixture(), self.fixture("text_length_filter")]
            if kind == "row":
                fixtures[1][1][-1]["source_environment_unchanged"] = False
            root = self.save(kind, fixtures)
            if kind == "marker":
                (root / "identity_drift.json").write_text("损坏的标记仍表示漂移")
            coverage = self.read([root])
            self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)
            self.assertTrue(
                all(any("漂移" in reason for reason in item["exclusion_reasons"]) for item in coverage["evidence"])
            )

    def test_read_errors_and_wrong_recipe_fail_closed(self):
        for kind in ("json", "shape", "operator", "run_id", "slot", "extra"):
            suite, rows = self.fixture()
            root = self.save(kind, [(suite, rows)])
            path = root / "runs" / rows[-1]["run_id"] / "result.json"
            row = copy.deepcopy(rows[-1])
            if kind == "json":
                path.write_text("{broken")
            elif kind == "shape":
                path.write_text("[]")
            elif kind == "extra":
                extra = root / "runs" / "extra"
                extra.mkdir()
                (extra / "result.json").write_text("{}")
            else:
                if kind == "operator":
                    row["recipe"]["process"] = [{"text_length_filter": {}}]
                elif kind == "run_id":
                    row["run_id"] = "wrong"
                else:
                    row["repeat_index"] = True
                path.write_text(json.dumps(row))
            coverage = self.read([root])
            self.assertTrue(coverage["read_errors"], kind)
            self.assertFalse(coverage["passed"])
            self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)
        for content in ("[]", '{"groups": {}}', '{"groups": [{}]}'):
            root = self.root / "bad-suite"
            root.mkdir(exist_ok=True)
            (root / "suite.json").write_text(content)
            coverage = self.read([root])
            self.assertTrue(coverage["read_errors"])
        self.assertTrue(self.read([self.root / "absent"])["read_errors"])

    def test_read_only_without_data_scans_or_stale_aggregate_trust(self):
        from unittest.mock import patch

        root = self.save("read-only", [self.fixture()])
        (root / "aggregate.json").write_text('{"passed": true}')
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in root.rglob("*") if path.is_file()}
        with (
            patch("dj_benchmark.data.build_manifest", side_effect=AssertionError("不得扫描数据")),
            patch("dj_benchmark.data.validate_output", side_effect=AssertionError("不得重读大输出")),
            patch("dj_benchmark.execution.atomic_json", side_effect=AssertionError("不得写结果")),
        ):
            coverage = self.read([root])
        self.assertFalse(coverage["passed"])
        after = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)

    def test_concurrent_result_change_and_new_drift_marker_are_rejected(self):
        from unittest.mock import patch

        from dj_benchmark.report import aggregate

        for kind in ("rewrite", "new_result", "drift"):
            root = self.save(kind, [self.fixture()])

            def changed(*args, **kwargs):
                groups = aggregate(*args, **kwargs)
                if kind == "rewrite":
                    path = next(root.glob("runs/*/result.json"))
                    path.write_bytes(path.read_bytes() + b" ")
                elif kind == "new_result":
                    path = root / "runs" / "arrived"
                    path.mkdir()
                    (path / "result.json").write_text("{}")
                else:
                    (root / "identity_drift.json").write_text("{}")
                return groups

            with patch("dj_benchmark.report.aggregate", side_effect=changed):
                coverage = self.read([root])
            self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)
            if kind != "drift":
                self.assertTrue(coverage["read_errors"])

    def test_cli_strict_deadline_and_incompatible_flags(self):
        import contextlib
        import io
        from unittest.mock import patch

        from dj_benchmark.cli import main
        from dj_benchmark.execution import DeadlineExceeded

        root = self.save("cli", [self.fixture()])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["coverage", "--results", str(root), "--strict"]), 1)
        self.assertEqual(json.loads(out.getvalue())["totals"]["operators"], 42)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(
                main(["coverage", "--results", str(root), "--selection", "mvp", "--executor", "default"]), 0
            )
        self.assertEqual(json.loads(out.getvalue())["totals"]["operators"], 12)
        for extra in (
            ["--output", "new"],
            ["--config", "suite.yaml"],
            ["--resume"],
            ["--dry-run"],
            ["--baseline", "old"],
            ["--modalities", "text,image,audio,video"],
            ["--selection", "l4"],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                main(["coverage", "--results", str(root), *extra])
            self.assertEqual(caught.exception.code, 2)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["coverage", "--results", str(root), "--deadline", "2000-01-01T00:00:00Z"]), 124)
        with patch("dj_benchmark.report.read_operator_coverage", side_effect=DeadlineExceeded("中途截止")):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["coverage", "--results", str(root)]), 124)
        self.assertFalse((self.root / "new").exists())

    def test_previous_root_is_rechecked_after_later_root_aggregation(self):
        from unittest.mock import patch

        from dj_benchmark.catalog import catalog
        from dj_benchmark.report import aggregate

        for kind in ("drift", "rewrite", "new_result"):
            first = self.save(f"first-{kind}", [self.fixture(op["name"]) for op in catalog() if op["mvp"]])
            second = self.save(f"second-{kind}", [self.fixture()])
            calls = []

            def later(*args, **kwargs):
                groups = aggregate(*args, **kwargs)
                calls.append(True)
                if len(calls) == 2:
                    if kind == "drift":
                        (first / "identity_drift.json").write_text("{}")
                    elif kind == "rewrite":
                        path = next(first.glob("runs/*/result.json"))
                        path.write_bytes(path.read_bytes() + b" ")
                    else:
                        folder = first / "runs" / "late"
                        folder.mkdir()
                        (folder / "result.json").write_text("{}")
                return groups

            with patch("dj_benchmark.report.aggregate", side_effect=later):
                coverage = self.read([first, second], selection="mvp", executor="default")
            self.assertFalse(coverage["passed"], kind)
            self.assertTrue(coverage["read_errors"], kind)

    def test_complete_other_source_does_not_mask_explicit_drift(self):
        from dj_benchmark.catalog import catalog

        first = self.save("complete", [self.fixture(op["name"]) for op in catalog() if op["mvp"]])
        second = self.save("drifted", [self.fixture()])
        (second / "identity_drift.json").write_text("{}")
        coverage = self.read([first, second], selection="mvp", executor="default")
        self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 12)
        self.assertFalse(coverage["passed"])
        self.assertTrue(coverage["read_errors"])

    def test_failed_attempt_source_conflict_is_not_hidden_by_successful_retries(self):
        suite, rows = self.fixture()
        failed = copy.deepcopy(rows[-1])
        failed.update(run_id="failed-other-source", status="failed", valid=False, baseline_eligible=False)
        failed["environment"]["source_sha256"] = "b" * 64
        rows.append(failed)
        coverage = self.read([self.save("failed-source", [(suite, rows)])])
        self.assertEqual(coverage["evidence"][0]["n_valid"], 5)
        self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)
        self.assertTrue(coverage["read_errors"])

    def test_missing_or_invalid_lock_identity_is_not_a_source_bundle(self):
        for value in (None, [], {"uv.lock": "not-a-hash"}):
            suite, rows = self.fixture()
            for row in rows:
                row["environment"]["lockfiles"] = value
            root = self.save(f"locks-{str(value)}", [(suite, rows)])
            coverage = self.read([root])
            self.assertFalse(coverage["evidence"][0]["qualified_single_operator"])
            self.assertEqual(coverage["source_bundles"], [])
        suite, rows = self.fixture()
        for row in rows:
            del row["environment"]["lockfiles"]
        self.assertEqual(self.read([self.save("no-lock-field", [(suite, rows)])])["source_bundles"], [])

    def test_report_coverage_uses_the_same_actual_recipe_validation_as_cli(self):
        from dj_benchmark.report import write_reports

        suite, rows = self.fixture()
        for row in rows:
            row["recipe"] = {**row["recipe"], "process": [{"clean_email_mapper": {"num_proc": 1}}]}
        root = self.save("recipe-mismatch", [(suite, rows)])
        coverage = write_reports(root)["operator_coverage"]
        self.assertTrue(coverage["read_errors"])
        self.assertFalse(coverage["passed"])
        self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)
        self.assertFalse(self.operator(coverage)["qualified_evidence_ids"])

    def test_malformed_environment_and_boolean_flags_fail_closed_without_crashing(self):
        for key, value in (
            ("environment", [1]),
            ("baseline_eligible", "false"),
            ("source_environment_unchanged", "false"),
        ):
            suite, rows = self.fixture()
            rows[-1][key] = value
            root = self.save(key, [(suite, rows)])
            coverage = self.read([root])
            self.assertTrue(coverage["read_errors"])
            self.assertFalse(coverage["passed"])
            self.assertEqual(coverage["totals"]["qualified_slots_any_source"], 0)

    def test_report_suite_passed_is_not_redefined_as_all_operator_completion(self):
        from dj_benchmark.report import write_reports

        root = self.save("report", [self.fixture()])
        report = write_reports(root)
        self.assertTrue(report["passed"])
        self.assertFalse(report["operator_coverage"]["passed"])
        html = (root / "report.html").read_text()
        self.assertIn("42 算子实测覆盖", html)
        self.assertIn("Pipeline、L4、故障与预热不能补单算子覆盖", html)


class CapacityTest(unittest.TestCase):
    """磁盘容量门：默认关闭不改变旧合同；开启后预检不足时启动/校验前明败。"""

    def setUp(self):
        import sys

        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input.jsonl"
        self.input.write_text('{"id":1,"text":"a"}\n', encoding="utf-8")
        self.fake = self.root / "fake.py"
        self.fake.write_text(
            """import argparse, pathlib, shutil, yaml
parser = argparse.ArgumentParser()
parser.add_argument('--config')
parser.add_argument('--debug', action='store_true')
args = parser.parse_args()
cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
shutil.copyfile(cfg['dataset_path'], cfg['export_path'])
print('Op [fake_mapper] running with number of procs:1')
print('[1/1] OP [fake_mapper] Done in 31.000s. Left 1 samples.')
""",
            encoding="utf-8",
        )
        self.config = {
            "name": "capacity-test",
            "output_dir": str(self.root / "results"),
            "recipe": {"dataset_path": str(self.input), "process": [{"fake_mapper": {}}]},
            "execution": {
                "command": [sys.executable, str(self.fake)],
                "warmups": 0,
                "repeats": 1,
                "gpu": False,
                "timeout_s": 3,
                "cleanup_grace_s": 0.1,
                "temp_root": str(self.root),
            },
            "validation": {"kind": "mapper", "golden": str(self.input), "id_key": "id"},
        }
        self.path = self.root / "suite.yaml"

    def suite(self):
        self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        return load_suite(self.path)

    def test_config_default_off_and_strict_validation(self):
        suite = self.suite()
        self.assertEqual(suite["execution"]["min_free_bytes"], 0)
        for value in (-1, True, "1", 1.5):
            with self.subTest(value=value):
                self.config["execution"]["min_free_bytes"] = value
                with self.assertRaises(ConfigError):
                    self.suite()
        self.config["execution"]["min_free_bytes"] = 1024
        self.assertEqual(self.suite()["execution"]["min_free_bytes"], 1024)

    def test_capacity_check_observes_each_path_and_reads_real_device(self):
        from dj_benchmark.config import DiskCapacityShortfall
        from dj_benchmark.execution import Budget
        from dj_benchmark.runner import capacity_check

        execution = {"min_free_bytes": 1024}
        observed = capacity_check(
            [("output", self.root), ("scratch", self.root / "tmp")], execution, "launch", Budget().check
        )
        self.assertEqual([p["path"] for p in observed["paths"]], [str(self.root), str(self.root / "tmp")])
        first = observed["paths"][0]
        self.assertEqual(first["device_path"], str(self.root))
        self.assertGreater(first["free_bytes"], 0)
        self.assertGreater(first["total_bytes"], 0)
        # 未创建的路径记录到最近存在祖先，不虚报独立设备；两次查询间空闲量可能自然变化。
        second = observed["paths"][1]
        self.assertEqual(second["device_path"], str(self.root))
        self.assertEqual(second["device_of_missing_suffix"], [str(self.root / "tmp")])
        self.assertGreater(second["free_bytes"], 0)
        with self.assertRaisesRegex(DiskCapacityShortfall, "launch 前磁盘空闲不足（scratch）"):
            capacity_check([("scratch", self.root)], {"min_free_bytes": 10**30}, "launch")
        from unittest.mock import patch

        with patch("psutil.disk_usage", side_effect=OSError("boom")):
            with self.assertRaisesRegex(DiskCapacityShortfall, "容量不可读"):
                capacity_check([("scratch", self.root)], execution, "validation")
        self.assertIsNone(capacity_check([("output", self.root)], {}, "launch"))
        self.assertIsNone(capacity_check([("output", self.root)], {"min_free_bytes": 0}, "launch"))

    def test_launch_blocked_before_spawn_when_free_space_below_threshold(self):
        from unittest.mock import patch

        from dj_benchmark.execution import Budget
        from dj_benchmark.runner import run_once

        self.config["execution"]["min_free_bytes"] = 10**30
        suite = self.suite()
        run_dir = self.root / "blocked"
        with patch("dj_benchmark.runner.run_command") as spawn:
            result = run_once(suite["groups"][0], suite["execution"], suite["statistics"], run_dir, Budget())
        spawn.assert_not_called()
        self.assertEqual(result["status"], "failed")
        self.assertIn("launch 前磁盘空闲不足", result["error"])
        self.assertFalse(result["valid"])
        self.assertFalse(result["baseline_eligible"])
        self.assertEqual([c["phase"] for c in result["capacity_checks"]], ["launch"])
        self.assertIn("launch 前磁盘空闲不足", result["capacity_checks"][0]["error"])
        persisted = json.loads((run_dir / "result.json").read_text())
        self.assertIn("磁盘空闲不足", persisted["error"])

    def test_adequate_threshold_records_launch_and_validation_phases(self):
        from dj_benchmark.execution import Budget
        from dj_benchmark.runner import run_once

        self.config["execution"]["min_free_bytes"] = 1
        suite = self.suite()
        result = run_once(suite["groups"][0], suite["execution"], suite["statistics"], self.root / "ok", Budget())
        self.assertEqual(result["status"], "success")
        self.assertEqual([c["phase"] for c in result["capacity_checks"]], ["launch", "validation"])
        labels = {p["path"] for c in result["capacity_checks"] for p in c["paths"]}
        self.assertIn(str(self.root / "ok" / "output"), labels)

    def test_sqlite_full_is_classified_and_other_errors_unchanged(self):
        import sqlite3
        from unittest.mock import patch

        from dj_benchmark.config import DiskCapacityShortfall
        from dj_benchmark.data import validate_output

        with patch(
            "dj_benchmark.data._validate_output",
            side_effect=sqlite3.OperationalError("database or disk is full"),
        ):
            with self.assertRaisesRegex(DiskCapacityShortfall, "校验 SQLite 空间不足") as caught:
                validate_output(
                    self.input, None, {"kind": "mapper", "golden": str(self.input), "id_key": "id"}, self.root
                )
        self.assertIsInstance(caught.exception.__cause__, sqlite3.OperationalError)
        with patch("dj_benchmark.data._validate_output", side_effect=sqlite3.OperationalError("no such table")):
            with self.assertRaises(sqlite3.OperationalError):
                validate_output(
                    self.input, None, {"kind": "mapper", "golden": str(self.input), "id_key": "id"}, self.root
                )

    def test_visibility_retry_and_deadline_are_not_swallowed_by_capacity_errors(self):
        from unittest.mock import patch

        from dj_benchmark.config import DiskCapacityShortfall
        from dj_benchmark.data import validate_visible_output
        from dj_benchmark.execution import DeadlineExceeded

        with patch("dj_benchmark.data.validate_output", side_effect=DiskCapacityShortfall("校验 SQLite 空间不足")):
            with self.assertRaisesRegex(DiskCapacityShortfall, "空间不足"):
                validate_visible_output(
                    str(self.input),
                    None,
                    {"kind": "mapper", "golden": str(self.input), "id_key": "id"},
                    self.root,
                    timeout_s=30,
                    poll_s=0.01,
                )
        with patch("dj_benchmark.data.validate_output", side_effect=DeadlineExceeded()):
            with self.assertRaises(DeadlineExceeded):
                validate_visible_output(
                    str(self.input),
                    None,
                    {"kind": "mapper", "golden": str(self.input), "id_key": "id"},
                    self.root,
                    timeout_s=30,
                    poll_s=0.01,
                )


class CompatFixTest(unittest.TestCase):
    """审核修复回归：payload 文件传输、POSIX 守卫、能力探测裁剪、媒体叶子类型、CV 补采样标注。"""

    def setUp(self):
        import sys

        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2])
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input.jsonl"
        self.input.write_text('{"id":1,"text":"a"}\n', encoding="utf-8")
        self.fake = self.root / "fake.py"
        self.fake.write_text(
            """import argparse, pathlib, shutil, sys, yaml
if '--help' in sys.argv:
    print('  ARG:   --debug')
    print('  ARG:   --config')
    sys.exit(0)
parser = argparse.ArgumentParser()
parser.add_argument('--config')
parser.add_argument('--debug', action='store_true')
args = parser.parse_args()
cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
shutil.copyfile(cfg['dataset_path'], cfg['export_path'])
print('Op [fake_mapper] running with number of procs:1')
print('[1/1] OP [fake_mapper] Done in 31.000s. Left 1 samples.')
""",
            encoding="utf-8",
        )
        self.config = {
            "name": "compat-fix-test",
            "output_dir": str(self.root / "results"),
            "recipe": {"dataset_path": str(self.input), "process": [{"fake_mapper": {}}]},
            "execution": {
                "command": [sys.executable, str(self.fake)],
                "warmups": 0,
                "repeats": 1,
                "gpu": False,
                "timeout_s": 3,
                "cleanup_grace_s": 0.1,
                "temp_root": str(self.root),
            },
            "validation": {"kind": "mapper", "golden": str(self.input), "id_key": "id"},
        }
        self.path = self.root / "suite.yaml"

    def suite(self):
        self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        return load_suite(self.path)

    def test_prune_injected_options_only_touches_injected_keys_and_fails_safe(self):
        from unittest.mock import patch

        from dj_benchmark.compat import prune_injected_options

        recipe = {"process": [], "user_key": 1, "debug": True, "use_dag": False, "keep_stats_in_res_ds": True}
        with patch("dj_benchmark.compat.accepted_options", return_value=frozenset({"debug", "process"})):
            dropped, source = prune_injected_options(recipe, ["python", "-m", "x"])
        self.assertEqual(dropped, ["use_dag", "keep_stats_in_res_ds"])
        self.assertEqual(source, "process_data --help")
        self.assertNotIn("use_dag", recipe)
        self.assertIn("debug", recipe)
        self.assertIn("user_key", recipe)
        # 探测不可用时保守保留全部键。
        with patch("dj_benchmark.compat.accepted_options", return_value=None):
            dropped, source = prune_injected_options(recipe, ["python", "-m", "x"])
        self.assertEqual((dropped, source), ([], None))

    def test_run_once_records_compat_assumptions_for_probed_dj(self):
        from dj_benchmark.execution import Budget
        from dj_benchmark.runner import run_once

        suite = self.suite()
        result = run_once(suite["groups"][0], suite["execution"], suite["statistics"], self.root / "probed", Budget())
        self.assertEqual(result["status"], "success")
        self.assertIn("compat_assumptions", result)
        self.assertIn("use_dag", result["compat_assumptions"]["dropped_keys"])
        self.assertNotIn("debug", result["compat_assumptions"]["dropped_keys"])
        self.assertNotIn("use_dag", result["recipe"])
        self.assertIn("debug", result["recipe"])
        # auto 开关被裁剪时，受控基线的运行期防御降级必须有留痕。
        self.assertTrue(any("运行期 auto 防御" in w for w in result.get("warnings", [])))

    def test_run_once_keeps_all_keys_when_probe_unavailable(self):
        from dj_benchmark.execution import Budget
        from dj_benchmark.runner import run_once

        self.fake.write_text("""import argparse, pathlib, shutil, yaml
parser = argparse.ArgumentParser()
parser.add_argument('--config')
parser.add_argument('--debug', action='store_true')
args = parser.parse_args()
cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
shutil.copyfile(cfg['dataset_path'], cfg['export_path'])
print('Op [fake_mapper] running with number of procs:1')
print('[1/1] OP [fake_mapper] Done in 31.000s. Left 1 samples.')
""")
        suite = self.suite()
        result = run_once(suite["groups"][0], suite["execution"], suite["statistics"], self.root / "noprobes", Budget())
        self.assertEqual(result["status"], "success")
        self.assertNotIn("compat_assumptions", result)
        self.assertIn("use_dag", result["recipe"])

    def test_ray_payload_is_shared_file_not_argument(self):
        import inspect
        import sys

        from dj_benchmark import runner

        self.assertNotIn("--payload\n", inspect.getsource(runner._remote_run))
        source = inspect.getsource(runner._remote_run)
        self.assertIn("worker_payload.json", source)
        self.assertIn("--payload-file", source)
        # run_worker 接受文件路径并校验 shared_token。
        run_dir = self.root / "remote-run"
        run_dir.mkdir()
        (run_dir / "shared_token").write_text("tok", encoding="utf-8")
        (run_dir / "worker_payload.json").write_text(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "token": "tok",
                    "execution": {
                        "deadline": None,
                        "command": [sys.executable, "-m", "data_juicer.tools.process_data"],
                        "cleanup_grace_s": 0.1,
                    },
                    "statistics": {},
                    "group": {},
                    "repeat_index": 0,
                    "warmup": False,
                    "attempt": 0,
                }
            ),
            encoding="utf-8",
        )
        from unittest.mock import patch

        with patch("dj_benchmark.runner.run_once", return_value={"valid": True}) as once:
            self.assertEqual(runner.run_worker(str(run_dir / "worker_payload.json")), 0)
        once.assert_called_once()
        with self.assertRaisesRegex(ConfigError, "无法读取共享 payload"):
            runner.run_worker(str(self.root / "missing.json"))
        corrupt = self.root / "corrupt.json"
        corrupt.write_text("{截断的半写文件", encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "无法读取共享 payload"):
            runner.run_worker(str(corrupt))

    def test_suite_lock_rejects_non_posix(self):
        from unittest.mock import patch

        from dj_benchmark.runner import suite_lock

        with patch("dj_benchmark.runner.os.name", "nt"):
            with self.assertRaisesRegex(ConfigError, "仅支持 POSIX"):
                with suite_lock(self.root):
                    pass

    def test_high_cv_rerun_records_final_cv_warning(self):
        from dj_benchmark.report import write_reports
        from dj_benchmark.runner import run_suite

        counter = self.root / "count"
        counter.write_text("0", encoding="utf-8")
        self.fake.write_text(f"""import argparse, pathlib, shutil, yaml
parser = argparse.ArgumentParser()
parser.add_argument('--config')
parser.add_argument('--debug', action='store_true')
args = parser.parse_args()
cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
shutil.copyfile(cfg['dataset_path'], cfg['export_path'])
c = pathlib.Path({str(counter)!r})
n = int(c.read_text())
c.write_text(str(n + 1))
print('Op [fake_mapper] running with number of procs:1')
print('[1/1] OP [fake_mapper] Done in %.3fs. Left 1 samples.' % (31.0 * (n + 1)))
""")
        self.config["execution"].update(warmups=0, repeats=2)
        suite = self.suite()
        self.assertEqual(run_suite(suite), 0)
        root = Path(suite["output_dir"])
        warnings = [
            w for path in root.glob("runs/*/result.json") for w in json.loads(path.read_text()).get("warnings", [])
        ]
        self.assertTrue(any("高 CV 触发补采样" in w and "最终 CV" in w for w in warnings))
        write_reports(root)

    def test_validate_record_subset_reports_non_path_media_leaf(self):
        from dj_benchmark.data import validate_record_subset

        media = self.root / "media"
        media.mkdir()
        source = self.root / "src.jsonl"
        source.write_text('{"id":1,"text":"a","images":["p.png"]}\n', encoding="utf-8")
        output = self.root / "out.jsonl"
        output.write_text('{"id":1,"text":"a","images":[7]}\n', encoding="utf-8")
        manifest = {"path": str(source), "media_root": str(media), "media_keys": {"image": ["images"]}}
        validation = {"kind": "mapper", "id_key": "id"}
        errors = validate_record_subset(str(output), manifest, validation, self.root, lambda: None)
        self.assertEqual(len(errors), 1)
        self.assertIn("非路径标量", errors[0])
        self.assertIn("images", errors[0])


if __name__ == "__main__":
    unittest.main()
