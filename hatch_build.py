"""Hatchling build hook for compiling C++ extensions."""

import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Custom build hook to compile C++ extensions."""

    def initialize(self, version, build_data):
        """Compile C++ extensions before building the wheel."""
        if self.target_name not in ("wheel", "sdist"):
            return

        # Only compile for wheel builds; skip on macOS (C++/OpenMP toolchain issues)
        if self.target_name == "wheel" and sys.platform != "darwin":
            self._build_extensions()
        if version != "editable":
            self._embed_build_info(build_data)

    def _embed_build_info(self, build_data):
        """Record the builder's Git state so installed benchmarks never infer it from the caller's cwd."""
        root = Path(self.root).resolve()
        relative = "dj_benchmark/_build_info.json"

        def git(*args):
            try:
                return subprocess.check_output(
                    ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL, timeout=10, text=True
                ).strip()
            except (OSError, subprocess.SubprocessError):
                return None

        top = git("rev-parse", "--show-toplevel")
        if not top or Path(top).resolve() != root:
            # Wheels built from an sdist reuse the provenance already embedded in it.
            return
        status = git("status", "--porcelain", "--untracked-files=normal")
        info = {
            "schema_version": 1,
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(status) if status is not None else None,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "target": self.target_name,
            "scope": "builder_git_state_at_build_time",
        }
        directory = Path(tempfile.mkdtemp(prefix="dj-build-info-"))
        path = directory / "_build_info.json"
        path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        build_data.setdefault("force_include", {})[str(path)] = relative

    def _build_extensions(self):
        """Build C++ extensions using setuptools."""
        import pybind11
        from Cython.Build import cythonize
        from setuptools import Extension
        from setuptools.command.build_ext import build_ext

        class BuildExt(build_ext):
            """Custom build_ext to add compiler-specific options."""

            def build_extensions(self):
                ct = self.compiler.compiler_type
                opts = []

                if ct == "unix":
                    opts.append("-std=c++11")
                    opts.append("-fvisibility=hidden")
                    # On macOS, ensure clang finds C++ stdlib (fixes 'cstddef' not found)
                    if sys.platform == "darwin":
                        try:
                            sdk = subprocess.run(
                                ["xcrun", "--show-sdk-path"],
                                capture_output=True,
                                text=True,
                                check=True,
                            )
                            if sdk.stdout.strip():
                                opts.append("-isysroot")
                                opts.append(sdk.stdout.strip())
                        except (subprocess.CalledProcessError, FileNotFoundError):
                            pass
                elif ct == "msvc":
                    opts.append("/std:c++11")

                for ext in self.extensions:
                    if ext.language == "c++":
                        ext.extra_compile_args = opts

                build_ext.build_extensions(self)

        # Define extensions
        ext_modules = [
            Extension(
                "data_juicer.ops.deduplicator.minhash",
                sources=["data_juicer/ops/deduplicator/minhash.cpp"],
                include_dirs=[pybind11.get_include()],
                extra_compile_args=["-fopenmp", "-O3"],
                extra_link_args=["-fopenmp"],
                language="c++",
            ),
            Extension(
                "data_juicer.ops.deduplicator.tokenize",
                sources=["data_juicer/ops/deduplicator/tokenize.pyx"],
                extra_compile_args=["-O3"],
            ),
        ]

        # Cythonize
        ext_modules = cythonize(
            ext_modules,
            compiler_directives={
                "language_level": "3",
                "embedsignature": True,
            },
        )

        # Build extensions
        from setuptools.dist import Distribution

        dist = Distribution(attrs={"ext_modules": ext_modules, "cmdclass": {"build_ext": BuildExt}})

        build_ext_cmd = dist.get_command_obj("build_ext")
        build_ext_cmd.ensure_finalized()

        # Set build directory to the package directory
        build_ext_cmd.inplace = 1
        build_ext_cmd.run()

        print("C++ extensions built successfully!")
