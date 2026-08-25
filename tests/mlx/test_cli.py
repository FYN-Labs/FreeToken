from __future__ import annotations

import subprocess
import sys
import unittest
import importlib.util
import runpy
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

from freetoken.cli import _serve_runtime, main as root_main
from freetoken.mlx_backend import _resolve_model_path, build_parser, main


class MLXCliTest(unittest.TestCase):
    def test_serve_runtime_is_consumed_before_backend_import(self):
        with patch("platform.system", return_value="Darwin"), patch(
            "platform.machine", return_value="arm64"
        ):
            self.assertEqual(
                _serve_runtime(["--model", "local"]),
                ("mlx", ["--model", "local"]),
            )
        self.assertEqual(
            _serve_runtime(["--runtime=cuda", "--model", "local"]),
            ("cuda", ["--model", "local"]),
        )
        with self.assertRaisesRegex(ValueError, "auto, cuda, or mlx"):
            _serve_runtime(["--runtime", "unknown"])

    def test_help_is_torch_free(self):
        proc = subprocess.run(
            [sys.executable, "-m", "freetoken.cli", "generate", "--help"],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--model", proc.stdout)
        self.assertNotIn("torch", sys.modules)

    def test_backend_import_is_torch_and_transformers_free_in_fresh_process(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import freetoken.mlx_backend; "
                    "assert 'torch' not in sys.modules; "
                    "assert 'transformers' not in sys.modules; print('IMPORT_SAFE')"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "IMPORT_SAFE")
        self.assertEqual(proc.stderr, "")

    @unittest.skipUnless(
        importlib.util.find_spec("mlx_lm") is not None,
        "MLX serve help requires the freetoken[mlx] extra",
    )
    def test_mlx_serve_help_is_torch_free(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "freetoken.cli",
                "serve",
                "--runtime",
                "mlx",
                "--help",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--served-model-name", proc.stdout)
        self.assertNotIn("PyTorch was not found", proc.stderr)

    def test_root_help_lists_generate_without_importing_torch(self):
        proc = subprocess.run(
            [sys.executable, "-m", "freetoken.cli", "--help"],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("generate", proc.stdout)
        self.assertNotIn("torch", sys.modules)

    def test_package_module_help_and_version_use_server_entrypoint(self):
        help_proc = subprocess.run(
            [sys.executable, "-m", "freetoken", "--help"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        self.assertIn("--served-model-name", help_proc.stdout)
        self.assertNotIn("Traceback", help_proc.stderr)

        version_proc = subprocess.run(
            [sys.executable, "-m", "freetoken", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(version_proc.returncode, 0, version_proc.stderr)
        self.assertRegex(version_proc.stdout, r"^freetoken version \S+\n$")
        self.assertNotIn("Traceback", version_proc.stderr)

    def test_package_module_forwards_legacy_server_arguments(self):
        argv = ["--model", "/models/local", "--port", "1919"]
        with patch.object(sys, "argv", ["python -m freetoken", *argv]), patch(
            "freetoken.cli._run_serve", return_value=0
        ) as run_serve, self.assertRaises(SystemExit) as stopped:
            runpy.run_module("freetoken", run_name="__main__")

        self.assertEqual(stopped.exception.code, 0)
        run_serve.assert_called_once_with(argv)

    def test_intel_macos_and_rosetta_are_rejected_before_imports(self):
        stderr = StringIO()
        with patch("platform.system", return_value="Darwin"), patch(
            "platform.machine", return_value="x86_64"
        ), redirect_stderr(stderr):
            result = root_main(["generate", "--model", "local"])

        self.assertEqual(result, 2)
        self.assertIn("native Apple Silicon arm64 Python", stderr.getvalue())
        self.assertIn("Intel Macs", stderr.getvalue())
        self.assertIn("Rosetta", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertNotIn("torch", sys.modules)

    def test_cuda_only_commands_are_rejected_on_mlx_before_imports(self):
        for argv, command in (
            (["checkpoint", "--help"], "ft checkpoint"),
            (["bench", "bw", "--help"], "ft bench bw"),
        ):
            with self.subTest(command=command):
                stderr = StringIO()
                with patch("platform.system", return_value="Darwin"), patch(
                    "platform.machine", return_value="arm64"
                ), redirect_stderr(stderr):
                    result = root_main(argv)

                self.assertEqual(result, 2)
                self.assertIn(command, stderr.getvalue())
                self.assertIn("Linux NVIDIA CUDA runtime", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())
                self.assertNotIn("torch", sys.modules)

    def test_explicit_cuda_serve_is_rejected_on_macos_before_imports(self):
        stderr = StringIO()
        with patch("platform.system", return_value="Darwin"), patch(
            "platform.machine", return_value="arm64"
        ), redirect_stderr(stderr):
            result = root_main(["serve", "--runtime", "cuda", "--help"])

        self.assertEqual(result, 2)
        self.assertIn("requires Linux", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertNotIn("torch", sys.modules)

    def test_stable_memory_defaults(self):
        args = build_parser().parse_args(["--model", "model"])
        self.assertEqual(args.moe_cache_size, 4)
        self.assertIsNone(args.expert_cache_budget_gb)
        self.assertEqual(args.allocator_cache_mb, 256)
        self.assertIsNone(args.memory_limit_gb)
        self.assertEqual(args.profile, "stable")
        self.assertIsNone(args.shard_cache_size)
        self.assertEqual(args.eval_interval, 1)
        self.assertFalse(args.detailed_timing)
        self.assertIsNone(args.grouped_gemv)
        self.assertIsNone(args.async_overlap)
        self.assertEqual(args.cache_policy, "auto")
        self.assertIsNone(args.draft_model)
        self.assertEqual(args.num_draft_tokens, 2)
        self.assertEqual(args.residency, "auto")
        self.assertEqual(args.system_headroom_gb, 2.0)
        self.assertFalse(args.allow_download)

    def test_non_local_model_requires_explicit_download_permission(self):
        with self.assertRaisesRegex(FileNotFoundError, "--allow-download"):
            _resolve_model_path("org/model")

    def test_performance_profile_is_available(self):
        args = build_parser().parse_args([
            "--model", "model", "--profile", "performance",
        ])
        self.assertEqual(args.profile, "performance")
        self.assertIsNone(args.grouped_gemv)
        self.assertIsNone(args.async_overlap)
        disabled = build_parser().parse_args([
            "--model", "model", "--profile", "performance",
            "--no-grouped-gemv",
        ])
        self.assertFalse(disabled.grouped_gemv)
        no_overlap = build_parser().parse_args([
            "--model", "model", "--profile", "performance",
            "--no-async-overlap",
        ])
        self.assertFalse(no_overlap.async_overlap)

    def test_expert_cache_budget_is_explicit_and_positive(self):
        args = build_parser().parse_args([
            "--model", "model",
            "--expert-cache-budget-gb", "0.75",
        ])
        self.assertEqual(args.expert_cache_budget_gb, 0.75)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            main([
                "--model", "model",
                "--expert-cache-budget-gb", "0",
            ])

    def test_metal_oom_is_reported_without_traceback(self):
        stderr = StringIO()
        with patch("freetoken.mlx_backend.run", side_effect=RuntimeError(
            "[METAL] Insufficient Memory"
        )), redirect_stderr(stderr):
            result = main(["--model", "model"])
        self.assertEqual(result, 1)
        self.assertIn("stopped before exhausting system memory", stderr.getvalue())
        self.assertIn("--moe-cache-size", stderr.getvalue())

    def test_non_memory_metal_error_is_not_mislabeled(self):
        with patch(
            "freetoken.mlx_backend.run",
            side_effect=RuntimeError("[METAL] kernel compilation failed"),
        ), self.assertRaisesRegex(RuntimeError, "kernel compilation failed"):
            main(["--model", "model"])


if __name__ == "__main__":
    unittest.main()
