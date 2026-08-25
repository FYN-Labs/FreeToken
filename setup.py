from __future__ import annotations

import importlib.util
import platform
from pathlib import Path

from setuptools import setup


ROOT = Path(__file__).parent


_APPLE_SILICON_REQUIRED = (
    "FreeToken on macOS requires a native Apple Silicon arm64 Python. "
    "Intel Macs and Python processes running under Rosetta are unsupported."
)


def _require_supported_build_platform() -> None:
    if platform.system() == "Darwin" and platform.machine() != "arm64":
        raise RuntimeError(_APPLE_SILICON_REQUIRED)


def _check_toolchain() -> None:
    path = ROOT / "python" / "freetoken" / "kernel" / "_toolchain.py"
    spec = importlib.util.spec_from_file_location("_freetoken_toolchain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check_nvcc_matches_torch()


def _cuda_runtime_paths() -> tuple[list[str], list[str]]:
    if CUDA_HOME is None:
        raise RuntimeError(
            "CUDA_HOME is required to build freetoken.kernel._pinned_tensor "
            "because it links against the CUDA runtime API."
        )
    cuda_home = Path(CUDA_HOME)
    library_dirs = [str(cuda_home / "lib64")]
    if (cuda_home / "lib").exists():
        library_dirs.append(str(cuda_home / "lib"))
    return [str(cuda_home / "include")], library_dirs


_require_supported_build_platform()

ext_modules = []
cmdclass = {}
if platform.system() == "Darwin":
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel

    class DarwinArm64Wheel(_bdist_wheel):
        """Prevent a macOS runtime wheel from masquerading as platform neutral."""

        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            _, _, platform_tag = super().get_tag()
            return "py3", "none", platform_tag

    cmdclass = {"bdist_wheel": DarwinArm64Wheel}
else:
    from torch.utils.cpp_extension import BuildExtension, CUDA_HOME, CppExtension

    cuda_include_dirs, cuda_library_dirs = _cuda_runtime_paths()
    _check_toolchain()
    ext_modules = [
        CppExtension(
            name="freetoken.kernel._pinned_tensor",
            sources=[
                "python/freetoken/kernel/csrc/pinned_tensor.cpp",
            ],
            include_dirs=cuda_include_dirs,
            library_dirs=cuda_library_dirs,
            libraries=["cudart"],
            extra_compile_args=["-O3", "-std=c++17"],
        ),
        # CPU-compute MoE executor for --moe-backend cpu. Links cudart for the
        # cudaLaunchHostFunc submit/sync graph nodes; the bf16 GEMV microkernels
        # use per-function target attributes (avx512bf16/avx512f) + a runtime
        # __builtin_cpu_supports dispatch, so the single binary stays portable
        # (scalar fallback) -- no global -march is set.
        CppExtension(
            name="freetoken.kernel._cpu_moe",
            sources=[
                "python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp",
            ],
            include_dirs=cuda_include_dirs,
            library_dirs=cuda_library_dirs,
            libraries=["cudart"],
            extra_compile_args=["-O3", "-std=c++17", "-pthread"],
        ),
    ]
    cmdclass = {"build_ext": BuildExtension.with_options(use_ninja=True)}


setup(
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
