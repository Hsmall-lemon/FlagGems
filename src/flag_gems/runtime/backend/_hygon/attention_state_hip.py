# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional gfx936/gfx938 STATE kernel; other configurations retain the Triton path."""

import ctypes
import fcntl
import functools
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import triton

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def _find_hip_compiler(arch: str):
    candidates = []
    env_clang = os.environ.get("FLAG_GEMS_HYGON_CLANG")
    if env_clang:
        candidates.append(Path(env_clang))
    aillvm_clang = Path("/opt/flagos/toolchains/aillvm/bin/clang++")
    candidates.append(aillvm_clang)
    if arch == "gfx938":
        which_clang = shutil.which("clang++")
        if which_clang:
            candidates.append(Path(which_clang))
        for env_key in ("ROCM_PATH", "HIP_PATH"):
            base = os.environ.get(env_key)
            if base:
                p = Path(base)
                if p.name == "hip":
                    p = p.parent
                candidates.append(p / "llvm" / "bin" / "clang++")
        candidates.append(Path("/opt/dtk/llvm/bin/clang++"))
        candidates.append(Path("/opt/rocm/llvm/bin/clang++"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _resolve_rocm_path(compiler: Path) -> Path:
    env_rocm = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    if env_rocm:
        rocm = Path(env_rocm)
        return rocm.parent if rocm.name == "hip" else rocm
    # DTK layout: <dtk_root>/llvm/bin/clang++ -> <dtk_root>
    if compiler.parent.name == "bin" and compiler.parent.parent.name == "llvm":
        candidate = compiler.parent.parent.parent
        if (candidate / "lib").is_dir():
            return candidate
    return Path("/opt/rocm")


@functools.lru_cache(maxsize=1)
def _load_state_kernel():
    try:
        target = triton.runtime.driver.active.get_current_target()
        arch = target.arch
        if arch not in ("gfx936", "gfx938"):
            return None
        compiler = _find_hip_compiler(arch)
        if compiler is None:
            return None
        rocm = _resolve_rocm_path(compiler)
        source = Path(__file__).with_suffix(".cpp")
        flags = [
            "-x",
            "hip",
            f"--offload-arch={arch}",
            f"--rocm-path={rocm}",
            "-O3",
            "-ffast-math",
        ]
        # Only pass aillvm-specific LLVM backend switches when building with aillvm on gfx936.
        if arch == "gfx936" and "aillvm" in str(compiler):
            flags.extend(
                [
                    "-mllvm=-support-768-vgprs=true",
                    "-mllvm=-check-valu-data-forward-hazards=0",
                    "-mllvm=-disable-cluster-lds-memops=true",
                    "-mllvm=-enable-hcu-approx-func-fp-math=true",
                    "-mllvm=-hcu-update-wait-by-reverse-search=true",
                    "-mllvm=-hcu-pre-emit-load-store-opt=false",
                ]
            )
        flags.extend(
            [
                "-std=c++17",
                "-fPIC",
                "-shared",
            ]
        )
        identity = (
            source.read_bytes()
            + repr((arch, str(compiler), compiler.stat().st_mtime_ns, flags)).encode()
        )
        digest = hashlib.sha256(identity).hexdigest()
        cache_root = os.environ.get("XDG_CACHE_HOME") or os.environ.get("TMPDIR")
        cache = Path(cache_root) if cache_root else (Path.home() / ".cache")
        cache = cache / "flag_gems" / "hygon_state_flash" / digest
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        binary = cache / "kernel.so"
        with (cache / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not binary.exists():
                with tempfile.TemporaryDirectory(dir=cache) as build_dir:
                    output = Path(build_dir) / "kernel.so"
                    command = [
                        str(compiler),
                        *flags,
                        str(source),
                        f"-L{rocm / 'lib'}",
                        "-lamdhip64",
                        "-o",
                        str(output),
                    ]
                    env = os.environ.copy()
                    env["HIP_PATH"] = str(rocm)
                    build = subprocess.run(
                        command, env=env, capture_output=True, text=True, timeout=300
                    )
                    if build.returncode:
                        raise RuntimeError(build.stderr[-4000:])
                    output.replace(binary)
        library = ctypes.CDLL(str(binary))
        library.launch_state_flash.argtypes = [ctypes.c_void_p] * 8
        library.launch_state_flash.restype = ctypes.c_int
        library.launch_short_state_flash.argtypes = [ctypes.c_void_p] * 7
        library.launch_short_state_flash.restype = ctypes.c_int
        return library
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        logger.warning("%s STATE kernel unavailable; using Triton: %s", getattr(locals().get("target"), "arch", "hygon"), exc)
        return None


def launch_state_kernel(q, k, v, norms, flags, out, lse):
    library = _load_state_kernel()
    if library is None:
        return False
    stream = torch_device_fn.current_stream(q.device).cuda_stream
    pointers = [
        ctypes.c_void_p(x.data_ptr()) for x in (q, k, v, norms, flags, out, lse)
    ]
    status = library.launch_state_flash(*pointers, ctypes.c_void_p(stream))
    if status:
        raise RuntimeError(f"gfx936 STATE FlashAttention launch failed: HIP {status}")
    return True


def launch_short_state_kernel(q, k, v, flags, out, lse):
    library = _load_state_kernel()
    if library is None:
        return False
    stream = torch_device_fn.current_stream(q.device).cuda_stream
    pointers = [ctypes.c_void_p(x.data_ptr()) for x in (q, k, v, flags, out, lse)]
    status = library.launch_short_state_flash(*pointers, ctypes.c_void_p(stream))
    if status:
        raise RuntimeError(
            f"gfx936 short STATE FlashAttention launch failed: HIP {status}"
        )
    return True
