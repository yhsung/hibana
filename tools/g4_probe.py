#!/usr/bin/env python3
"""Colab G4 (SM 12.0) runtime probe for Hibana Phase 0 / Gate 0.

Zero external dependencies: runs on Python 3 stdlib only (optional torch query
when available) so it can be piped directly on a fresh Colab runtime.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import json
import mmap
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

GIB = 2**30
MIB = 2**20

PINNED_WHEELS = (
    ("torch", "2.13.0+cu130", "https://download.pytorch.org/whl/cu130/torch/"),
    ("flashinfer-python", "0.6.17", "https://pypi.org/simple/flashinfer-python/"),
    ("flashinfer-jit-cache", "0.6.17+cu130", "https://flashinfer.ai/whl/cu130/flashinfer-jit-cache/"),
    ("triton", "3.8.0", "https://pypi.org/simple/triton/"),
    ("apache-tvm-ffi", "0.1.13.post3", "https://pypi.org/simple/apache-tvm-ffi/"),
    ("nvidia-cutlass-dsl", "4.7.1", "https://pypi.org/simple/nvidia-cutlass-dsl/"),
    ("xgrammar", "0.2.8", "https://pypi.org/simple/xgrammar/"),
    ("b12x", "1.5.0", "https://pypi.org/simple/b12x/"),
)

CU128_FALLBACKS = (
    ("torch", "https://download.pytorch.org/whl/cu128/torch/", None),
    ("flashinfer-jit-cache", "https://flashinfer.ai/whl/cu128/flashinfer-jit-cache/", "0.6.17+cu128"),
)


def _run(cmd: list[str], timeout: int = 15) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, "", str(exc)


def _tool_version(name: str, flag: str = "--version") -> str | None:
    path = shutil.which(name)
    if path is None:
        return None
    rc, out, err = _run([path, flag])
    text = out or err
    if rc != 0 and not text:
        return f"present ({path})"
    first = text.splitlines()[0].strip() if text else ""
    return f"{first} ({path})" if first else path


def probe_host() -> dict:
    """Host architecture, OS, CPU count, /proc/meminfo, and build tools."""
    os_name = None
    os_release = Path("/etc/os-release")
    if os_release.is_file():
        for line in os_release.read_text(errors="replace").splitlines():
            if line.startswith("PRETTY_NAME="):
                os_name = line.split("=", 1)[1].strip().strip('"')
                break
    mem_gib: dict[str, float] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        want = {"MemTotal": "mem_total_gib", "MemAvailable": "mem_available_gib", "SwapTotal": "swap_total_gib"}
        for line in meminfo.read_text(errors="replace").splitlines():
            key, _, rest = line.partition(":")
            if key in want:
                parts = rest.split()
                if parts and parts[0].isdigit():
                    mem_gib[want[key]] = round(int(parts[0]) * 1024 / GIB, 2)
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "release": platform.release(),
        "os_pretty": os_name,
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        **mem_gib,
        "tools": {
            "uv": _tool_version("uv"),
            "g++": _tool_version("g++"),
            "ninja": _tool_version("ninja"),
            "git": _tool_version("git"),
        },
    }


def _cuda_driver_api_version() -> str | None:
    for libname in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(libname)
            ver = ctypes.c_int(0)
            rc = lib.cuDriverGetVersion(ctypes.byref(ver))
            if rc == 0 and ver.value > 0:
                major = ver.value // 1000
                minor = (ver.value % 1000) // 10
                return f"{major}.{minor}"
        except OSError:
            continue
        except AttributeError:
            continue
    return None


def probe_gpu() -> dict:
    """GPU name, SM capability, driver version, VRAM, and optional torch properties."""
    out: dict = {
        "nvidia_smi_present": shutil.which("nvidia-smi") is not None,
        "cuda_driver_api": _cuda_driver_api_version(),
        "gpus": [],
        "torch": None,
    }
    if out["nvidia_smi_present"]:
        fields = "name,compute_cap,driver_version,memory.total,memory.free,pcie.link.gen.max,pcie.link.width.max"
        rc, stdout, stderr = _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
        has_pcie = rc == 0
        if not has_pcie:
            rc, stdout, stderr = _run([
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ])
        if rc == 0 and stdout:
            for line in stdout.splitlines():
                cols = [c.strip() for c in line.split(",")]
                if len(cols) >= 5:
                    entry = {
                        "name": cols[0],
                        "compute_cap": cols[1],
                        "driver_version": cols[2],
                        "vram_total_mib": cols[3],
                        "vram_free_mib": cols[4],
                    }
                    if has_pcie and len(cols) >= 7:
                        entry["pcie_gen_max"] = cols[5]
                        entry["pcie_width_max"] = cols[6]
                    out["gpus"].append(entry)
        elif stderr:
            out["nvidia_smi_error"] = stderr.splitlines()[0]

    try:
        import torch  # type: ignore[import-not-found]

        tinfo: dict = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            tinfo.update({
                "device_name": props.name,
                "capability": f"{props.major}.{props.minor}",
                "sm_count": props.multi_processor_count,
                "l2_cache_mib": round(getattr(props, "L2_cache_size", 0) / MIB, 2) if hasattr(props, "L2_cache_size") else None,
                "shared_mem_per_block_optin_kib": round(getattr(props, "shared_memory_per_block_optin", 0) / 1024, 1)
                if hasattr(props, "shared_memory_per_block_optin") else None,
                "total_vram_gib": round(total_b / GIB, 2),
                "free_vram_gib": round(free_b / GIB, 2),
            })
        out["torch"] = tinfo
    except Exception as exc:  # noqa: BLE001
        out["torch"] = {"available": False, "reason": str(exc)}
    return out


def _compile_test(nvcc: str, src: str, arch_flag: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="hibana_nvcc_") as td:
        cu = Path(td) / "test.cu"
        obj = Path(td) / "test.o"
        cu.write_text(src)
        rc, stdout, stderr = _run([nvcc, "-O2", f"-gencode={arch_flag}", "-c", str(cu), "-o", str(obj)], timeout=60)
        msg = ""
        if rc != 0:
            lines = [ln.strip() for ln in (stderr or stdout).splitlines() if ln.strip()]
            msg = next((ln for ln in lines if "error" in ln.lower() or "fatal" in ln.lower()), lines[0] if lines else f"exit {rc}")
        return {"ok": rc == 0, "arch": arch_flag, "error": msg or None}


def probe_cuda_toolkit(skip_compile: bool = False) -> dict:
    """Check nvcc, /usr/local/cuda* directories, and SM120 / sm_120a NVFP4 PTX compilation."""
    nvcc_default = Path("/usr/local/cuda/bin/nvcc")
    nvcc = str(nvcc_default) if nvcc_default.is_file() else shutil.which("nvcc")
    cuda_dirs = sorted(str(p) for p in Path("/usr/local").glob("cuda*")) if Path("/usr/local").is_dir() else []
    version_line = None
    if nvcc:
        rc, out, err = _run([nvcc, "--version"])
        text = out or err
        if rc == 0 and text:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            version_line = next((ln for ln in lines if "release" in ln.lower()), lines[-1])

    compile_sm120 = None
    compile_sm120a_nvfp4 = None
    if nvcc and not skip_compile:
        src_basic = '__global__ void k(float* x) { if (threadIdx.x == 0) x[0] += 1.0f; }\n'
        src_nvfp4 = (
            "#include <stdint.h>\n"
            "__global__ void k_nvfp4(uint8_t* out, float a, float b) {\n"
            "    uint32_t r;\n"
            '    asm("{ .reg .b8 e; cvt.rn.satfinite.e2m1x2.f32 e, %1, %2; cvt.u32.u8 %0, e; }" '
            ': "=r"(r) : "f"(a), "f"(b));\n'
            "    if (threadIdx.x == 0) *out = static_cast<uint8_t>(r);\n"
            "}\n"
        )
        compile_sm120 = _compile_test(nvcc, src_basic, "arch=compute_120,code=sm_120")
        compile_sm120a_nvfp4 = _compile_test(nvcc, src_nvfp4, "arch=compute_120a,code=sm_120a")

    return {
        "cuda_home": os.environ.get("CUDA_HOME"),
        "nvcc_path": nvcc,
        "nvcc_version": version_line,
        "usr_local_cuda_dirs": cuda_dirs,
        "compile_sm120": compile_sm120,
        "compile_sm120a_nvfp4": compile_sm120a_nvfp4,
    }


def _stat_reads_us(fd: int, offsets: list[int], size: int = 128) -> dict[str, float]:
    times_us = []
    for off in offsets:
        t0 = time.perf_counter_ns()
        _ = os.pread(fd, size, off)
        times_us.append((time.perf_counter_ns() - t0) / 1000.0)
    times_us.sort()
    p95_idx = min(len(times_us) - 1, int(0.95 * len(times_us)))
    return {
        "median_us": round(statistics.median(times_us), 2),
        "p95_us": round(times_us[p95_idx], 2),
    }


def probe_disk_and_io(io_test_mb: int = 32) -> dict:
    """Measure free disk space and optional Linux preadv(RWF_NOWAIT) / O_DIRECT / random pread latency."""
    candidates = ["/", "/content", "/tmp", "/content/drive/MyDrive"]
    disks = []
    seen_devs: set[int] = set()
    for raw in candidates:
        p = Path(raw)
        if not p.exists():
            continue
        try:
            dev = p.stat().st_dev
            if dev in seen_devs:
                continue
            seen_devs.add(dev)
            usage = shutil.disk_usage(p)
            disks.append({
                "path": raw,
                "total_gib": round(usage.total / GIB, 1),
                "free_gib": round(usage.free / GIB, 1),
            })
        except OSError:
            continue

    io_info: dict = {"skipped": io_test_mb <= 0 or platform.system() != "Linux"}
    if io_info["skipped"]:
        if io_test_mb > 0 and platform.system() != "Linux":
            io_info["reason"] = f"Linux-only I/O probe (host is {platform.system()})"
        return {"disks": disks, "io": io_info}

    base = Path("/content") if Path("/content").is_dir() and os.access("/content", os.W_OK) else Path(tempfile.gettempdir())
    io_info["test_dir"] = str(base)
    io_info["test_mib"] = io_test_mb
    total_bytes = io_test_mb * MIB
    with tempfile.TemporaryDirectory(prefix="hibana_io_", dir=str(base)) as td:
        fpath = Path(td) / "probe.bin"
        chunk = os.urandom(MIB)
        with open(fpath, "wb") as fh:
            for _ in range(io_test_mb):
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())

        fd = os.open(fpath, os.O_RDONLY)
        try:
            # RWF_NOWAIT probe (used by PleTable.gather on Linux)
            if hasattr(os, "RWF_NOWAIT") and hasattr(os, "preadv"):
                buf = bytearray(128)
                try:
                    os.preadv(fd, [buf], 0, os.RWF_NOWAIT)
                    io_info["rwf_nowait_supported"] = True
                except OSError as exc:
                    io_info["rwf_nowait_supported"] = False
                    io_info["rwf_nowait_errno"] = errno.errorcode.get(exc.errno, str(exc.errno))
            else:
                io_info["rwf_nowait_supported"] = None

            # O_DIRECT probe with page-aligned buffer and offset
            if hasattr(os, "O_DIRECT"):
                try:
                    dfd = os.open(fpath, os.O_RDONLY | os.O_DIRECT)
                    try:
                        mm = mmap.mmap(-1, 4096)
                        try:
                            os.preadv(dfd, [mm], 0)
                            io_info["o_direct_supported"] = True
                        finally:
                            mm.close()
                    finally:
                        os.close(dfd)
                except OSError as exc:
                    io_info["o_direct_supported"] = False
                    io_info["o_direct_errno"] = errno.errorcode.get(exc.errno, str(exc.errno))
            else:
                io_info["o_direct_supported"] = None

            rng = random.Random(0)
            offsets = [rng.randrange(0, total_bytes - 128) for _ in range(500)]
            io_info["warm_pread_128b"] = _stat_reads_us(fd, offsets)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(fd, 0, total_bytes, os.POSIX_FADV_DONTNEED)
                io_info["cold_pread_128b"] = _stat_reads_us(fd, offsets)
        finally:
            os.close(fd)

    return {"disks": disks, "io": io_info}


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, val in attrs:
            if key.lower() == "href" and val:
                self.links.append(val)


def _fetch_wheel_names(index_url: str, timeout: int = 10) -> tuple[list[str], str | None]:
    req = urllib.request.Request(index_url, headers={"User-Agent": "hibana-g4-probe/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return [], str(exc)

    parser = _LinkParser()
    parser.feed(body)
    wheels: list[str] = []
    for href in parser.links:
        path = urllib.parse.urlsplit(href).path
        fname = urllib.parse.unquote(path.rsplit("/", 1)[-1])
        if fname.endswith(".whl"):
            wheels.append(fname)
    return wheels, None


def _parse_wheel_tag(fname: str) -> tuple[str, str, str, str, str] | None:
    stem = fname[:-4]
    parts = stem.split("-")
    if len(parts) < 5:
        return None
    dist, ver = parts[0], parts[1]
    py, abi, plat = parts[-3], parts[-2], parts[-1]
    return dist.lower().replace("-", "_").replace(".", "_"), ver, py, abi, plat


def _matches_x86_64_py312(py: str, abi: str, plat: str) -> bool:
    plat_tags = plat.split(".")
    plat_ok = any(p == "any" or ("linux" in p and p.endswith("x86_64")) for p in plat_tags)
    if not plat_ok:
        return False
    py_tags = py.split(".")
    abi_tags = abi.split(".")
    if "none" in abi_tags and "any" in plat_tags and any(p.startswith(("py3", "cp3")) for p in py_tags):
        return True
    if "abi3" in abi_tags and any(p.startswith(("cp3", "py3")) for p in py_tags):
        return True
    return "cp312" in py_tags


def _version_sort_key(ver: str) -> tuple:
    base = ver.split("+", 1)[0]
    nums = [int(x) for x in re.findall(r"\d+", base)]
    return tuple(nums), ver


def probe_wheels(skip_wheels: bool = False) -> dict:
    """Verify x86_64 Python 3.12 wheel existence for pinned cu130 packages and cu128 fallbacks."""
    if skip_wheels:
        return {"skipped": True, "pinned": [], "fallbacks": []}

    pinned_results = []
    for pkg, ver, url in PINNED_WHEELS:
        norm = pkg.lower().replace("-", "_").replace(".", "_")
        wheels, err = _fetch_wheel_names(url)
        matched = []
        for fname in wheels:
            parsed = _parse_wheel_tag(fname)
            if not parsed:
                continue
            w_dist, w_ver, py, abi, plat = parsed
            if w_dist == norm and w_ver == ver and _matches_x86_64_py312(py, abi, plat):
                matched.append(fname)
        pinned_results.append({
            "package": pkg,
            "version": ver,
            "index": url,
            "found": bool(matched),
            "sample_wheel": matched[0] if matched else None,
            "error": err,
        })

    fallback_results = []
    for pkg, url, exact_ver in CU128_FALLBACKS:
        norm = pkg.lower().replace("-", "_").replace(".", "_")
        wheels, err = _fetch_wheel_names(url)
        candidates: list[tuple[str, str]] = []
        for fname in wheels:
            parsed = _parse_wheel_tag(fname)
            if not parsed:
                continue
            w_dist, w_ver, py, abi, plat = parsed
            if w_dist == norm and _matches_x86_64_py312(py, abi, plat):
                if exact_ver is None or w_ver == exact_ver:
                    candidates.append((w_ver, fname))
        candidates.sort(key=lambda item: _version_sort_key(item[0]))
        best_ver, best_whl = candidates[-1] if candidates else (None, None)
        fallback_results.append({
            "package": pkg,
            "target_version": exact_ver or "latest cp312 x86_64",
            "index": url,
            "found": best_whl is not None,
            "resolved_version": best_ver,
            "sample_wheel": best_whl,
            "error": err,
        })

    return {"skipped": False, "pinned": pinned_results, "fallbacks": fallback_results}


def _parse_ver_tuple(text: str | None) -> tuple[int, ...] | None:
    if not text:
        return None
    nums = [int(x) for x in re.findall(r"\d+", text)]
    return tuple(nums) if nums else None


def evaluate_gate0(report: dict) -> list[dict]:
    """Evaluate Gate 0 readiness items (PASS / FAIL / WARN / SKIP)."""
    host = report["host"]
    gpu = report["gpu"]
    cuda = report["cuda"]
    disk = report["disk_io"]
    wheels = report["wheels"]

    checks: list[dict] = []

    arch = host.get("machine")
    checks.append({
        "item": "Host architecture (x86_64)",
        "status": "PASS" if arch == "x86_64" else "FAIL",
        "detail": f"machine={arch}",
    })

    gpus = gpu.get("gpus") or []
    if not gpus:
        checks.append({"item": "GPU SM 12.0 & VRAM >= 80 GiB", "status": "FAIL", "detail": "no NVIDIA GPU detected"})
        checks.append({"item": "Driver supports CUDA >= 13.0 (>= 580)", "status": "FAIL", "detail": "no GPU driver detected"})
    else:
        g0 = gpus[0]
        cc = g0.get("compute_cap")
        try:
            vram_gib = float(g0.get("vram_total_mib", 0)) / 1024.0
        except ValueError:
            vram_gib = 0.0
        gpu_ok = cc == "12.0" and vram_gib >= 80.0
        checks.append({
            "item": "GPU SM 12.0 & VRAM >= 80 GiB",
            "status": "PASS" if gpu_ok else "FAIL",
            "detail": f"{g0.get('name')}, CC={cc}, VRAM={vram_gib:.1f} GiB",
        })
        drv_tup = _parse_ver_tuple(g0.get("driver_version"))
        api_tup = _parse_ver_tuple(gpu.get("cuda_driver_api"))
        drv_ok = (api_tup is not None and api_tup >= (13, 0)) or (drv_tup is not None and drv_tup[0] >= 580)
        checks.append({
            "item": "Driver supports CUDA >= 13.0 (>= 580)",
            "status": "PASS" if drv_ok else "WARN",
            "detail": f"driver={g0.get('driver_version')}, cuDriverGetVersion={gpu.get('cuda_driver_api')}",
        })

    c_nvfp4 = cuda.get("compile_sm120a_nvfp4")
    if not cuda.get("nvcc_path"):
        checks.append({"item": "nvcc compiles sm_120a + NVFP4 PTX", "status": "FAIL", "detail": "nvcc not found"})
    elif c_nvfp4 is None:
        checks.append({"item": "nvcc compiles sm_120a + NVFP4 PTX", "status": "SKIP", "detail": "skipped via --skip-compile"})
    else:
        checks.append({
            "item": "nvcc compiles sm_120a + NVFP4 PTX",
            "status": "PASS" if c_nvfp4["ok"] else "FAIL",
            "detail": cuda.get("nvcc_version") if c_nvfp4["ok"] else c_nvfp4.get("error"),
        })

    max_free = max((d["free_gib"] for d in disk.get("disks") or []), default=0.0)
    checks.append({
        "item": "Free disk space >= 60 GiB",
        "status": "PASS" if max_free >= 60.0 else "FAIL",
        "detail": f"max free={max_free:.1f} GiB",
    })

    if wheels.get("skipped"):
        checks.append({"item": "Pinned x86_64 cu130 wheels", "status": "SKIP", "detail": "skipped via --skip-wheels"})
    else:
        pinned = wheels["pinned"]
        missing = [w["package"] for w in pinned if not w["found"]]
        checks.append({
            "item": "Pinned x86_64 cu130 wheels",
            "status": "PASS" if not missing else "FAIL",
            "detail": f"{len(pinned) - len(missing)}/{len(pinned)} found" + (f" (missing: {', '.join(missing)})" if missing else ""),
        })

    return checks


def render_markdown(report: dict) -> str:
    """Format probe report as Markdown ready for reports/002-g4-runtime-probe.md."""
    host = report["host"]
    gpu = report["gpu"]
    cuda = report["cuda"]
    disk = report["disk_io"]
    wheels = report["wheels"]
    gate = report["gate0"]

    lines = ["# Hibana Colab G4 Runtime Probe (Phase 0 / Gate 0)", ""]
    lines.append("## Gate 0 Summary")
    lines.append("")
    lines.append("| Check | Status | Detail |")
    lines.append("|---|---|---|")
    for row in gate:
        lines.append(f"| {row['item']} | **{row['status']}** | {row['detail']} |")

    lines.extend(["", "## Host & Toolchain", ""])
    lines.append(f"- System: `{host.get('system')}` / `{host.get('machine')}` ({host.get('release')})")
    if host.get("os_pretty"):
        lines.append(f"- OS: `{host['os_pretty']}`")
    lines.append(f"- Python: `{host.get('python')}`, CPUs: `{host.get('cpu_count')}`")
    if "mem_total_gib" in host:
        lines.append(f"- Host RAM: `{host['mem_total_gib']} GiB` total, `{host.get('mem_available_gib')} GiB` available, swap `{host.get('swap_total_gib', 0)} GiB`")
    for name, ver in (host.get("tools") or {}).items():
        lines.append(f"- `{name}`: `{ver or 'not found'}`")

    lines.extend(["", "## GPU & PyTorch", ""])
    gpus = gpu.get("gpus") or []
    if gpus:
        for i, g in enumerate(gpus):
            pcie = f", PCIe Gen{g['pcie_gen_max']} x{g['pcie_width_max']}" if "pcie_gen_max" in g else ""
            lines.append(
                f"- GPU[{i}]: `{g['name']}`, CC `{g['compute_cap']}`, Driver `{g['driver_version']}`, "
                f"VRAM `{g['vram_total_mib']} MiB` (`{g['vram_free_mib']} MiB` free){pcie}"
            )
    else:
        lines.append(f"- nvidia-smi: `{gpu.get('nvidia_smi_error', 'no GPU detected')}`")
    lines.append(f"- `cuDriverGetVersion`: `{gpu.get('cuda_driver_api')}`")
    tinfo = gpu.get("torch") or {}
    if tinfo.get("cuda_available"):
        lines.append(
            f"- PyTorch `{tinfo['version']}` (CUDA `{tinfo['cuda_version']}`): `{tinfo['device_name']}`, "
            f"CC `{tinfo['capability']}`, SMs `{tinfo['sm_count']}`, L2 `{tinfo.get('l2_cache_mib')} MiB`, "
            f"SMEM opt-in `{tinfo.get('shared_mem_per_block_optin_kib')} KiB`, "
            f"VRAM `{tinfo['free_vram_gib']}/{tinfo['total_vram_gib']} GiB`"
        )
    else:
        lines.append(f"- PyTorch: `{tinfo}`")

    lines.extend(["", "## CUDA Toolkit & SM 12.0 Compile", ""])
    lines.append(f"- `CUDA_HOME`: `{cuda.get('cuda_home')}`, `nvcc`: `{cuda.get('nvcc_path')}`")
    lines.append(f"- `nvcc --version`: `{cuda.get('nvcc_version')}`")
    lines.append(f"- `/usr/local/cuda*`: `{cuda.get('usr_local_cuda_dirs')}`")
    for key in ("compile_sm120", "compile_sm120a_nvfp4"):
        res = cuda.get(key)
        if res is not None:
            lines.append(f"- `{key}` (`{res['arch']}`): `{'OK' if res['ok'] else 'FAIL: ' + str(res['error'])}`")

    lines.extend(["", "## Disk & I/O", ""])
    for d in disk.get("disks") or []:
        lines.append(f"- `{d['path']}`: `{d['free_gib']} GiB` free / `{d['total_gib']} GiB` total")
    io = disk.get("io") or {}
    if not io.get("skipped"):
        lines.append(f"- I/O probe (`{io.get('test_dir')}`, {io.get('test_mib')} MiB): `RWF_NOWAIT={io.get('rwf_nowait_supported')}`, `O_DIRECT={io.get('o_direct_supported')}`")
        if "warm_pread_128b" in io:
            lines.append(f"- Warm 128B pread: median `{io['warm_pread_128b']['median_us']} us`, p95 `{io['warm_pread_128b']['p95_us']} us`")
        if "cold_pread_128b" in io:
            lines.append(f"- Cold 128B pread (after DONTNEED): median `{io['cold_pread_128b']['median_us']} us`, p95 `{io['cold_pread_128b']['p95_us']} us`")
    elif io.get("reason"):
        lines.append(f"- I/O probe: `{io['reason']}`")

    if not wheels.get("skipped"):
        lines.extend(["", "## x86_64 Python 3.12 Wheel Availability (cu130 + cu128 fallback)", ""])
        lines.append("| Package | Target Version | Found | Wheel / Note |")
        lines.append("|---|---|---|---|")
        for w in wheels["pinned"]:
            note = w["sample_wheel"] or w["error"] or "not found"
            lines.append(f"| `{w['package']}` | `{w['version']}` | {'YES' if w['found'] else 'NO'} | `{note}` |")
        for fb in wheels["fallbacks"]:
            note = fb["sample_wheel"] or fb["error"] or "not found"
            ver = fb["resolved_version"] or fb["target_version"]
            lines.append(f"| `{fb['package']}` (cu128 fallback) | `{ver}` | {'YES' if fb['found'] else 'NO'} | `{note}` |")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--io-test-mb", type=int, default=32, help="MiB temporary file for Linux I/O latency check (0 to skip)")
    ap.add_argument("--skip-compile", action="store_true", help="skip nvcc SM120 / NVFP4 PTX compile check")
    ap.add_argument("--skip-wheels", action="store_true", help="skip HTTP PEP 503 wheel index checks")
    ap.add_argument("--json-out", type=Path, default=None, help="optional path to write JSON report")
    ap.add_argument("--md-out", type=Path, default=None, help="optional path to write Markdown report")
    args = ap.parse_args(argv)

    report = {
        "host": probe_host(),
        "gpu": probe_gpu(),
        "cuda": probe_cuda_toolkit(skip_compile=args.skip_compile),
        "disk_io": probe_disk_and_io(io_test_mb=args.io_test_mb),
        "wheels": probe_wheels(skip_wheels=args.skip_wheels),
    }
    report["gate0"] = evaluate_gate0(report)

    md = render_markdown(report)
    print(md, end="")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
