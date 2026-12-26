"""Which accelerator is there and how much of its memory a model may use (no torch required)."""

import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Hardware:
    backend: str  # "cuda" | "metal" | "cpu"
    budget_gb: float  # memory usable for the model on that backend
    # details for the report; they do not take part in comparisons
    name: str = field(default="", compare=False)
    total_gb: float | None = field(default=None, compare=False)  # RAM (metal, cpu) or VRAM of all GPUs (cuda)
    available_gb: float | None = field(default=None, compare=False)  # RAM that is free right now
    gpus: tuple[tuple[str, float, float], ...] = field(default=(), compare=False)  # (name, total GB, free GB)


def _cuda_devices() -> list[tuple[str, float, float]]:
    """(name, total GB, free GB) of every NVIDIA GPU, [] without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        devices = []
        for line in out.strip().splitlines():
            name, total, free = (x.strip() for x in line.rsplit(",", 2))
            devices.append((name, float(total) / 1024, float(free) / 1024))  # MiB -> GiB
        return devices
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def _cuda_free_gb() -> float | None:
    """Free memory of all GPUs (llama.cpp splits the layers over every visible GPU), or None without NVIDIA GPU."""
    devices = _cuda_devices()
    return sum(free for _, _, free in devices) if devices else None


def _system_ram_gb() -> float | None:
    """Memory that is free for a model: MemAvailable on Linux; total RAM on macOS (see ``_mac_ram_available_gb``)."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout
            return int(out.strip()) / 2**30
        if sys.platform.startswith("linux"):
            match = re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())
            if match:
                return int(match.group(1)) / 2**20
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        return None


def _mac_ram_available_gb() -> float | None:
    """Free + inactive + speculative + purgeable pages from ``vm_stat``: what macOS can hand out without swapping."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True, timeout=10).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        pages = sum(
            int(m.group(1))
            for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
            if (m := re.search(rf"{key}:\s+(\d+)", out))
        )
        return pages * page / 2**30
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        return None


def _mac_wired_limit_gb() -> float | None:
    """GPU memory limit set by the user (``sudo sysctl iogpu.wired_limit_mb=...``), None for the default (0)."""
    try:
        out = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, check=True)
        mb = int(out.stdout.strip())
        return mb / 1024 if mb > 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _mac_chip() -> str:
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "Apple Silicon"


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def usable_vram_gb(free_gb: float) -> float:
    """Part of a GPU's free memory to plan with: 90 %, but never less than free minus a fixed 0.8 GB reserve.

    The reserve (CUDA context growth, fragmentation, the display) is fixed, not proportional, so a 12 GB card is not
    penalized with 10 % (1.2 GB) and a 48 GB card not with 4.8 GB. Small cards keep the 10 % margin.
    """
    return max(free_gb * 0.9, free_gb - 0.8)


def metal_budget_gb(ram_gb: float, wired_limit_gb: float | None = None) -> float:
    """GPU-usable share of the unified memory of an Apple-Silicon Mac.

    macOS lets the GPU wire about 2/3 of RAM (8 GB -> 5.3 GB, 16 GB -> 10.7 GB) and 3/4 from 48 GB on. A limit that
    the user raised with ``iogpu.wired_limit_mb`` is used as it is, minus 0.5 GB for the system.
    """
    if wired_limit_gb is not None:
        return min(wired_limit_gb, ram_gb) - 0.5
    return ram_gb * (0.75 if ram_gb >= 48 else 0.65)


def detect_hardware(memory_budget_gb: float | None = None) -> Hardware:
    """
    CUDA : sum over all GPUs of ``usable_vram_gb(free VRAM)`` (llama.cpp splits layers over every visible GPU).
    Metal: unified memory; ``metal_budget_gb`` (about 2/3 of RAM, 3/4 from 48 GB, or the user's wired limit).
    CPU  : 60 % of the available RAM (the OS and Python need the rest).
    ``memory_budget_gb`` overrides the budget, the rest of the report stays as detected.
    """
    devices = _cuda_devices()
    free = _cuda_free_gb()
    if free is not None:
        usable = sum(usable_vram_gb(f) for _, _, f in devices) if devices else usable_vram_gb(free)
        name = " + ".join(n for n, _, _ in devices) if devices else "NVIDIA GPU"
        total = sum(t for _, t, _ in devices) if devices else None
        return Hardware("cuda", memory_budget_gb or usable, name, total, free, tuple(devices))
    ram = _system_ram_gb()
    if _is_apple_silicon() and ram is not None:
        budget = memory_budget_gb or metal_budget_gb(ram, _mac_wired_limit_gb())
        return Hardware("metal", budget, _mac_chip(), ram, _mac_ram_available_gb())
    cpu_budget = memory_budget_gb or (ram * 0.6 if ram is not None else 4.0)
    return Hardware("cpu", cpu_budget, platform.processor() or platform.machine(), ram, ram)
