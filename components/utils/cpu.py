"""CPU resources usable by this process."""

from __future__ import annotations

import os
from pathlib import Path


def effective_cpu_count() -> int:
    """CPUs this process may actually use: affinity mask and cgroup CPU quota (containers / rented pods).

    ``os.cpu_count()`` reports the host's cores (e.g. 64-256 on an EPYC node) even when the container is limited
    to a few of them, which leads to far too many DataLoader workers and threads fighting for those few cores.
    """
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    quota = None
    try:  # cgroup v2
        value, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if value != "max":
            quota = int(value) / int(period)
    except (OSError, ValueError):
        try:  # cgroup v1
            value = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if value > 0:
                quota = value / period
        except (OSError, ValueError):
            pass
    if quota is not None:
        count = min(count, max(1, int(quota)))
    return max(1, count)
