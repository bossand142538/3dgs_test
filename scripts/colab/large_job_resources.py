"""Effective Colab worker headroom, including container memory limits."""

import os
from pathlib import Path


def memory_headroom(proc=Path("/proc"), cgroup=Path("/sys/fs/cgroup")):
    """Return available host bytes, bounded by every enclosing cgroup limit."""
    options = []
    try:
        for line in (proc / "meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                options.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError):
        pass
    if not options:
        try:
            options.append(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (ValueError, OSError):
            return 0
    roots = [
        (cgroup, "memory.max", "memory.current"),
        (cgroup / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ]
    try:
        for line in (proc / "self/cgroup").read_text().splitlines():
            _, controllers, location = line.split(":", 2)
            target = (
                0
                if not controllers
                else 1
                if "memory" in controllers.split(",")
                else None
            )
            if target is None:
                continue
            base, limit, usage = roots[target]
            child = base / location.lstrip("/")
            if ".." in Path(location).parts:
                continue
            while child != base:
                roots.append((child, limit, usage))
                child = child.parent
    except (OSError, ValueError):
        pass
    for folder, limit, usage in roots:
        try:
            maximum = int((folder / limit).read_text())
            current = int((folder / usage).read_text())
            options.append(max(0, maximum - current))
        except (OSError, ValueError):
            continue
    return min(options)


def can_pipeline(gpu_first, gpu_mib, threads, ram_free, disk_free):
    # A window can hold ~2k 1152px RGBA targets (10 GiB) alongside a second
    # decoder/SfM worker and a Drive archive copy. Background CUDA also needs VRAM.
    return (
        threads >= 4
        and ram_free >= 24 * 2**30
        and disk_free >= 18 * 2**30
        and (not gpu_first or gpu_mib >= 23000)
    )


def direct_final_output(local_free, input_ply_bytes):
    # Local assembly duplicates up to one input-sized owned set, one joined PLY,
    # one full viewer pack, and cached RAD/SPZ conversions plus their working file.
    return local_free < 4 * input_ply_bytes + 2 * 2**30
