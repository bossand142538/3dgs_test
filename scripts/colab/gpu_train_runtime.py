"""Select only GPU training paths validated by this runtime's microbenchmark."""

import hashlib
import json
from pathlib import Path

import gpu_train_conv
import torch
from gpu_train_conv import masked_ssim_conv, masked_ssim_reference
from gpu_train_ssim import SOURCE, kernels, masked_ssim_cuda
from train import Targets, masked_ssim

METHODS = {"fused": masked_ssim_cuda, "conv": masked_ssim_conv}
MODES = ("partial", "edge", "empty", "tiny", "all", "bright")


def studio_reference(device, report, half=True):
    """Check the actual training gradient on odd-sized inputs before trusting CUDA pooling."""
    from gpu_train_bench import finite_difference, loss_grad, parity

    generator = torch.Generator(device="cpu").manual_seed(1451)
    shape = (1, 93, 107)
    target = torch.rand((*shape, 3), generator=generator)
    mask = (torch.rand((*shape, 1), generator=generator) > 0.1).float()
    mask[:, :, : shape[2] // 3] = 0
    pred = (0.97 * target.roll(2, 2) + 0.01).requires_grad_(True)
    baseline = loss_grad(masked_ssim, pred, target, mask, half)
    p = pred.detach().to(device).requires_grad_(True)
    t, m = target.to(device), mask.to(device)
    checks = report["ssim_reference_checks"] = {}
    for key, fn in (("legacy", masked_ssim), ("nchw", masked_ssim_reference)):
        value = loss_grad(fn, p, t, m, half)
        checks[key] = {
            "vs_cpu": parity(baseline, value, m),
            "finite_difference": finite_difference(pred, target, mask, half, value[1]),
        }

    def passed(key):
        return all(v["passed"] for v in checks[key].values())

    if not passed("legacy") and passed("nchw"):
        report["ssim_reference"] = "nchw"
        return masked_ssim_reference
    report["ssim_reference"] = "legacy"
    return masked_ssim


def studio_loss(target, mask, report, half=True):
    """Test this clip's actual resolution, masks, loss and gradient before switching."""
    from functools import partial

    from gpu_train_bench import loss_grad, parity, timings

    report["ssim_half_size"] = half
    report["ssim"] = "torch"
    if not target.is_cuda:
        return masked_ssim
    objective = studio_reference(target.device, report, half)
    if objective is masked_ssim_reference:
        report["ssim"] = "torch_nchw"
    try:
        # A deterministic, slightly misplaced prediction leaves the training RNG intact.
        pred = (0.97 * target.roll(2, 2) + 0.01).detach().requires_grad_(True)
        edge = mask.clone()
        edge[:, :, : target.shape[2] // 3] = 0
        tiny = torch.zeros_like(mask)
        tiny[:, target.shape[1] // 2, target.shape[2] // 2] = 1
        candidates = dict(METHODS)
        checks = report["ssim_checks"] = {name: {} for name in candidates}
        for case, valid in (("target", mask), ("edge", edge), ("tiny", tiny)):
            reference = loss_grad(objective, pred, target, valid, half)
            for name, fn in list(candidates.items()):
                try:
                    value = parity(
                        reference, loss_grad(fn, pred, target, valid, half), valid
                    )
                except (ImportError, OSError, RuntimeError) as exc:
                    value = {"passed": False, "reason": str(exc)[:400]}
                checks[name][case] = value
                if not value["passed"]:
                    del candidates[name]
        if candidates:
            methods = {"torch": objective, **candidates}
            calls = {
                name: partial(loss_grad, fn, pred, target, mask, half)
                for name, fn in methods.items()
            }
            ms, _ = timings(calls, repeats=4)
            report["ssim_loss_gradient_ms"] = ms
            best = min(ms, key=ms.get)
            if ms[best] > 0 and ms["torch"] >= 1.10 * ms[best]:
                report["ssim"] = best
                return methods[best]
    except (OSError, RuntimeError, ValueError) as exc:
        report["ssim_probe_error"] = str(exc)[:400]
    return objective


def fingerprint():
    return {
        "version": 2,
        "kernel_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(),
        "conv_sha256": hashlib.sha256(
            Path(gpu_train_conv.__file__).read_bytes()
        ).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
    }


def select_losses(profile, coarse):
    fallback = (
        masked_ssim_reference if profile.get("objective") == "centered" else masked_ssim
    )
    shapes = {}
    for key, name in profile.get("methods", {}).items():
        size, half = key.split(":")
        if bool(int(half)) == coarse:
            shapes[int(size)] = METHODS[name]
    return fallback, shapes


def verified_profile(path):
    if not path:
        return {}
    try:
        report = json.loads(Path(path).read_text())
        identity = fingerprint()
        if any(report.get(k) != v for k, v in identity.items()):
            raise ValueError("different device, kernels or framework")
        expected = {f"{mode}-half{half}" for mode in MODES for half in (0, 1)}

        def checked(items):
            return expected.issubset(items) and all(
                items[k]["passed"] for k in expected
            )

        centered = report.get("objective") == "centered" and all(
            checked(report.get(k, {}))
            for k in ("reference_vs_cpu", "reference_finite_difference")
        )
        objective_ok = centered or report.get("objective") == "legacy"
        safe = {
            method
            for method, checks in report.get("checks", {}).items()
            if method in METHODS and objective_ok and checked(checks)
        }
        methods = {
            k: v["method"]
            for k, v in report.get("shapes", {}).items()
            if report.get("enabled")
            and v.get("enabled")
            and v.get("method") in safe
            and v["passed"]["passed"]
            and v["speedup"] >= 1.10
        }
        if "fused" in methods.values():
            try:
                kernels(torch.device("cuda", torch.cuda.current_device()))
            except (OSError, RuntimeError) as exc:
                print(f"CUDA kernel unavailable in this process: {exc}", flush=True)
                methods = {k: v for k, v in methods.items() if v != "fused"}
        cache = sorted(
            int(k)
            for k, v in report.get("cache", {}).items()
            if v["enabled"]
            and v["exact"]
            and v["timing_ms"]["host"] > v["timing_ms"]["resident"] * 1.10
        )
        return (
            {
                "version": 2,
                "objective": "centered" if centered else "legacy",
                "kernel_sha256": identity["kernel_sha256"],
                "ssim_shapes": sorted(methods),
                "methods": methods,
                "cache_sizes": cache,
            }
            if centered or methods or cache
            else {}
        )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        print(f"Using standard GPU training; profile unavailable: {exc}", flush=True)
        return {}


class GPUFirstTargets(Targets):
    """Keep as many decoded uint8 targets on GPU as fit after reserving space for splat growth."""

    def __init__(self, data, views, size, digest, cap):
        super().__init__(data, views, size, digest, accelerate=True)
        self.fast = None
        self.slot_for = []
        self.pending = {}
        self.slots = []
        if self.storage.is_cuda:
            return
        _, height, width, _ = self.storage.shape
        pixels = height * width * 4
        free, total = torch.cuda.mem_get_info()
        # Adam/gradients, densification's temporary old+new tensors, tiled rasterizer and SSIM.
        reserve = max(
            int(total * 0.32), int(cap * 1900 + 2.0 * 1024**3 + height * width * 256)
        )
        count = max(0, min(len(views), (free - reserve) // pixels))
        if count:
            try:
                candidate = torch.empty(
                    (count, height, width, 4), device="cuda", dtype=torch.uint8
                )
            except torch.cuda.OutOfMemoryError:
                count = 0
                torch.cuda.empty_cache()
            if count:
                if count == len(views):
                    candidate.copy_(self.storage)
                    self.storage = candidate
                    print(
                        f"GPU target cache holds all {len(views)} views ({count * pixels / 2**30:.2f} GiB)",
                        flush=True,
                    )
                    return
                index = (
                    torch.linspace(0, len(views) - 1, steps=count, dtype=torch.float64)
                    .round()
                    .long()
                )
                self.slot_for = [-1] * len(views)
                for at, i in enumerate(index.tolist()):
                    self.slot_for[i] = at
                step = max(1, (24 << 20) // pixels)
                for start in range(0, count, step):
                    candidate[start : start + step].copy_(
                        self.storage[index[start : start + step]]
                    )
                self.fast = candidate
        # Two staging buffers allow an upcoming view's copy to overlap ongoing GPU computation.
        self.copy_stream = torch.cuda.Stream()
        try:
            for i in range(2):
                self.slots.append(
                    {
                        "host": torch.empty(
                            (height, width, 4), dtype=torch.uint8, pin_memory=True
                        ),
                        "gpu": torch.empty(
                            (height, width, 4), device="cuda", dtype=torch.uint8
                        ),
                        "copy_done": torch.cuda.Event(),
                        "consumed": torch.cuda.Event(),
                        "active": False,
                        "ever": False,
                    }
                )
        except (RuntimeError, MemoryError):
            self.slots = []
        print(
            f"GPU target cache holds {count}/{len(views)} views; {len(self.slots)} async staging buffers",
            flush=True,
        )

    def resident(self, i):
        return self.fast is not None and self.slot_for[i] >= 0

    def prefetch(self, view):
        i = view.index
        if self.storage.is_cuda or self.resident(i) or i in self.pending:
            return
        for slot in self.slots:
            if slot["active"] or (slot["ever"] and not slot["copy_done"].query()):
                continue
            slot["host"].copy_(self.storage[i])
            slot["active"] = True
            self.pending[i] = slot
            with torch.cuda.stream(self.copy_stream):
                if slot["ever"]:
                    self.copy_stream.wait_event(slot["consumed"])
                slot["gpu"].copy_(slot["host"], non_blocking=True)
                slot["copy_done"].record(self.copy_stream)
            return

    def get(self, view):
        i = view.index
        slot = self.pending.pop(i, None)
        if slot:
            torch.cuda.current_stream().wait_event(slot["copy_done"])
            rgba = slot["gpu"].float().div_(255)
            slot["consumed"].record()
            slot["ever"] = True
            slot["active"] = False
        elif self.resident(i):
            rgba = self.fast[self.slot_for[i]].float().div_(255)
        else:
            return super().get(view)
        return rgba[None, ..., :3], rgba[None, ..., 3:4]
