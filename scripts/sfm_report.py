"""Build a local HTML report with relative links to the measured preview renders."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from PIL import Image


def matched_timings(data):
    """Keep shared-stage estimates separate from directly measured stage times."""
    timing = {(row["repeat"], row["method"]): row["seconds"] for row in data["runs"]}
    metal = [r["seconds"] for r in data.get("projection", []) if r["backend"] == "metal"]
    for label, trial in zip(data["photos"], data["training"], strict=True):
        repeat = int(label.removeprefix("photos-"))
        for method, row in trial.items():
            if metal:
                row["estimatedPreviewSeconds"] = (
                    data["preparation"]["seconds"]
                    + timing[repeat, method]
                    + median(metal)
                    + sum(row["seconds"].values())
                )
    for method, result in data["median"].items():
        if data["training"]:
            rows = [trial[method] for trial in data["training"]]
            result["trainSeconds"] = median(t["seconds"]["train_x4"] for t in rows)
            if metal:
                result["estimatedPreviewSeconds"] = median(
                    t["estimatedPreviewSeconds"] for t in rows
                )


def report(work):
    data = json.loads((work / "comparison.json").read_text())
    sample = json.loads((work / "sampling.json").read_text())
    methods = list(data["median"])
    photos = []
    frames = {}
    evidence = {}
    for folder in sorted(work.glob("photos-[0-9]*"), key=lambda f: int(f.name.split("-")[1])):
        if not (folder / "images.json").is_file():
            continue
        summary = json.loads((folder / "images.json").read_text())
        if set(summary) != set(methods):
            continue
        current = {}
        fingerprints = {}
        for method in methods:
            training = folder / method / "training"
            quality = json.loads((training / "quality.json").read_text())
            if quality["comparison_panels"] != [
                "reference",
                "before refinement",
                "after refinement",
            ]:
                raise ValueError("Unknown panel layout")
            for row in quality["evaluations"]:
                name = row["name"]
                item = current.setdefault(
                    name,
                    {
                        "direction": row["direction"],
                        "index": row["capture"],
                        "seconds": sample["times"][row["capture"] - 1],
                        "valid": row["valid_pixel_fraction"],
                    },
                )
                if abs(item["valid"] - row["valid_pixel_fraction"]) > 1e-7:
                    raise ValueError(
                        "The methods have different masks for the same evaluation view"
                    )
                image = training / row["comparison"]
                with Image.open(image) as png:
                    if png.size != (2124, 704):
                        raise ValueError("Expected three 704px panels separated by 6px gaps")
                source = training.parent / "colmap/images" / name
                mask = training.parent / "colmap-stereo/masks" / (name + ".png")
                # Check exact reference bytes, not just matching filenames or mask coverage.
                if not source.resolve().is_relative_to(
                    work.resolve()
                ) or not mask.resolve().is_relative_to(work.resolve()):
                    raise ValueError("Holdout input is outside the benchmark")
                exact = sha256(source.read_bytes()).digest() + sha256(mask.read_bytes()).digest()
                if fingerprints.setdefault(name, exact) != exact:
                    raise ValueError(f"Different reference pixels or masks for {name}")
                item[method] = {
                    "url": image.relative_to(work).as_posix(),
                    "psnr": row["final_psnr"],
                    "ssim": row["final_ssim"],
                }
        if not all(set(methods).issubset(item) for item in current.values()):
            raise ValueError("Incomplete render comparisons")
        evidence[folder.name] = sha256(
            b"".join(fingerprints[k] for k in sorted(fingerprints))
        ).hexdigest()
        photos.append(summary)
        frames[folder.name] = list(current.values())
    data["photos"] = frames
    data["training"] = photos
    recovery = work / "recovery-demo/recovery.json"
    if recovery.is_file():
        data["recovery"] = json.loads(recovery.read_text())
    for method in methods:
        if photos:
            for metric in ("psnr", "ssim"):
                data["median"][method][metric] = median(
                    row[method]["metrics"]["final_" + metric] for row in photos
                )
    projector = work / "projection/isolated.json"
    if not projector.exists():
        projector = work / "projection/measurements.json"
    if projector.exists():
        data["projection"] = json.loads(projector.read_text())
    baseline = work / "projection/baseline.json"
    if baseline.exists():
        data["baseline"] = json.loads(baseline.read_text())
    matched_timings(data)
    data["viewers"] = {
        method: f"photos-1/{method}/viewer.html"
        for method in methods
        if (work / f"photos-1/{method}/viewer.html").is_file()
    }
    audit = {
        "source": data["preparation"]["name"],
        "median": data["median"],
        "training": photos,
        "holdoutImageAndMaskSHA256": evidence,
        "projection": data.get("projection"),
        "baseline": data.get("baseline"),
        "recovery": data.get("recovery"),
    }
    colab = work / "a100/benchmark.json"
    if colab.is_file():
        cloud = json.loads(colab.read_text())
        before = cloud["before"]["source_and_settings"]
        after = cloud["corrected"]["source_and_settings"]
        if (
            before != after
            or after["source"] != audit["source"]
            or after["source_sha256"] != cloud["source"]["sha256"]
        ):
            raise ValueError("Different Colab clip or configuration")
        times = json.loads((colab.parent / "preparation.json").read_text())["registered_timestamps"]
        if [times[str(i + 1)] for i in range(len(times))] != sample["times"]:
            raise ValueError("Mac and A100 timestamps differ")
        scored = json.loads((colab.parent / "split.json").read_text())["scored"]
        for folder in frames:
            for method in methods:
                split = work / folder / method / "training/split.json"
                if json.loads(split.read_text())["scored"] != scored:
                    raise ValueError("Mac and A100 validation views differ")
        data["localCloudViewer"] = (colab.parent / "viewer.html").is_file()
        data["colab"] = audit["colab"] = cloud
    (work / "summary.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    template = Path(__file__).with_name("sfm_report.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    output = work / "report.html"
    output.write_text(template.replace("/*DATA*/", payload))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    report(parser.parse_args().work)
