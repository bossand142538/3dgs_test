"""Record a reproducible local job and verify its published assets without editing them."""

import argparse
import base64
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "provenance.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def file_record(path):
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def code_state():
    from importlib import metadata

    paths = sorted(
        p
        for p in (ROOT / "scripts").rglob("*")
        if p.suffix in {".py", ".sh", ".swift", ".html"} and "colab" not in p.parts
    )
    paths += [p for p in (ROOT / "web").iterdir() if p.suffix in {".js", ".html", ".css"}]
    paths += [ROOT / "web/public/mark.svg", ROOT / "web/package-lock.json"]
    gs = ROOT / ".tools/gsplat-mlx/scripts/test"
    paths.extend(
        gs / f
        for f in (
            "colmap_360_dataset.py",
            "scanner_points_training_utils.py",
            "train_360_points_multiview_3dgs_mlx.py",
        )
        if (gs / f).exists()
    )
    colmap = Path(
        os.environ.get(
            "SCENE_COLMAP_METAL", ROOT / ".tools/colmap-metal-deps/build/src/colmap/exe/colmap"
        )
    )
    paths.append(ROOT / "scripts/gsplat-mlx-1080p.patch")
    files = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    if colmap.is_file():
        files["colmap-metal"] = digest(colmap)
    # Releases with different SH encoders share the same Python package version.
    try:
        for lib in metadata.files("spz") or ():
            if lib.suffix in {".so", ".pyd", ".dylib"}:
                files[f"encoder/{lib.name}"] = digest(Path(lib.locate()))
    except metadata.PackageNotFoundError:
        pass
    packed = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return dict(baseCommit=commit, sha256=hashlib.sha256(packed).hexdigest(), files=files)


def start_run(job, source):
    """Take the source fingerprint before any frame extraction."""
    from importlib import metadata

    versions = {}
    for name in (
        "mlx",
        "pycolmap",
        "numpy",
        "scipy",
        "opencv-python",
        "opencv-python-headless",
        "spz",
        "spz-python",
        "pillow",
        "plyfile",
        "gsplat-core",
        "onnx",
        "protobuf",
        "transformers",
        "torch",
        "safetensors",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    for name, cmd in [
        ("ffmpeg", ["ffmpeg", "-version"]),
        ("node", ["node", "--version"]),
        ("swift", ["swiftc", "--version"]),
    ]:
        versions[name] = subprocess.check_output(
            cmd, text=True, stderr=subprocess.STDOUT
        ).splitlines()[0]
    return dict(
        version=2,
        started=datetime.now(UTC).isoformat(),
        source=dict(name=source.name, **file_record(source)),
        job=job,
        code=code_state(),
        platform=platform.platform(),
        python=platform.python_version(),
        packages=versions,
    )


def inventory(folder):
    records = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected linked asset {path.name}")
        if path.is_file():
            records[path.relative_to(folder).as_posix()] = file_record(path)
    return records


def validate_scene(scene):
    meta = json.loads((scene / "scene.json").read_text())
    if not meta["automatic"]["renderedViewsOnly"] or len(meta["models"]) != 1:
        raise ValueError("Expected exactly one automatically selected model")
    model = meta["models"][0]
    if (
        meta["defaultModel"] != model["id"]
        or model["id"] != "automatic"
        or not meta["shots"]
        or not model["splats"]
    ):
        raise ValueError("Scene has no selected model, splats or views")
    assets = [
        model["model"],
        model["download"],
        meta["preview"],
        *[shot["image"] for shot in meta["shots"]],
    ]
    if meta["homeView"] not in {shot["name"] for shot in meta["shots"]}:
        raise ValueError("Missing home view")
    for asset in assets:
        path = scene / asset
        if (
            not path.resolve().is_relative_to(scene.resolve())
            or not path.is_file()
            or not path.stat().st_size
        ):
            raise ValueError(f"Missing or invalid asset {asset}")
    if "viewTextures" in meta or "texture-views" in {p.name for p in scene.iterdir()}:
        raise ValueError("Source texture layers cannot be published in automatic jobs")
    if any(
        Path(s["image"]).suffix != ".webp" or not s["image"].startswith("views/")
        for s in meta["shots"]
    ):
        raise ValueError("Expected a model render for each gallery view")
    return meta


def validate_offline(scene, meta, html):
    """A standalone download must contain the selected SPZ and all its thumbnails."""
    marker = '<script type="application/json" id="embedded-scene">'
    payload = json.loads(html.read_text().split(marker, 1)[-1].split("</script>", 1)[0])
    model = meta["models"][0]["model"]
    if (
        payload["scene"]["shots"] != meta["shots"]
        or payload["scene"]["defaultModel"] != "automatic"
        or "viewTextures" in payload["scene"]
        or len(payload["scene"]["models"]) != 1
        or base64.b64decode(payload["model"], validate=True) != (scene / model).read_bytes()
    ):
        raise ValueError("Standalone viewer model differs from the selected scene")
    assets = payload["assets"]
    if set(assets) != {shot["image"] for shot in meta["shots"]}:
        raise ValueError("Unexpected embedded gallery assets")
    for name, uri in assets.items():
        prefix, data = uri.split(",", 1)
        if (
            prefix != "data:image/webp;base64"
            or base64.b64decode(data, validate=True) != (scene / name).read_bytes()
        ):
            raise ValueError("Standalone thumbnail differs from the gallery")


def check_appearance(decoded, original):
    """Bound SH quantization independently of the file digest and PLY order."""
    import numpy as np

    if not original.size:
        return {}
    if decoded.sh.size != original.size:
        raise ValueError("Incorrect number of SPZ colour coefficients")
    saved = decoded.sh.reshape(original.shape)
    squared, outside = 0.0, 0
    for i in range(0, len(original), 32768):
        trained = original[i : i + 32768]
        actual = saved[i : i + 32768]
        # Coordinate reflection also reverses the signed range of some bands.
        # Check the symmetric interior and include saturation in the total RMSE.
        inside = np.abs(trained) <= 127 / 128
        outside += int((~inside).sum())
        error = np.abs(trained - actual)
        if not np.isfinite(error).all() or np.any(inside & (error > 1 / 256 + 1e-7)):
            raise ValueError("SPZ colour precision differs from the 8-bit export")
        squared += float(np.sum(np.square(error), dtype=np.float64))
    return dict(spzSHBits=8, shRMSE=(squared / original.size) ** 0.5, shOutsideRange=outside)


def match_checkpoint(cloud, checkpoint, precise=None):
    """Compare every published parameter against the selected training state."""
    import numpy as np

    n = cloud.count
    checked = 0

    def compare(names, values):
        nonlocal checked
        if values.shape != (n, len(names)):
            raise ValueError("Checkpoint and PLY shapes differ")
        for i, name in enumerate(names):
            if not np.array_equal(cloud[name], values[:, i]):
                raise ValueError(f"PLY differs from selected checkpoint at {name}")
        checked += len(names)

    with np.load(checkpoint, allow_pickle=False) as params:
        compare("xyz", params["means"][0])
        compare(["opacity"], params["opacity_logits"][0].reshape(-1, 1))
        for prefix, key, width in (
            ("scale", "log_scales", 3),
            ("rot", "quats_wxyz", 4),
            ("f_dc", "features_dc", 3),
        ):
            compare([f"{prefix}_{i}" for i in range(width)], params[key][0])
        bands = (int(params["active_sh_degree"]) + 1) ** 2 - 1
        rest = params["features_rest"][0]
        if rest.shape[1] < bands or bands < 0:
            raise ValueError("Invalid active spherical harmonics")
        # PLY groups the non-constant harmonics by colour, then by coefficient.
        for channel in range(3):
            names = [f"f_rest_{channel * bands + i}" for i in range(bands)]
            compare(names, rest[:, :bands, channel])
        appearance = check_appearance(precise, rest[:, :bands]) if precise is not None else {}
    if len(cloud.data.dtype.names) != checked + 3 or any(
        np.any(cloud[key]) for key in ("nx", "ny", "nz")
    ):
        raise ValueError("Unexpected PLY properties")
    return checked, appearance


def validate_geometry(scene, model, checkpoint):
    """Check PLY losslessly and independently re-encode SPZ in temporary storage."""
    import numpy as np
    import spz
    from export_scene import export_spz
    from plyfile import PlyData

    ply = scene / model["download"]
    spz_file = scene / model["model"]
    unpack = spz.UnpackOptions()
    unpack.to_coord = spz.RDF
    packed = spz.load_spz(str(spz_file), unpack)
    cloud = PlyData.read(ply)["vertex"]
    if (
        not cloud.count
        or packed.num_points != cloud.count
        or cloud.count != model["splats"]
        or not np.isfinite(packed.positions).all()
        or not all(np.isfinite(cloud[name]).all() for name in cloud.data.dtype.names)
    ):
        raise ValueError("Invalid Gaussian export")
    if model.get("spzSHBits") not in (None, 8):
        raise ValueError("Unknown SPZ colour precision")
    precise = model.get("spzSHBits") == 8
    fields, appearance = match_checkpoint(cloud, checkpoint, packed if precise else None)
    with TemporaryDirectory() as tmp:
        check = Path(tmp) / "check.spz"
        export_spz(ply, check, cloud.count, precise=precise)
        if digest(spz_file) != digest(check):
            raise ValueError("Compressed scene differs from selected PLY")
    # SPZ rounds to 12 fractional bits. A much larger error indicates
    # coordinate overflow or a convention mismatch, even with a valid file.
    xyz = np.column_stack([cloud[name] for name in "xyz"])
    delta = float(np.abs(packed.positions.reshape(-1, 3) - xyz).max())
    if delta > 1 / 4096:
        raise ValueError("SPZ position exceeds its quantization tolerance")
    return dict(
        points=cloud.count,
        matchedParametersPerPoint=fields,
        spzMatches=True,
        maxPositionError=delta,
        **appearance,
    )


def validate_exports(scene, meta, checkpoint):
    """Check actual decoded media and geometry, not just container sizes."""
    from PIL import Image

    geometry = validate_geometry(scene, meta["models"][0], checkpoint)
    validate_offline(scene, meta, scene / "offline.html")
    paths = [s["image"] for s in meta["shots"]] + ["preview.jpg", "preview-contact.jpg"]
    for path in paths:
        with Image.open(scene / path) as photo:
            photo.load()
    clip = json.loads((scene / "preview-camera.json").read_text())
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,codec_name",
                "-of",
                "json",
                scene / meta["preview"],
            ]
        )
    )["streams"][0]
    if (
        not clip["automatic"]
        or clip["size"] != [stream["width"], stream["height"]]
        or clip["frames"] != int(stream["nb_frames"])
        or clip["frames"] < 6
    ):
        raise ValueError("Incomplete preview or unexpected camera path")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-xerror",
            "-i",
            scene / meta["preview"],
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return dict(**geometry, views=len(meta["shots"]), preview=stream, standaloneMatches=True)


def finish_run(folder, record):
    work = folder / "reconstruction"
    staging = work / "publishing"
    target = folder / "scene"
    if target.exists():
        raise FileExistsError(target)
    source = folder / "source" / record["source"]["name"]
    if digest(source) != record["source"]["sha256"]:
        raise ValueError("The input changed during reconstruction")
    final_code = code_state()
    record["codeStable"] = final_code["sha256"] == record["code"]["sha256"]
    if not record["codeStable"]:
        record["codeAtFinish"] = final_code
    from capture_proof import verify_inputs
    from observation_manifest import verify_job
    from observed_tracks import verify_tracks
    from removal_proof import verify_removal

    record["trainingInputs"] = verify_inputs(work)
    verify_job(work, record["source"]["sha256"])
    record["removal"] = verify_removal(work)
    write_json(work / "removal-proof.json", record["removal"])
    if measured := verify_tracks(work, inspection=work / "observation-proof.html"):
        record["measuredEdges"] = measured
        write_json(work / "occlusion-observations/proof.json", measured)
    meta = validate_scene(staging)
    chosen = json.loads((work / "selection.json").read_text())
    model = chosen["checkpoint"]
    if (
        model not in {"cleanup", "balanced", "repaired"}
        or meta["automatic"]["selectedStage"] != model
    ):
        raise ValueError("Unverified model selection")
    record["exportChecks"] = validate_exports(
        staging, meta, work / model / "trained_model_params.npz"
    )
    scan = json.loads((work / "preview-audit.json").read_text())
    if scan["frames"] != int(record["exportChecks"]["preview"]["nb_frames"]) or (
        scan["engine"] != "unavailable" and scan["inspected"] != scan["frames"]
    ):
        raise ValueError("Incomplete preview person check")
    train = "detail" if (work / "detail").is_dir() else "training"
    from quality_report import quality_report

    (work / "quality-report.md").write_text(quality_report(work, record, meta))
    paths = [
        "quality-report.md",
        "training-inputs.json",
        "display.json",
        "removal-proof.json",
        "repaired/removed-indices.npy",
        "schedule.json",
        "sampling.json",
        "people.json",
        "timings.json",
        "selection.json",
        "colmap-stereo/initialization.json",
        "stereo/metrics.json",
        "stereo-audit/metrics.json",
        f"{train}/split.json",
        f"{train}/quality.json",
        f"{model}/training_summary.json",
        f"{model}/trained_model_params.npz",
        chosen["metrics"] + "/metrics.json",
        "render-audit.json",
        "render-audit.jpg",
        "preview-audit.json",
        "training/split.json",
        "training/quality.json",
        "cleanup/training_summary.json",
        f"{train}/trained_model_params.npz",
    ]
    for name in [
        "registration.json",
        "camera-track.json",
        "silhouette-review.json",
        "loop-closure.json",
        "filtered-features.json",
        "training/trained_model_params.npz",
        "detail-seeds/trained_model_params.npz",
        "repaired/training_summary.json",
        "repaired/trained_model_params.npz",
        "repair-comparison/metrics.json",
        "balanced/training_summary.json",
        "balanced/trained_model_params.npz",
        "cleanup/trained_model_params.npz",
        "comparison/metrics.json",
        "balanced-comparison/metrics.json",
        "captures.json",
        "sfm/calibrated-rig.json",
        "sfm/factory-rig.json",
        "sfm/lens-review.json",
        "sfm/pair-selection.json",
        "sfm/pose-support.json",
        "distant.json",
        "distant-tracks.json",
        "detail-seeds/summary.json",
        "detail-seeds/sky-evidence.npz",
        "observations/summary.json",
        "observations/manifest.json",
        "source-review.html",
        "observation-proof.html",
        "occlusion-observations/views.json",
        "occlusion-observations/tracks.npz",
        "occlusion-observations/applied.npz",
        "occlusion-observations/proof.json",
        "training/training_summary.json",
        "detail/training_summary.json",
    ]:
        if (work / name).exists():
            paths.append(name)
    paths = sorted(set(paths))
    record.update(
        evidence={name: file_record(work / name) for name in paths},
        automatic=meta["automatic"],
        assets=inventory(staging),
        completed=datetime.now(UTC).isoformat(),
    )
    write_json(work / MANIFEST, record)
    staging.rename(target)
    verify(folder)
    return record


def verify(folder, original=None):
    """Verify the entire asset inventory and all recorded evidence by content."""
    folder = folder.resolve()
    work = folder / "reconstruction"
    data = json.loads((work / MANIFEST).read_text())
    name = data["source"]["name"]
    if Path(name).name != name:
        raise ValueError("Unexpected source path")
    for path in [folder / "source" / name] + ([original] if original is not None else []):
        if digest(path) != data["source"]["sha256"]:
            raise ValueError(f"Source differs from the worker input: {path.name}")
    if not data["assets"] or not data["evidence"]:
        raise ValueError("Missing asset or evidence records")
    if inventory(folder / "scene") != data["assets"]:
        raise ValueError("Published scene differs from the worker's output")
    meta = validate_scene(folder / "scene")
    for path, expected in data["evidence"].items():
        f = work / path
        if not f.resolve().is_relative_to(work) or f.is_symlink() or file_record(f) != expected:
            raise ValueError(f"Changed job evidence: {path}")
    if "display.json" in data["evidence"] or meta.get("automatic", {}).get("display"):
        from display_sampling import verify_report

        film = json.loads((folder / "scene/preview-camera.json").read_text())
        settings = meta["automatic"]["display"]
        if "display.json" not in data["evidence"] or film.get("display") != settings:
            raise ValueError("Different display filter in the preview and viewer")
        split = "detail/split.json" if "detail/split.json" in data["evidence"] else "training/split.json"
        verify_report(work, json.loads((work / split).read_text()), settings)
    if "trainingInputs" in data or "training-inputs.json" in data["evidence"]:
        from capture_proof import verify_inputs

        if data.get("trainingInputs") != verify_inputs(work):
            raise ValueError("Unverified training inputs")
    if "measuredEdges" in data or "occlusion-observations/proof.json" in data["evidence"]:
        from observed_tracks import verify_tracks

        result = verify_tracks(work)
        if data.get("measuredEdges") != result or json.loads(
            (work / "occlusion-observations/proof.json").read_text()
        ) != result:
            raise ValueError("Unverified observations at mask boundaries")
    if "removal" in data or "removal-proof.json" in data["evidence"]:
        from removal_proof import verify_removal

        result = verify_removal(work)
        if data.get("removal") != result or json.loads((work / "removal-proof.json").read_text()) != result:
            raise ValueError("Unverified removal checkpoint")
    if "observations/manifest.json" in data["evidence"]:
        from observation_manifest import verify_job

        verify_job(work, data["source"]["sha256"])
    return dict(
        source=name,
        assets=len(data["assets"]),
        evidenceFiles=len(data["evidence"]),
        codeStable=data["codeStable"],
        exportChecks=data["exportChecks"],
        sourceSHA256=data["source"]["sha256"],
        codeSHA256=data["code"]["sha256"],
        removal=data.get("removal"),
        trainingInputs=data.get("trainingInputs"),
        measuredEdges=data.get("measuredEdges"),
        matchesCurrentCode=code_state()["sha256"] == data["code"]["sha256"],
        verified=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--original", type=Path)
    opts = parser.parse_args()
    try:
        print(json.dumps(verify(opts.folder, opts.original), indent=2))
    except (ValueError, OSError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
