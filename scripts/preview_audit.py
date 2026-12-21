"""Read back the encoded movie and check every frame for residual people."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from person_detector import detections, detector, regions, tiles


def samples(frame, scan_tiles):
    """Letterbox a complete frame, plus detail tiles at a regular cadence."""
    h, w = frame.shape[:2]
    side = max(h, w)
    thumb = cv2.resize(
        frame,
        (max(1, round(640 * w / side)), max(1, round(640 * h / side))),
        interpolation=cv2.INTER_AREA,
    )
    whole = np.full((1, 640, 640, 3), 114, dtype=np.uint8)
    whole[0, : thumb.shape[0], : thumb.shape[1]] = thumb[:, :, ::-1]
    layout = [(0, 0, side)]
    if not scan_tiles:
        return whole, layout
    extra = regions(w, h, False)
    return np.concatenate([whole, tiles(frame, extra)]), layout + extra


def inspect(clip, expected, directory, run, *, interval=4):
    """Keep memory bounded across long recordings. Never change the movie."""
    reader = cv2.VideoCapture(str(clip))
    if not reader.isOpened() or expected < 1:
        raise ValueError("Cannot open preview for inspection")
    rate = reader.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Missing output frame rate")
    checked = tiled = 0
    flagged = []
    paths = []
    try:
        while checked < expected:
            group = []
            for index in range(checked, min(expected, checked + interval)):
                ok, frame = reader.read()
                if not ok:
                    raise ValueError("Premature end of encoded preview")
                thorough = index % interval == 0 or index == expected - 1
                batch, layout = samples(frame, thorough)
                tiled += int(thorough)
                group.append((index, frame, batch, layout))
            result = run(np.concatenate([item[2] for item in group]))
            offset = 0
            for index, frame, batch, layout in group:
                boxes = detections(result[offset : offset + len(batch)], layout, threshold=0.55)
                offset += len(batch)
                if boxes:
                    flagged.append(dict(frame=index + 1, seconds=round(index / rate, 4), boxes=boxes))
                    path = directory / f"{index:06d}.png"
                    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError("Could not stage a verification frame")
                    paths.append(path)
                checked += 1
        if reader.grab():
            raise ValueError("Unexpected frames after encoded preview")
    finally:
        reader.release()
    if paths:
        executable = directory / "verify-pose"
        subprocess.run(
            ["swiftc", "-O", Path(__file__).with_name("audit_people.swift"), "-o", executable],
            check=True,
        )
        for begin in range(0, len(paths), 24):
            chunk = paths[begin : begin + 24]
            lines = subprocess.check_output([executable, *chunk], text=True).splitlines()
            for name, line in zip(flagged[begin : begin + 24], lines, strict=True):
                name["vision"] = json.loads(line)
    return dict(
        frames=expected,
        inspected=checked,
        tiled=tiled,
        interval=interval,
        flagged=len(flagged),
        withBody=sum(r["vision"]["bodies"] > 0 for r in flagged),
        observations=flagged,
    )


def audit_preview(work):
    staging = work / "publishing"
    clip = staging / "preview.mp4"
    total = json.loads((staging / "preview-camera.json").read_text())["frames"]
    evidence = json.loads((work / "distant.json").read_text())
    if evidence["engine"] == "unavailable":
        report = dict(
            engine="unavailable", frames=total, inspected=0, reason="Secondary detector unavailable"
        )
    else:
        cv2.setNumThreads(1)
        run, engine = detector()
        with TemporaryDirectory(dir=work, prefix="check-movie-") as folder:
            report = inspect(clip, total, Path(folder), run)
        report.update(
            engine=engine,
            modelSHA256=evidence["modelSHA256"],
            rule="Full frames plus periodic tiles, YOLOX person score above 0.55. Vision pose and human rectangle checked on flagged frames. May miss people or flag non-human objects.",
        )
    (work / "preview-audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "observations"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    audit_preview(parser.parse_args().work)
