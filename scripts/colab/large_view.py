"""Build a private, ranged WebGL viewer for world-aligned X4 reconstruction blocks."""

import argparse
import contextlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
PACK = "scene-data.zip"
SHELL = "viewer.html"


def camera_shots(work, block):
    import numpy as np
    import pycolmap

    sparse = work / block["path"] / "sparse"
    if not (sparse / "images.bin").is_file():
        sparse /= "0"
    rec = pycolmap.Reconstruction(str(sparse))
    core = set(map(int, block["core_indices"]))
    eligible = [
        im
        for im in rec.images.values()
        if im.has_pose and int(Path(im.name).stem.rsplit("_", 1)[-1]) in core
    ]
    directions = sorted({Path(im.name).parent.as_posix() for im in eligible})
    preferred = next(
        (name for name in ["a_mid", "b_mid", *directions] if name in directions), None
    )
    source = [im for im in eligible if Path(im.name).parent.as_posix() == preferred]
    source.sort(key=lambda im: im.name)
    track = []
    sim = block["world_from_block"]
    rot, shift = np.array(sim["rotation"]), np.array(sim["translation"])
    times = block["timestamps"]
    for im in source:
        idx = int(Path(im.name).stem.rsplit("_", 1)[-1])
        if idx not in core:
            continue
        orientation = im.cam_from_world().rotation.matrix()
        track.append(
            {
                "t": float(times[str(idx)]),
                "p": (sim["scale"] * (rot @ im.projection_center()) + shift).tolist(),
                "up": (rot @ -orientation[1]).tolist(),
                "dir": (rot @ orientation[2]).tolist(),
            }
        )
    if not track:
        raise ValueError(f"No registered core forward camera in block {block['id']}")
    track.sort(key=lambda shot: shot["t"])
    # Keep at least one waypoint every ~5 s, including both ends.
    chosen = [track[0]]
    for shot in track[1:-1]:
        if shot["t"] - chosen[-1]["t"] >= 5:
            chosen.append(shot)
    if len(track) > 1:
        chosen.append(track[-1])
    return chosen


def zip_record(archive, name, path):
    archive.write(path, name, compress_type=zipfile.ZIP_STORED)
    info = archive.getinfo(name)
    # ZIP64 can add variable-length extra fields to the local header.
    # The same handle sees its staged bytes even on Drive-backed filesystems.
    stream = archive.fp
    end = stream.tell()
    stream.seek(info.header_offset + 26)
    filename, extra = struct.unpack("<HH", stream.read(4))
    stream.seek(end)
    return {
        "type": path.suffix[1:],
        "offset": info.header_offset + 30 + filename + extra,
        "bytes": info.file_size,
    }


def cached_models(ply, cache, lod):
    import numpy as np
    from plyfile import PlyData, PlyElement

    mode = "rad" if lod else "blocks"
    stat = ply.stat()
    marker = cache / "artifacts.json"
    signature = [str(ply.resolve()), stat.st_size, stat.st_mtime_ns, mode, 1]
    if marker.is_file():
        old = json.loads(marker.read_text())
        paths = [cache / name for name in old["files"]]
        if old["signature"] == signature and all(
            p.is_file() and p.stat().st_size for p in paths
        ):
            return paths
    cache.mkdir(parents=True, exist_ok=True)
    original = PlyData.read(ply)["vertex"].data
    if not len(original):
        raise ValueError(f"Empty block: {ply}")
    files = []
    if lod:
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            source = Path(tmp) / "model.ply"
            source.symlink_to(ply.resolve())
            subprocess.run([lod, "--quick", str(source)], check=True)
            candidate = source.with_name("model-lod.rad")
            if candidate.is_file() and candidate.stat().st_size > 16:
                destination = cache / "full.rad"
                candidate.replace(destination)
                files = [destination]
    if not files:
        import sys

        sys.path.insert(0, str(HERE.parent))
        from export_scene import export_spz

        # SPZ v3 positions are 24-bit fixed point with 12 fractional bits.
        safe_range = all(
            np.max(np.abs(original[axis])) < 2047.99 for axis in ("x", "y", "z")
        )
        model = ply
        if safe_range:
            try:
                destination = cache / "full.spz"
                export_spz(ply, destination, len(original))
                model = destination
            except (ImportError, RuntimeError, OSError):
                pass
        files = [model]
        if len(original) > 20000:
            n = min(20000, max(4000, len(original) // 16))
            # A stratified preview holds distant scenery while nearby blocks stream.
            take = np.random.default_rng(12390).permutation(len(original))[:n]
            coarse = np.array(original[np.sort(take)])
            for axis in range(3):
                coarse[f"scale_{axis}"] += min(0.75, 0.40 * np.log(len(original) / n))
            coarse_ply = cache / "coarse.ply"
            PlyData([PlyElement.describe(coarse, "vertex")], byte_order="<").write(
                coarse_ply
            )
            coarse_model = coarse_ply
            if model.suffix == ".spz":
                try:
                    coarse_model = cache / "coarse.spz"
                    export_spz(coarse_ply, coarse_model, n)
                except (ImportError, RuntimeError, OSError):
                    coarse_model = coarse_ply
            files.append(coarse_model)
    # External original PLYs are valid cache entries too.
    marker.write_text(
        json.dumps(
            {
                "signature": signature,
                "files": [os.path.relpath(p, cache) for p in files],
            }
        )
    )
    return files


def build(work, merged, out, template=None, lod_tool=None, stream_cache=False):
    import numpy as np

    template = template or HERE / "large_view_template.html"
    shell = Path(template).read_text()
    if shell.count("__LARGE_SCENE_JSON__") != 1:
        raise ValueError("Incomplete compiled viewer template")
    out.mkdir(parents=True, exist_ok=True)
    prep = json.loads((work / "large_preparation.json").read_text())
    manifest = json.loads((merged / "manifest.json").read_text())
    prep_blocks = {str(b["id"]): b for b in prep["blocks"]}
    cache = work / "large_view_cache"
    cache.mkdir(exist_ok=True)
    lod = shutil.which(lod_tool or "build-lod") if lod_tool != "off" else None
    if not lod and lod_tool is None and Path("/content").is_dir():
        binary = Path("/content/splat-view-tools/build-lod")
        if not binary.is_file():
            try:
                subprocess.run(
                    ["bash", HERE / "large_view_lod.sh", binary],
                    check=True,
                    timeout=420,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Using the two-level block stream: {exc}", flush=True)
        if os.access(binary, os.X_OK):
            lod = str(binary)
    pack_id = uuid.uuid4().hex
    source = Path(str(prep.get("source_name") or prep.get("source") or "X4")).stem
    scene = {"id": pack_id, "title": source, "components": []}
    staging = out / (PACK + ".partial")
    with zipfile.ZipFile(staging, "w", allowZip64=True) as arc:
        marker = cache / "identity.txt"
        marker.write_text(pack_id)
        scene["identity"] = zip_record(arc, "scene-id.txt", marker)
        for c in manifest["components"]:
            blocks = []
            for record in c["blocks"]:
                block_id = str(record["id"])
                parent = (
                    prep_blocks.get(str(record.get("source_block")))
                    or prep_blocks[block_id]
                )
                ply = merged / record["path"]
                if stream_cache:
                    parent_dir = (
                        cache
                        if shutil.disk_usage(cache).free
                        > 3 * ply.stat().st_size + 64 * 2**20
                        else out.parent
                    )
                    session = tempfile.TemporaryDirectory(
                        prefix=".view-block-", dir=parent_dir
                    )
                else:
                    session = contextlib.nullcontext(cache / str(c["id"]) / block_id)
                with session as transient:
                    block_cache = Path(transient)
                    try:
                        paths = cached_models(ply, block_cache, lod)
                    except (subprocess.CalledProcessError, OSError) as e:
                        if not lod:
                            raise
                        print(
                            f"RAD conversion failed for {block_id}: {e}. Packing the block stream.",
                            flush=True,
                        )
                        paths = cached_models(ply, block_cache, None)
                    b = {
                        "id": block_id,
                        "shots": camera_shots(work, parent),
                        "splats": record["splats"],
                    }
                    for key, path in zip(("main", "coarse"), paths):
                        name = f"components/{c['id']}/{block_id}/{key}{path.suffix}"
                        b[key] = zip_record(arc, name, path)
                blocks.append(b)
                print(
                    f"Viewer block {block_id}: {b['main']['type']} ({b['main']['bytes']:,} bytes)",
                    flush=True,
                )
            if not blocks:
                continue
            travel = [
                np.linalg.norm(np.subtract(b["p"], a["p"])) / max(0.1, b["t"] - a["t"])
                for block in blocks
                for a, b in zip(block["shots"], block["shots"][1:])
            ]
            speed = float(np.median([v for v in travel if v > 1e-5] or [0.2]))
            shots = [s for b in blocks for s in b["shots"]]
            for empty_id in c.get("empty_owned_blocks", []):
                shots.extend(camera_shots(work, prep_blocks[str(empty_id)]))
            shots = sorted(
                {s["t"]: s for s in shots}.values(), key=lambda shot: shot["t"]
            )
            scene["components"].append(
                {
                    "id": c["id"],
                    "speed": max(speed, 0.03),
                    "blocks": blocks,
                    "shots": shots,
                }
            )
        if not scene["components"]:
            raise ValueError("Cannot publish without a trained block")
        metadata = json.dumps(
            scene, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).replace("<", "\\u003c")
        html = shell.replace("__LARGE_SCENE_JSON__", metadata)
        arc.writestr(SHELL, html, compress_type=zipfile.ZIP_DEFLATED)
    staging.replace(out / PACK)
    local = out / (SHELL + ".partial")
    local.write_text(html, encoding="utf-8")
    local.replace(out / SHELL)
    print(
        f"Ready: {out / SHELL}, {out / PACK} ({(out / PACK).stat().st_size:,} bytes)",
        flush=True,
    )


def make_handler(directory, *, files=None, home=SHELL):
    """Serve only allowlisted viewer assets, with a query fallback for Colab proxies."""
    root = Path(directory).resolve()
    if files is None:
        files = {SHELL: "text/html; charset=utf-8", PACK: "application/zip"}
    routes = {"/" + name: name for name in files}
    routes["/"] = home

    class Handler(BaseHTTPRequestHandler):
        def serve(self, head):
            parsed = urlsplit(self.path)
            name = routes.get(parsed.path)
            if name not in files or (root / name).is_symlink() or not (root / name).is_file():
                self.send_error(404)
                return
            with (root / name).open("rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                span = self.headers.get("Range")
                try:
                    query = parse_qs(parsed.query)
                    if "at" in query or "bytes" in query:
                        a, n = int(query["at"][0]), int(query["bytes"][0])
                        if a < 0 or n <= 0 or n > 8 * 1024 * 1024:
                            raise ValueError()
                        span = f"bytes={a}-{a + n - 1}"
                    if span:
                        m = re.fullmatch(r"bytes=(\d+)-(\d*)", span)
                        if not m:
                            raise ValueError()
                        start = int(m[1])
                        end = min(int(m[2]), size - 1) if m[2] else size - 1
                        if not 0 <= start <= end < size:
                            raise ValueError()
                    else:
                        start, end = 0, size - 1
                except (KeyError, IndexError, ValueError):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                self.send_response(206 if span else 200)
                self.send_header("Content-Type", files[name])
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("Accept-Ranges", "bytes")
                if span:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head:
                    stream.seek(start)
                    remaining = end - start + 1
                    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                        while remaining:
                            chunk = stream.read(min(remaining, 1024 * 1024))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)

        def do_GET(self):
            self.serve(False)

        def do_HEAD(self):
            self.serve(True)

        def log_message(self, *args):
            pass

    return Handler


def show(directory, height=720):
    """Display the saved viewer in the current signed-in Colab notebook."""
    from google.colab import output

    root = Path(directory).resolve()
    if not all((root / n).is_file() for n in (SHELL, PACK)):
        raise FileNotFoundError(f"Missing {SHELL} or {PACK} in {root}")
    global _active
    if _active is not None:
        _active.shutdown()
        _active.server_close()
    _active = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(root))
    threading.Thread(target=_active.serve_forever, daemon=True).start()
    return output.serve_kernel_port_as_iframe(
        _active.server_port, path="/viewer.html", height=height, cache_in_notebook=False
    )


_active = None
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest="command")
    b = commands.add_parser("build")
    for n in ("work", "merged", "out"):
        b.add_argument("--" + n, required=True, type=Path)
    b.add_argument("--template", type=Path)
    b.add_argument(
        "--stream-cache",
        action="store_true",
        help="Release each temporary viewer conversion after packing its block.",
    )
    b.add_argument(
        "--lod-tool", help="Spark build-lod path; use off for the block stream"
    )
    serve = commands.add_parser("serve")
    serve.add_argument("directory", type=Path)
    serve.add_argument("--port", type=int, default=8123)
    args = p.parse_args()
    if args.command == "build":
        build(
            args.work,
            args.merged,
            args.out,
            args.template,
            args.lod_tool,
            args.stream_cache,
        )
    else:
        ThreadingHTTPServer(
            ("127.0.0.1", args.port), make_handler(args.directory)
        ).serve_forever()
