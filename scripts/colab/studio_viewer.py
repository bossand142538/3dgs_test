"""Open one saved Studio run privately in a Colab output cell, without loading torch."""

import json
import os
import re
import threading
from functools import lru_cache
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from large_view import make_handler

SECTION = re.compile(r"[0-9]{3,6}(?:[-_][a-zA-Z0-9]+)*")
TEMPLATE = Path(__file__).with_name("viewer-template.html")
_FILES = {
    "viewer.html": "application/octet-stream",
    "viewer-stream.html": "application/octet-stream",
    "scene.spz": "application/octet-stream",
    "scene.ply": "application/octet-stream",
}
_active = None


def stop():
    """Retire the previous private server before opening a different run."""
    global _active
    if _active is not None:
        _active.shutdown()
        _active.server_close()
        _active = None


def route_sections(output, *, first_only=False):
    """Inspect only the chosen route. One directory listing per section, no model reads."""
    parent = Path(output) / "sections"
    if parent.is_symlink() or not parent.is_dir():
        return {}
    sections = {}
    with os.scandir(parent) as paths:
        for entry in paths:
            if not SECTION.fullmatch(entry.name):
                continue
            if not entry.is_dir(follow_symlinks=False):
                continue
            try:
                with os.scandir(entry.path) as children:
                    names = {
                        f.name for f in children if f.is_file(follow_symlinks=False)
                    }
            except FileNotFoundError:
                continue
            if {"viewer.html", "quality.json", "scene.ply", "verified.json"} <= names:
                sections[entry.name] = (
                    "viewer-stream.html"
                    if "viewer-stream.html" in names
                    else "viewer.html"
                )
                if first_only:
                    break
    return dict(sorted(sections.items()))


def _metadata(path):
    """Only parse JSON preceding the model. No code from a Drive file is executed."""
    if path.is_symlink():
        raise ValueError("Invalid scene path")
    with path.open("rb") as f:
        head = f.read(2 * 1024 * 1024)
    text = head.split(b'id="embedded-scene">', 1)[1].decode("utf-8", errors="ignore")
    decoder = json.JSONDecoder()
    fields = {}
    # Both stream and older offline exports lead with the same two fields.
    for name in ("scene", "assets"):
        prefix = re.match(r'[,{]\s*"' + name + r'"\s*:\s*', text.lstrip())
        if not prefix:
            raise ValueError("Unknown Studio scene metadata")
        fields[name], end = decoder.raw_decode(text.lstrip(), prefix.end())
        text = text.lstrip()[end:]
    if not all(
        re.fullmatch(r"data:image/webp;base64,[a-zA-Z0-9/+]+={0,2}", uri)
        for uri in fields["assets"].values()
    ):
        raise ValueError("Expected embedded WebP previews")
    return fields


def _trusted_view(path, template):
    payload = _metadata(path)
    scene = payload["scene"]
    (model,) = scene["models"]
    if model["model"] not in ("scene.ply", "scene.spz"):
        raise ValueError("Invalid model")
    model.pop("glb", None)
    model.pop("download", None)
    scene.pop("viewTextures", None)
    file = path.with_name(model["model"])
    if file.name == "scene.spz" and not file.exists():
        model["model"] = "scene.ply"
        model.pop("rotation", None)
        model.pop("spzWorldScale", None)
        file = path.with_name("scene.ply")
    if file.is_symlink() or not file.is_file():
        raise ValueError("Missing model")
    payload["stream"] = {"bytes": file.stat().st_size}
    verified = path.with_name("verified.json")
    if verified.is_file() and not verified.is_symlink():
        final = json.loads(verified.read_text()).get("processing")
        if isinstance(final, dict):
            scene["processing"] = final
    elif "elapsedSeconds" not in scene.get("processing", {}):
        # Older single-scene jobs saved their clocks alongside the viewer.
        prep = path.with_name("preparation.json")
        if prep.is_file() and not prep.is_symlink():
            from processing_summary import colab_processing, read_record

            def read(name):
                record = path.with_name(name + ".json")
                return {} if record.is_symlink() else read_record(record)

            timing = read("timing") or read("status")
            launch = read("launcher")
            if launch:
                timing.setdefault("elapsed_seconds", launch.get("processing_seconds"))
                timing["input_seconds"] = launch.get("input_seconds")
                timing["setup_seconds"] = launch.get("setup_seconds")
            scene["processing"] = colab_processing(
                read("preparation"), read("quality"), timing
            )
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return template.replace(b"__COLAB_SCENE_JSON__", raw.encode())


def _trusted_report(root, sections):
    from route_index import write_route

    path = root / "report.json"
    if path.is_symlink():
        raise ValueError("Invalid route report")
    report = json.loads(path.read_text())
    if {row["id"] for row in report["sections"]} != set(sections):
        raise ValueError("Unexpected section list")
    report.pop("drive_url", None)
    # Regenerate from data using the notebook's template, never the saved HTML.
    with TemporaryDirectory() as temp:
        html = write_route(Path(temp), report).read_bytes()
    return html.replace(b'/viewer.html"', b'/viewer-stream.html"')


def _navigation(choices, count):
    options = "".join(f'<option value="{url}">{text}</option>' for url, text in choices)
    return f"""<!doctype html><html lang="th"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Splat Studio · X4</title><link rel="icon" href="data:,">
    <style>body{{margin:0;background:#13171e;color:white;font:14px system-ui,sans-serif}}
    label{{height:54px;display:flex;gap:12px;justify-content:center;align-items:center}}
    select{{font:inherit;background:#173733;color:#a4f5e0;padding:6px 12px;border:1px solid #51bda3;border-radius:9px}}
    iframe{{width:100%;height:calc(100vh - 54px);display:block;border:0}}</style>
    <label>เลือกดู {count} ช่วง
    <select onchange="document.querySelector('iframe').src=this.value">{options}</select></label>
    <iframe title="สำรวจเส้นทาง X4" src="{choices[0][0]}"></iframe></html>""".encode()


def _handler(root, sections, template):
    """Only notebook-supplied HTML can be served as a document."""
    files, pages, choices = {}, {}, []
    if sections is not None:
        for i, (key, home) in enumerate(sections.items(), 1):
            if not SECTION.fullmatch(key) or home not in (
                "viewer.html",
                "viewer-stream.html",
            ):
                raise ValueError("Invalid route section")
            prefix = f"sections/{key}/"
            files.update({prefix + name: mime for name, mime in _FILES.items()})
            url = prefix + "viewer-stream.html"
            pages["/" + url] = root / prefix / home
            choices.append((url, f"ช่วง {i:02} · {key}"))
            detail = root / prefix / "detail"
            if (not detail.is_symlink() and (detail / "verified.json").is_file()
                    and (detail / "viewer-stream.html").is_file() and (detail / "scene.spz").is_file()):
                other = prefix + "detail/"
                files[other + "scene.spz"] = _FILES["scene.spz"]
                page = other + "viewer-stream.html"
                pages["/" + page] = root / page
                choices.append((page, f"ช่วง {i:02} · รุ่นละเอียดเดิม"))
        if not choices:
            raise FileNotFoundError("ยังไม่มีช่วงที่ตรวจสอบเสร็จ")
        if (root / "report.json").is_file() and not (root / "report.json").is_symlink():
            choices.append(("index.html", "รายงานทุกช่วง"))
            files["preview.mp4"] = "video/mp4"
            if len(sections) > 1 and (root / "geometry").is_dir():
                choices.append(("walk.html", "เดินตลอดเส้นทาง"))
        shell = _navigation(choices, len(sections))
    else:
        files = _FILES
        path = root / "viewer-stream.html"
        if not path.is_file() or path.is_symlink():
            path = root / "viewer.html"
        pages["/"] = pages["/viewer-stream.html"] = path

    @lru_cache(maxsize=2)
    def render(path):
        if path == "/walk.html":
            from route_walk import inputs, viewer

            return viewer(inputs(root), TEMPLATE)
        if path in pages:
            return _trusted_view(pages[path], template)
        if path == "/":
            return shell
        return _trusted_report(root, sections)

    class Handler(make_handler(root, files=files)):
        def serve(self, head):
            path = urlsplit(self.path).path
            if path in pages:
                file = pages[path]
            elif path == "/" or (path in ("/index.html", "/walk.html") and "preview.mp4" in files):
                file = None
            elif path[1:] in files:
                file = root / path[1:]
            else:
                self.send_error(404)
                return
            if file and not file.resolve().is_relative_to(root):
                self.send_error(404)
                return
            if file and path not in pages:
                return super().serve(head)
            try:
                html = render(path)
            except (
                ValueError,
                IndexError,
                KeyError,
                TypeError,
                AttributeError,
                OSError,
            ):
                self.send_error(422, "Invalid Studio scene")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if not head:
                self.wfile.write(html)

    return Handler


def start(output, *, sections=None):
    """Return a private loopback server scoped to the selected run."""
    global _active
    root = Path(output).resolve()
    if sections is None and not (root / "viewer.html").is_file():
        raise FileNotFoundError(f"Missing viewer.html in {root}")
    if TEMPLATE.is_file():
        handler = _handler(root, sections, TEMPLATE.read_bytes())
    else:
        if sections is not None:
            raise FileNotFoundError("Missing bundled Studio viewer")
        # Without the trusted template, only serve inert file downloads.
        home = (
            "viewer-stream.html"
            if (root / "viewer-stream.html").is_file()
            else "viewer.html"
        )
        handler = make_handler(root, files=_FILES, home=home)
    stop()
    _active = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=_active.serve_forever, daemon=True).start()
    return _active


def show(output, height=680, *, sections=None):
    """Use Colab's authenticated proxy. Do not persist model data in the notebook."""
    from google.colab import output as colab_output

    if not TEMPLATE.is_file():
        raise FileNotFoundError("Missing bundled Studio viewer")
    server = start(output, sections=sections)
    try:
        return colab_output.serve_kernel_port_as_iframe(
            server.server_port, path="/", height=height, cache_in_notebook=False
        )
    except Exception:
        stop()
        raise
