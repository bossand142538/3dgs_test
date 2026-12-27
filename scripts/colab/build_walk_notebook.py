"""Make a CPU-only, private Colab viewer for previously assembled routes."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
from build_bundle import build_viewer_template
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

SETUP = '''#@title 1 · เชื่อมต่อ Drive และตรวจโมเดล (CPU)
from google.colab import drive
from pathlib import Path
import base64, hashlib, io, json, sys, tempfile, zipfile

payload = base64.b64decode("""__DATA__""")
if hashlib.sha256(payload).hexdigest() != "__HASH__":
    raise ValueError("แพ็กเกจไม่สมบูรณ์")
app = Path(tempfile.mkdtemp(prefix="route-walk-"))
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    z.extractall(app)
sys.path.insert(0, str(app))
for name in ("route_walk", "large_job", "large_job_resources", "large_view"):
    sys.modules.pop(name, None)
from route_walk import viewer
from large_job import digest
from large_view import make_handler
drive.mount("/content/drive")
library = Path("/content/drive/MyDrive/3dgs_insta360/02 Output")
walks = {}
for path in sorted(app.glob("*.json")):
    name = path.stem
    meta = json.loads(path.read_text())
    root = library / name
    report = json.loads((root / "report.json").read_text())
    assert report["source"]["source_sha256"] == meta["sourceHash"]
    files = {}
    for b,rec in zip(meta["parts"],report["sections"],strict=True):
        assert b["id"] == rec["id"] and rec["gaussians"] == b["splats"]
        rel = "sections/" + b["id"] + "/" + b["model"]
        model = root / rel
        assert model.resolve().is_relative_to(root.resolve())
        assert model.stat().st_size == b["bytes"]
        assert digest(model) == b["sha256"] == rec["files"][b["model"]]["sha256"], rel
        files[rel] = "application/octet-stream"
    walks[name] = (root, files, viewer(meta))
    print(name,len(files),"ช่วง",len(meta["track"]),"ตำแหน่งกล้อง",len(meta["seams"]),"รอยต่อ ✓")
print("พร้อมเดิน")
'''
SHOW = '''#@title 2 · เปิดตัวดูเมื่อต้องการเดิน
route = "__FIRST__" #@param __OPTIONS__
from google.colab import output
import threading
from http.server import ThreadingHTTPServer
if globals().get("walk_server"):
    walk_server.shutdown()
    walk_server.server_close()
root, files, html = walks[route]
class Handler(make_handler(root,files=files)):
    def serve(self,head):
        if self.path.split("?")[0] != "/":
            return super().serve(head)
        self.send_response(200)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(html)))
        self.end_headers()
        if not head:
            self.wfile.write(html)
walk_server = ThreadingHTTPServer(("127.0.0.1",0),Handler)
threading.Thread(target=walk_server.serve_forever,daemon=True).start()
output.serve_kernel_port_as_iframe(walk_server.server_port,path="/",height=680,cache_in_notebook=False)
'''


def build(routes, target):
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        template = Path(temp) / "viewer-template.html"
        build_viewer_template(template)
        archive.write(template, template.name)
        for script in ["large_view", "large_job", "large_job_resources", "route_walk"]:
            archive.write(HERE / (script + ".py"), script + ".py")
        for name in routes:
            if not re.fullmatch("[A-Za-z0-9_-]+", name):
                raise ValueError(name)
            archive.write(ROOT / "output/routes" / name / "walk.json", name + ".json")
    raw = buf.getvalue()
    code = SETUP.replace("__DATA__", base64.encodebytes(raw).decode()).replace(
        "__HASH__", hashlib.sha256(raw).hexdigest())
    show = SHOW.replace("__FIRST__", routes[0]).replace("__OPTIONS__", json.dumps(routes))
    doc = {"nbformat":4, "nbformat_minor":0,
           "metadata":{"colab":{"private_outputs":True},"kernelspec":{"name":"python3","display_name":"Python 3"}},
           "cells":[{"cell_type":"markdown","metadata":{},"source":[
               "# Splat Studio · เดินตลอดเส้นทาง\nใช้ CPU กับไฟล์เดิมบน Drive กด ▶ เซลล์แรกเพื่อตรวจไฟล์ แล้วเลือกเส้นทางและกด ▶ เซลล์ที่สอง เปิด WebGL ในเบราว์เซอร์เมื่อพร้อม\n\n"
               "**Free Walk** ใช้ WASD และลากเพื่อมองรอบตัว ปรับความเร็วด้วย − / + ได้ถึง 32× กด Shift ค้างเพื่อเร่งอีก 3 เท่า กด 0 เพื่อกลับไป 1×\n\n"
               "เลือก **Realistic Walk** เพื่อตรวจพื้นและสิ่งกีดขวางโดยประมาณ หรือ **Auto Tour** เพื่อเดินตามกล้อง เมื่อต้องการหยุดให้เลือก Runtime → Disconnect and delete runtime"
           ]}]}
    for src in [code, show]:
        compile(src,"<cell>","exec")
        doc["cells"].append(dict(cell_type="code", execution_count=None, outputs=[],
                                 metadata={"cellView":"form"}, source=src.splitlines(True)))
    target.parent.mkdir(exist_ok=True,parents=True)
    target.write_text(json.dumps(doc, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("routes", nargs="+")
    p.add_argument("--output", type=Path, default=ROOT / "output/colab/Splat Studio - Walk.ipynb")
    args = p.parse_args()
    build(args.routes, args.output)
