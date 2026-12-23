"""Package the CUDA worker and the existing offline viewer for a Colab notebook."""

import argparse
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SHARED = [
    "export_scene", "processing_summary", "pipeline_state", "room_pipeline", "room_depth", "video_sampling",
    "x4/calibration", "x4/rig_pairs", "x4/prepare_sfm", "x4/set_rig", "x4/project_views",
    "x4/lens_projection", "x4/active_region", "x4/raster_tiles", "x4/stereo_seeds", "x4/train_x4",
    "x4/stereo_gpu", "x4/stereo_cuda", "x4/stereo_probe",
]


def build_viewer_template(destination):
    with tempfile.TemporaryDirectory() as temp:
        stub = Path(temp)
        (stub / "scene.json").write_text('{"shots":[],"models":[{"id":"template","model":"stub.ply"}]}')
        (stub / "stub.ply").write_bytes(b"")
        js = """
          import { offlineViewer } from './offline.js';
          import {writeFile} from 'node:fs/promises';
          const html = await offlineViewer(process.argv[1], 'template');
          const pattern = /(<script type="application\\/json" id="embedded-scene">)[^<]*(<\\/script>)/;
          if (!pattern.test(html)) throw Error('Missing viewer payload');
          await writeFile(process.argv[2], html.replace(pattern,'$1__COLAB_SCENE_JSON__$2'));
        """
        subprocess.run(["node", "--input-type=module", "-e", js, temp, str(destination)],
                       cwd=ROOT / "web", check=True)


def build(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    scripts = ROOT / "scripts"
    worker = scripts / "colab"
    files = [scripts / (name + ".py") for name in SHARED]
    files += sorted(worker.glob("prepare*.py")) + sorted(worker.glob("train*.py"))
    files += [worker / name for name in ("setup.sh", "publish.py", "run_job.py", "finish_detail.py")]
    files += sorted(worker.glob("setup*.py"))
    with tempfile.TemporaryDirectory() as temp:
        template = Path(temp) / "viewer.html"
        build_viewer_template(template)
        with zipfile.ZipFile(destination.with_suffix(".part"), "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT))
            archive.write(template, "scripts/colab/viewer-template.html")
    destination.with_suffix(".part").replace(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
