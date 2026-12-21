"""Display the saved viewer from the Drive job directory."""

from pathlib import Path


def show(output):
    from large_view import show as display_viewer

    output = Path(output)
    gpu_run = output / "GPU-first"
    if (gpu_run / "viewer/viewer.html").is_file() or (
        gpu_run / "viewer-first-block/viewer.html"
    ).is_file():
        output = gpu_run
    final = output / "viewer"
    if all((final / name).is_file() for name in ["scene-data.zip", "viewer.html"]):
        return display_viewer(final)
    print("ตัวอย่างช่วงแรกที่ฝึกเสร็จแล้ว แผนที่เต็มจะปรากฏเมื่อประมวลผลครบ")
    return display_viewer(output / "viewer-first-block")
