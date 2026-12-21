"""Tiled person detector for small or partly obscured subjects.

Use only the fingerprinted OpenCV Zoo YOLOX-S export. The OpenCV CPU and MLX
implementations share the same input pixels, head decoding and NMS.
"""

import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

NAME = "object_detection_yolox_2022nov.onnx"
WEIGHTS = Path(__file__).resolve().parents[1] / ".tools/vision" / NAME
SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
SOURCES = (
    "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/object_detection_yolox/",
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/",
)


def get_weights():
    def valid(path):
        return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256

    if valid(WEIGHTS):
        return WEIGHTS
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WEIGHTS.parent) as temp:
        candidate = Path(temp) / NAME
        for base in SOURCES:
            # This optional network step sends no paths, frames or user data.
            result = subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--proto",
                    "=https",
                    "--max-time",
                    "55",
                    "--output",
                    candidate,
                    base + NAME,
                ]
            )
            if result.returncode == 0 and valid(candidate):
                candidate.replace(WEIGHTS)
                return WEIGHTS
    raise OSError("Cannot verify the OpenCV Zoo detector weights")


def metal_graph(path):
    """Translate the fixed model to NHWC tensors, retaining FP32 for small boxes."""
    import mlx.core as mx
    import mlx.nn as nn
    import onnx
    from onnx import helper, numpy_helper

    graph = onnx.load(str(path), load_external_data=False).graph
    constants = {a.name: numpy_helper.to_array(a) for a in graph.initializer}
    tape = []
    for node in graph.node:
        args = list(node.input)
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        tag = node.op_type
        if tag == "Slice":
            dim = {2: 1, 3: 2}[constants[args[3]].item()]
            section = [slice(None)] * 4
            section[dim] = slice(constants[args[1]].item(), None, constants[args[4]].item())

            def operation(x, idx=tuple(section)):
                return x[idx]
        elif tag == "Conv":
            kernel = mx.array(constants[args[1]].transpose(0, 2, 3, 1).copy())
            bias = mx.array(constants[args[2]])
            mx.eval(kernel, bias)

            def operation(x, w=kernel, b=bias, s=attrs["strides"][0], p=attrs["pads"][0]):
                return mx.conv2d(x, w, stride=s, padding=p) + b
        elif tag == "MaxPool":
            operation = nn.MaxPool2d(attrs["kernel_shape"][0], stride=1, padding=attrs["pads"][0])
        elif tag == "Resize":

            def operation(x):
                return mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)
        elif tag == "Sigmoid":
            operation = mx.sigmoid
        elif tag == "Mul":
            operation = mx.multiply
        elif tag == "Add":
            operation = mx.add
        elif tag == "Concat":

            def operation(*xs, axis=3 if attrs["axis"] == 1 else 1):
                return mx.concatenate(xs, axis=axis)
        elif tag == "Reshape":

            def operation(x):
                return x.reshape(x.shape[0], -1, 85)
        elif tag == "Transpose":
            # The final head is already (N, anchors, 85) in NHWC order.
            def operation(x):
                return x
        else:
            raise ValueError("Unsupported YOLOX operation " + tag)
        tape.append((node.output[0], operation, [k for k in args if k not in constants]))

    @mx.compile
    def infer(tiles):
        values = {"images": tiles.astype(mx.float32)}
        for key, fn, names in tape:
            values[key] = fn(*(values[k] for k in names))
        # Only the box, objectness and COCO person class are required.
        return values["output"][:, :, :6]

    return lambda tiles: np.asarray(infer(mx.array(tiles)))


def cpu_graph(path):
    net = cv2.dnn.readNetFromONNX(str(path))

    def run(tiles):
        rows = []
        for tile in tiles:
            net.setInput(cv2.dnn.blobFromImage(tile))
            rows.append(net.forward()[0, :, :6])
        return np.stack(rows)

    return run


def detector():
    path = get_weights()
    cpu = cpu_graph(path)
    try:
        fast = metal_graph(path)
        # Check channel order, dynamic batch layout and numeric agreement on
        # non-uniform inputs before trusting the GPU for real images.
        sample = np.random.default_rng(52).integers(0, 256, (2, 640, 640, 3), dtype=np.uint8)
        if np.allclose(fast(sample), cpu(sample), rtol=0.0003, atol=0.0005):
            return fast, "mlx"
        print("Detector parity check failed; using OpenCV", flush=True)
    except (ImportError, ValueError, RuntimeError) as exc:
        print(f"Using OpenCV after Metal setup error: {exc}", flush=True)
    return cpu, "opencv"


def anchors():
    result = []
    for s in (8, 16, 32):
        y, x = np.mgrid[: 640 // s, : 640 // s]
        result.append(np.stack((x, y, np.full_like(x, s)), axis=2).reshape(-1, 3))
    return np.concatenate(result).astype("f4")


GRID = anchors()


def detections(scores, regions, threshold=0.18):
    """Map overlapping tiles to full image coordinates, then suppress duplicates."""
    boxes, conf = [], []
    for prediction, (left, top, side) in zip(scores, regions, strict=True):
        if not np.isfinite(prediction).all():
            raise ValueError("Non-finite detection output")
        confidence = prediction[:, 4] * prediction[:, 5]
        valid = confidence >= threshold
        steps = GRID[valid]
        b = prediction[valid, :4].copy()
        b[:, :2] = (steps[:, :2] + b[:, :2]) * steps[:, 2:]
        b[:, 2:] = np.exp(b[:, 2:]) * steps[:, 2:]
        b[:, :2] -= 0.5 * b[:, 2:]
        b *= side / 640
        b[:, :2] += [left, top]
        boxes.extend(b.tolist())
        conf.extend(confidence[valid].tolist())
    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, conf, threshold, 0.40)
    return [(*boxes[i], conf[i]) for i in keep]


def regions(width, height, rig):
    if rig:
        # Distant subjects on a level fisheye occupy a narrow strip around
        # the optical horizon. The full lens and tilted passes run separately.
        side = round(width / 4)
        return [
            (int(x), (height - side) // 2, side) for x in np.linspace(0, width - side, 5).round()
        ]
    side = round(0.76 * min(width, height))

    def offsets(size):
        count = int(np.ceil((size - side) / (0.8 * side))) + 1
        return np.linspace(0, size - side, count).round().astype(int).tolist()

    # Full-frame Vision and motion passes handle people at other scales.
    if width >= height:
        return [(x, round(0.72 * (height - side)), side) for x in offsets(width)]
    return [((width - side) // 2, y, side) for y in offsets(height)]


def tiles(photo, layout):
    return np.stack(
        [
            cv2.resize(photo[y : y + side, x : x + side], (640, 640))[:, :, ::-1]
            for x, y, side in layout
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.parse_args()
    print(get_weights())
