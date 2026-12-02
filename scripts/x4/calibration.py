"""Read a dual-track X4's factory Mei calibration and fit COLMAP fisheye intrinsics."""

import struct

import numpy as np


def fields(data):
    pos = 0

    def integer():
        nonlocal pos
        result = 0
        for shift in range(0, 70, 7):
            byte = data[pos]
            pos += 1
            result |= (byte & 127) << shift
            if byte < 128:
                return result
        raise ValueError("Invalid metadata integer")

    result = {}
    while pos < len(data):
        key = integer()
        wire = key & 7
        if wire == 0:
            value = integer()
        else:
            size = integer() if wire == 2 else {1: 8, 5: 4}[wire]
            if size > len(data) - pos:
                raise ValueError("Truncated X4 metadata")
            value = data[pos : pos + size]
            pos += size
        result[key >> 3] = value
    return result


def lens_parameters(source):
    meta = {}
    with source.open("rb") as file:
        file.seek(-72, 2)
        end = file.tell()
        while end >= 6:
            file.seek(end - 6)
            _, kind, length = struct.unpack("<BBI", file.read(6))
            end -= 6 + length
            if end < 0:
                break
            if kind == 1 and length <= 2**20:
                file.seek(end)
                meta = fields(file.read(length))
                break
        else:
            raise ValueError("Missing X4 metadata")
    if end < 0 or meta.get(2) != b"Insta360 X4":
        raise ValueError("Expected Insta360 X4")
    crop = fields(meta[27])
    sw, sh, cw, ch = (crop[i] for i in range(1, 5))
    if cw != ch or min(sw, sh, cw, ch) <= 0:
        raise ValueError("Unsupported X4 crop")
    lenses = np.array(meta[54].decode().split("_")[1:-1], float).reshape(2, 19)
    theta = np.linspace(0, np.radians(89), 400)
    basis = np.stack([theta**i for i in (1, 3, 5, 7, 9)], axis=1)
    params = []
    for side in [1, 0] if meta.get(80) else [0, 1]:
        lens = lenses[side]
        scale = sw / (lens[-3] / 2)
        focal = lens[1:3] * scale * 1600 / cw
        offsets = [
            int.from_bytes(struct.pack("<Q", crop.get(i, 0)), "little", signed=True)
            for i in (5, 6)
        ]
        center = (
            (
                (lens[3:5] - [lens[-3] / 2 * side, 0] + 0.5) * scale
                - 0.5
                - np.array([sw - cw, sh - ch]) / 2
                - offsets
            )
            * 1600
            / cw
        )
        r = np.sin(theta) / (np.cos(theta) + lens[0])
        rho = r * (1 + sum(k * r ** (2 + 2 * j) for j, k in enumerate(lens[11:14])))
        fit = np.linalg.lstsq(basis, rho, rcond=None)[0]
        values = np.r_[focal * fit[0], center, fit[1:] / fit[0]]
        if not np.isfinite(values).all() or min(values[:2]) <= 0:
            raise ValueError("Invalid X4 calibration")
        params.append(values.tolist())
    return params
