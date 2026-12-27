"""Consolidate independently trained block PLYs into aligned, spatially owned component PLYs."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import lpmv

CHUNK = 65536
CELL = np.dtype([("x", "<i8"), ("y", "<i8"), ("z", "<i8")])


def harmonics(degree, direction):
    """3DGS real orthonormal SH basis, index l²+l+m, Condon-Shortley phase."""
    angle = np.arctan2(direction[:, 1], direction[:, 0])
    z = np.clip(direction[:, 2], -1, 1)
    values = []
    for l in range(degree + 1):
        for m in range(-l, l + 1):
            k = abs(m)
            factor = math.sqrt(
                (2 * l + 1)
                / (4 * np.pi)
                * math.factorial(l - k)
                / math.factorial(l + k)
            )
            basis = factor * lpmv(k, l, z)
            if m < 0:
                basis *= math.sqrt(2) * np.sin(k * angle)
            if m > 0:
                basis *= math.sqrt(2) * np.cos(k * angle)
            values.append(basis)
    return np.column_stack(values)


def rotate_harmonics(rotation, degree):
    # f_world(d) = f_block(R.T @ d). Each exact l-subspace is closed under rotations.
    count = 64
    i = np.arange(count)
    z = 1 - (2 * i + 1) / count
    radius = np.sqrt(1 - z * z)
    a = i * math.pi * (3 - math.sqrt(5))
    directions = np.column_stack([radius * np.cos(a), radius * np.sin(a), z])
    source = harmonics(degree, directions @ rotation)
    target = harmonics(degree, directions)
    result = np.eye((degree + 1) ** 2)
    for l in range(1, degree + 1):
        sl = slice(l * l, (l + 1) ** 2)
        result[sl, sl] = np.linalg.lstsq(target[:, sl], source[:, sl], rcond=None)[0]
    if not np.allclose(target @ result, source, atol=1e-9):
        raise ValueError("Spherical harmonic rotation did not preserve radiance")
    return result[1:, 1:].astype("f4")


def transform(b):
    sim = b["world_from_block"]
    scale = float(sim["scale"])
    r = np.asarray(sim["rotation"], float)
    t = np.asarray(sim["translation"], float)
    if (
        not np.isfinite(scale)
        or scale <= 0
        or r.shape != (3, 3)
        or t.shape != (3,)
        or not np.isfinite(t).all()
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(r), 1, atol=1e-5)
    ):
        raise ValueError(f"Invalid proper Sim(3) for block {b['id']}")
    return scale, r, t


def points(rows):
    return np.column_stack([rows["x"], rows["y"], rows["z"]])


def to_world(x, sim):
    s, r, t = sim
    return s * (x @ r.T) + t


def cells(x, origin, size):
    q = np.floor((x - origin) / size)
    if not np.isfinite(q).all() or np.abs(q).max(initial=0) > 2**51:
        raise ValueError(
            "Invalid or unrepresentable world coordinates in the point cloud"
        )
    return np.ascontiguousarray(q, dtype="<i8").view(CELL).ravel()


def ply_schema(vertices):
    names = list(vertices.dtype.names or ())
    rest = [k for k in names if k.startswith("f_rest_")]
    degree = math.isqrt(len(rest) // 3 + 1) - 1
    expected = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(3 * ((degree + 1) ** 2 - 1))]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    if names != expected or any(
        vertices.dtype.fields[n][0] != np.dtype("<f4") for n in names
    ):
        raise ValueError(
            "Expected the binary float32 Gaussian PLY produced by large_train.py"
        )
    return degree


def header(names, count):
    # Fixed vertex field width allows final counts to be rewritten after streaming the model.
    return (
        "\n".join(
            [
                "ply",
                "format binary_little_endian 1.0",
                f"element vertex {count:20d}",
                *(f"property float {n}" for n in names),
                "end_header",
                "",
            ]
        )
    ).encode("ascii")


def read_vertices(path):
    return PlyData.read(str(path), mmap="r")["vertex"].data


def slices(n):
    return (slice(i, min(n, i + CHUNK)) for i in range(0, n, CHUNK))


def core_camera_centers(data, core, sim):
    import pycolmap

    sparse = data / "sparse"
    if not (sparse / "images.bin").is_file():
        sparse /= "0"
    scene = pycolmap.Reconstruction(str(sparse))
    index = set(core)
    group = sorted(
        (
            im
            for im in scene.images.values()
            if im.has_pose
            and im.name.startswith("a_mid/")
            and int(Path(im.name).stem.rsplit("_", 1)[-1]) in index
        ),
        key=lambda im: im.name,
    )
    if not group:
        raise ValueError("A block must have calibrated cameras in its owned time range")
    return to_world(np.stack([im.projection_center() for im in group]), sim)


def occupancy(blocks, origin, cell_size):
    all_keys = []
    all_dist = []
    for b in blocks:
        parts = []
        for sl in slices(len(b["v"])):
            keys = cells(to_world(points(b["v"][sl]), b["sim"]), origin, cell_size)
            parts.append(np.unique(keys))
        keys = np.unique(np.concatenate(parts))
        ijk = keys.view("<i8").reshape(-1, 3)
        dist = cKDTree(b["centers"]).query(
            origin + (ijk + 0.5) * cell_size, workers=-1
        )[0]
        all_keys.append(keys)
        all_dist.append(dist)
    return cell_owners(all_keys, all_dist)


def cell_owners(block_keys, block_distances, target_rows=262144):
    """Rank equivalent cells together, bounding the sorting workspace across blocks."""
    count = sum(len(keys) for keys in block_keys)
    if not count:
        return np.empty(0, dtype=CELL), np.empty(0, dtype=np.int32)
    if count > target_rows:
        # Each input is already unique and globally sorted within its own block.
        # Fixed-stride samples weight blocks in proportion to their occupied cells.
        stride = min(1024, max(1, target_rows // (4 * len(block_keys))))
        samples = np.sort(np.concatenate([keys[::stride] for keys in block_keys]))
        boundaries = np.unique(
            samples[max(1, target_rows // stride) :: max(1, target_rows // stride)]
        )
    else:
        boundaries = np.empty(0, dtype=CELL)
    stops = [
        np.r_[0, np.searchsorted(keys, boundaries), len(keys)] for keys in block_keys
    ]
    output_keys = np.empty(count, dtype=CELL)
    owners = np.empty(count, dtype=np.int32)
    pos = 0
    for part in range(len(boundaries) + 1):
        group = [slice(stop[part], stop[part + 1]) for stop in stops]
        keys = np.concatenate([values[sl] for values, sl in zip(block_keys, group)])
        if not len(keys):
            continue
        distances = np.concatenate(
            [values[sl] for values, sl in zip(block_distances, group)]
        )
        ids = np.concatenate(
            [
                np.full(sl.stop - sl.start, i, dtype=np.int32)
                for i, sl in enumerate(group)
            ]
        )
        rank = np.lexsort((ids, distances))
        unique, first = np.unique(keys[rank], return_index=True)
        end = pos + len(unique)
        output_keys[pos:end] = unique
        owners[pos:end] = ids[rank[first]]
        pos = end
    return output_keys[:pos], owners[:pos]


def transformed(rows, world_xyz, sim, sh_rot, degree):
    out = rows.copy()
    scale, r, _ = sim
    for j, axis in enumerate("xyz"):
        out[axis] = world_xyz[:, j]
    normal = points_from_names(rows, ["nx", "ny", "nz"]) @ r.T
    for j, name in enumerate(["nx", "ny", "nz"]):
        out[name] = normal[:, j]
    for i in range(3):
        out[f"scale_{i}"] += math.log(scale)
    qs = points_from_names(rows, [f"rot_{i}" for i in (1, 2, 3, 0)])
    q = (Rotation.from_matrix(r) * Rotation.from_quat(qs)).as_quat()
    for j, k in enumerate((1, 2, 3, 0)):
        out[f"rot_{k}"] = q[:, j]
    coefficients = (degree + 1) ** 2 - 1
    if coefficients:
        names = [f"f_rest_{j}" for j in range(3 * coefficients)]
        old = points_from_names(rows, names).reshape(len(rows), 3, coefficients)
        new = (old @ sh_rot.T).reshape(len(rows), 3 * coefficients)
        for j, n in enumerate(names):
            out[n] = new[:, j]
    return out


def points_from_names(rows, names):
    return np.column_stack([rows[n] for n in names])


def stream_block(b, j, keys, owner, origin, cell_size, dest, verify_bytes=False):
    vertices = b["v"]
    degree = ply_schema(vertices)
    sh_rot = rotate_harmonics(b["sim"][1], degree)
    count = 0
    minimum = np.array([np.inf] * 3)
    maximum = -minimum
    temp = dest.with_suffix(".partial.ply")
    dest.parent.mkdir(parents=True, exist_ok=True)
    checksum = hashlib.sha256() if verify_bytes else None
    with temp.open("w+b") as f:
        names = vertices.dtype.names
        f.write(header(names, 0))
        for sl in slices(len(vertices)):
            rows = vertices[sl]
            xyz = to_world(points(rows), b["sim"])
            keep = owner[np.searchsorted(keys, cells(xyz, origin, cell_size))] == j
            if not keep.any():
                continue
            xyz = xyz[keep]
            result = transformed(rows[keep], xyz, b["sim"], sh_rot, degree)
            if not np.isfinite(result.view("<f4")).all():
                raise ValueError("Nonfinite transformed Gaussian")
            raw = result.tobytes()
            f.write(raw)
            if checksum is not None:
                checksum.update(raw)
            count += len(result)
            minimum = np.minimum(minimum, xyz.min(axis=0))
            maximum = np.maximum(maximum, xyz.max(axis=0))
        f.seek(0)
        f.write(header(names, count))
    check_owned(temp, names, count, checksum)
    temp.replace(dest)
    return count, [minimum.tolist(), maximum.tolist()] if count else None


def owned_layout(path):
    # These are the canonical vertex-only PLYs written by stream_block.
    with path.open("rb") as stream:
        raw, marker, _ = stream.read(8192).partition(b"end_header\n")
    lines = raw.decode("ascii").splitlines()
    if not marker or len(lines) < 4 or not lines[2].startswith("element vertex "):
        raise ValueError(f"Invalid owned PLY header in {path}")
    count = int(lines[2].split()[-1])
    names = tuple(line.removeprefix("property float ") for line in lines[3:])
    expected = header(names, count)
    if (
        raw + marker != expected
        or count < 0
        or path.stat().st_size != len(expected) + count * 4 * len(names)
    ):
        raise OSError(f"Incomplete owned Gaussian PLY: {path}")
    return names, count, len(expected)


def check_owned(path, names, count, checksum):
    stored, n, offset = owned_layout(path)
    if stored != tuple(names) or n != count:
        raise OSError(f"Gaussian PLY readback differs: {path}")
    if checksum is not None:
        actual = hashlib.sha256()
        with path.open("rb") as source:
            source.seek(offset)
            for chunk in iter(lambda: source.read(4 << 20), b""):
                actual.update(chunk)
        if actual.digest() != checksum.digest():
            raise OSError(f"Gaussian PLY payload failed SHA-256: {path}")


def join_files(out, component, paths, verify_bytes=False):
    dest = out / "components" / str(component) / "scene.ply"
    tmp = dest.with_suffix(".partial.ply")
    layouts = [owned_layout(path) for path in paths]
    names = layouts[0][0]
    if any(item[0] != names for item in layouts):
        raise ValueError("Inconsistent Gaussian layouts across component")
    total = sum(count for _, count, _ in layouts)
    checksum = hashlib.sha256() if verify_bytes else None
    with tmp.open("wb") as output:
        output.write(header(names, total))
        for path, (_, _, offset) in zip(paths, layouts):
            with path.open("rb") as source:
                source.seek(offset)
                for chunk in iter(lambda: source.read(4 << 20), b""):
                    output.write(chunk)
                    if checksum is not None:
                        checksum.update(chunk)
    check_owned(tmp, names, total, checksum)
    tmp.replace(dest)
    return str(dest.relative_to(out))


def merge(work, models, out, join=False, verify_writes=False):
    prep = json.loads((work / "large_preparation.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(list)
    for row in prep["blocks"]:
        p = models / str(row["id"]) / "scene.ply"
        v = read_vertices(p)
        if len(v) == 0:
            raise ValueError(f"Empty Gaussian block {p}")
        ply_schema(v)
        sim = transform(row)
        if "core_centers" in row:
            xyz = np.asarray(row["core_centers"], dtype=float)
            if xyz.shape != (len(row["core_indices"]), 3) or not len(xyz) or not np.isfinite(xyz).all():
                raise ValueError("Invalid calibrated camera centers")
            centers = to_world(xyz, sim)
        else:
            centers = core_camera_centers(work / row["path"], row["core_indices"], sim)
        groups[row["component"]].append(
            {"id": row["id"], "sim": sim, "centers": centers, "v": v}
        )
    result = {
        "schema_version": 1,
        "ownership": "Only blocks occupying a spatial cell compete. Keep the closest core camera track, breaking ties by block ID.",
        "components": [],
    }
    for comp, blocks in sorted(groups.items()):
        blocks.sort(key=lambda b: str(b["id"]))
        all_centers = np.concatenate([b["centers"] for b in blocks])
        origin = np.median(all_centers, axis=0)
        steps = np.concatenate(
            [np.linalg.norm(np.diff(b["centers"], axis=0), axis=1) for b in blocks]
        )
        moving = steps[steps > 1e-8]
        # Use local sampling distance, robust to gaps and to each component's arbitrary SfM scale.
        spans = [np.linalg.norm(np.ptp(b["centers"], axis=0)) for b in blocks]
        cell_size = max(
            3 * float(np.median(moving)) if len(moving) else 0,
            0.015 * float(np.median(spans)),
            1e-5,
        )
        keys, owner = occupancy(blocks, origin, cell_size)
        parts = []
        dropped = []
        for j, b in enumerate(blocks):
            dest = out / "components" / str(comp) / "blocks" / (str(b["id"]) + ".ply")
            count, bounds = stream_block(
                b, j, keys, owner, origin, cell_size, dest, verify_writes
            )
            desc = {
                "id": b["id"],
                "source_block": b["id"],
                "splats": count,
                "input_splats": len(b["v"]),
                "bounds": bounds,
                "path": str(dest.relative_to(out)),
            }
            if count:
                parts.append(desc)
            else:
                dropped.append(b["id"])
        if not parts:
            raise ValueError("All component geometry vanished")
        section = {
            "id": comp,
            "cell_size": cell_size,
            "blocks": parts,
            "empty_owned_blocks": dropped,
            "splats": sum(s["splats"] for s in parts),
        }
        if join:
            section["model"] = join_files(
                out, comp, [out / p["path"] for p in parts], verify_writes
            )
        result["components"].append(section)
        print(
            f"Component {comp}: {len(parts)} owned blocks, {section['splats']:,} splats",
            flush=True,
        )
    if not result["components"]:
        raise ValueError("No trained components supplied")
    temp = out / "manifest.partial.json"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(out / "manifest.json")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "models", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument(
        "--join",
        action="store_true",
        help="Also concatenate the spatially owned PLYs per connected component",
    )
    p.add_argument(
        "--verify-writes",
        action="store_true",
        help="Verify streamed Gaussian payloads on the destination filesystem.",
    )
    merge(**vars(p.parse_args()))
