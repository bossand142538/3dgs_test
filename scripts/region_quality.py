"""Report masked reference fidelity by automatically labelled scene elements."""

import json

import cv2
import numpy as np
from label_holdouts import WEIGHTS
from pixel_fidelity import score_regions as accumulate, summarize_regions as summarize_regions
from verify_scene import digest

# Keep panes distinct from doors (some doors are opaque) and mirrors.
GROUPS = {
    "panes": ("windowpane", "glass"),
    "mirrors": ("mirror",),
    "doors": ("door", "screen door"),
    "chairs": ("chair", "armchair", "seat", "swivel chair", "stool"),
    "sofas": ("sofa", "ottoman"),
    "tables": ("table", "desk", "coffee table"),
    "buildings": ("building", "skyscraper", "tower", "house"),
    "ground": ("floor", "earth", "grass", "road", "path", "sidewalk"),
    "sky": ("sky",),
}


def regions_for(folder, data, split, names, size, sensor=None):
    manifest = json.loads((folder / "labels.json").read_text())
    if (
        manifest["weights"] != WEIGHTS
        or manifest["grid"] != "colmap"
        or set(manifest["holdout"]) != set(split["holdout_capture_indices"])
        or set(manifest["views"]) != set(names)
    ):
        raise ValueError("Labels must cover exactly the masked benchmark split")
    lut = np.zeros(256, dtype=np.uint8)
    for i, descriptions in enumerate(GROUPS.values(), 1):
        for index, label in manifest["ids"].items():
            if label in descriptions:
                lut[int(index)] = i

    def load(name):
        signature = manifest["views"][name]
        path = folder / (name + ".png")
        if (
            digest(data / "images" / name) != signature["photo"]
            or digest(path) != signature["labels"]
        ):
            raise ValueError(f"Labels or original reference changed for {name}")
        values = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        areas = cv2.resize(lut[values], size, interpolation=cv2.INTER_NEAREST_EXACT)
        if sensor is not None:
            areas = cv2.remap(areas, sensor.color["enhanced"], None, cv2.INTER_NEAREST)
        return areas

    return load


def score_regions(ref, pred, valid, groups):
    return accumulate(ref, pred, valid, groups, GROUPS)
