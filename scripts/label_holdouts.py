"""Optional local-only benchmark labels for unseen capture times.

This diagnostic has no training or export path. Supply the safetensors,
config and processor from facebook/mask2former-swin-small-ade-semantic,
revision 717a6bb84e96b508536efed40a8718b6a45cd87c. The weights and frame
coordinates are never embedded in a published scene.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from verify_scene import digest

WEIGHTS = "2533310a1e902580a79e575814f1fa04078a99e2321b9bda7afd4f22bba49189"


def label(work, model_path, output):
    import torch
    from transformers import (
        Mask2FormerForUniversalSegmentation,
        Mask2FormerImageProcessor,
    )

    if digest(model_path / "model.safetensors") != WEIGHTS:
        raise ValueError("Unexpected Mask2Former weights")
    split = json.loads((work / "detail/split.json").read_text())
    names = sorted(set(split["withheld"]) - set(split["fully_masked_views"]))
    torch.set_num_threads(3)
    estimator = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True
    ).eval()
    processor = Mask2FormerImageProcessor.from_pretrained(model_path, local_files_only=True)
    output.mkdir(parents=True, exist_ok=False)
    entries = {}
    with torch.inference_mode():
        for i, name in enumerate(names):
            photo = work / "colmap/images" / name
            with Image.open(photo) as image:
                batch = processor(images=image.convert("RGB"), return_tensors="pt")
            prediction = estimator(**batch)
            # The model predicts logits on its own grid. Save integer IDs,
            # never inpaint or modify a source or a rendered frame.
            result = processor.post_process_semantic_segmentation(
                prediction, target_sizes=[tuple(batch.pixel_values.shape[-2:])]
            )[0]
            labels = np.asarray(result, dtype=np.uint8)
            dest = output / (name + ".png")
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not cv2.imwrite(str(dest), labels):
                raise OSError(f"Cannot store labels for {name}")
            entries[name] = dict(photo=digest(photo), labels=digest(dest))
            if (i + 1) % 10 == 0:
                print(f"Labelled {i + 1}/{len(names)} held-out views", flush=True)
    manifest = dict(
        weights=WEIGHTS,
        ids=estimator.config.id2label,
        grid="colmap",
        holdout=split["holdout_capture_indices"],
        views=entries,
    )
    (output / "labels.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ["work", "model_path", "output"]:
        cli.add_argument(key, type=Path)
    label(**vars(cli.parse_args()))
