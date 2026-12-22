"""Store local training states losslessly. Only the selected scene needs an SPZ."""

import json

import numpy as np


def save_checkpoint(path, model, color_mode, active, maximum, summary):
    """Use the trainer's SH layout with stored NPZ entries for local checkpoints."""
    import mlx.core as mx

    if color_mode != "sh":
        raise ValueError("Studio checkpoints require spherical harmonics")
    tensors = dict(
        means=model.means,
        # The removal checkpoint is already normalized by the trainer.
        # Renormalizing a second time can change its last bits.
        quats_wxyz=model.quats if summary.get("onlyRepair") else model.normalized_quats,
        log_scales=model.log_scales,
        features_dc=model.features_dc,
        features_rest=model.features_rest,
        opacity_logits=model.opacity_logits,
    )
    mx.eval(*tensors.values())
    # Uncompressed float32 arrays load quickly at each later stage. Keep the
    # summary embedded for the pinned trainer's own load_sh_checkpoint reader.
    payload = {name: np.asarray(value, dtype=np.float32) for name, value in tensors.items()}
    payload.update(
        color_mode=np.array(color_mode),
        active_sh_degree=np.int32(active),
        max_sh_degree=np.int32(maximum),
        summary_json=np.array(json.dumps(summary, allow_nan=False)),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez(stream, **payload)


def defer_spz(source):
    """Remove the two unused intermediate SPZ encodes from Studio jobs only."""
    begin = "    out_spz = args.out_spz if args.out_spz is not None else "
    end = "    frame_summaries = ["
    if source.count(begin) != 1 or source.count(end) != 1:
        raise RuntimeError("The trainer changed its SPZ phase")
    skipped = source[source.index(begin) : source.index(end)]
    if "export_trained_spz(" not in skipped or "save_model_parameters_npz(" in skipped:
        raise RuntimeError("Unexpected checkpoint export phase")
    source = source.replace(skipped, "    exported_gaussians = model.means.shape[1]\n")
    changes = (
        ('"spz": str(out_spz),', '"spz": None,'),
        ('"spz_file_size_bytes": int(spz_size),', '"spz_file_size_bytes": 0,'),
        ('"spz_export_diagnostics": spz_diagnostics,', '"spz_export_diagnostics": None,'),
        (
            '    out_spz.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")',
            "",
        ),
        (
            'f"spz={out_spz} bytes={spz_size} output_dir={args.out_dir}"',
            'f"checkpoint={out_model_npz}"',
        ),
    )
    for before, after in changes:
        if source.count(before) != 1:
            raise RuntimeError("Unexpected legacy trainer SPZ fields")
        source = source.replace(before, after)
    return source
