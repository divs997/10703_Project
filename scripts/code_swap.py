"""Swap one code in the real mHO5 dance for a nearby code and a distant code."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.render_skeleton import render_skeleton_mp4
from scripts.representation_probe import (
    as_easy,
    body_rmse,
    codebook_vectors,
    decode_codes,
    draw_strip,
    neighbor_ids,
    section,
    stage_song,
)
from scripts.smoke_infer import (
    import_models,
    load_config,
    load_strict,
    require_hash,
    resolve,
    strip_module_prefix,
    torch_load,
    use_cpu_placeholders,
)

OUTPUT = PROJECT / "runs" / "show" / "mHO5" / "code_swaps"


def main() -> None:
    import torch

    cfg = load_config(PROJECT / "configs" / "smoke_batch01.json")
    decoder_path = resolve(PROJECT, cfg["position_decoder"]["path"])
    require_hash(decoder_path, cfg["position_decoder"]["sha256"])
    staged = stage_song(cfg)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    use_cpu_placeholders()
    models = import_models(OUTPUT / "_overlay", PROJECT / "third_party" / "Bailando")
    decoder_ckpt = torch_load(decoder_path)
    decoder = models.SepVQVAER(as_easy(section(decoder_ckpt["config"], "structure"))).eval()
    decoder_state, _ = strip_module_prefix(decoder_ckpt["model"])
    if not load_strict(decoder, decoder_state)["loaded"]:
        raise SystemExit("Position decoder did not load strictly")

    dance = staged["dance"]
    real_frames = staged["real_frames"]
    pose = torch.from_numpy(np.ascontiguousarray(dance)).unsqueeze(0).float()
    with torch.no_grad():
        quants = decoder.encode(pose.clone())
    upper = quants[0][0].numpy()[0].astype(np.int64)
    lower = quants[1][0].numpy()[0].astype(np.int64)
    raw, positions = decode_codes(decoder, upper, lower)
    upper_table, lower_table = codebook_vectors(decoder)
    audio = resolve(PROJECT, cfg["audio"])

    rows = []
    for branch, table, source in (("upper", upper_table, upper), ("lower", lower_table, lower)):
        for fraction, place in ((0.25, "early"), (0.5, "middle"), (0.75, "late")):
            index = int(round((len(source) - 1) * fraction))
            choice = neighbor_ids(table, int(source[index]))
            frame_start = index * 8
            frame_stop = min(frame_start + 8, len(raw))
            for kind in ("nearest", "farthest"):
                edited_upper = upper.copy()
                edited_lower = lower.copy()
                target = edited_upper if branch == "upper" else edited_lower
                target[index] = choice[kind]
                edited_raw, edited_positions = decode_codes(decoder, edited_upper, edited_lower)
                row = {
                    "branch": branch,
                    "place": place,
                    "code_index": index,
                    "frames": [frame_start, frame_stop],
                    "kind": kind,
                    "from_code": choice["source"],
                    "to_code": choice[kind],
                    "codebook_l2": round(choice[f"{kind}_l2"], 4),
                    "median_codebook_l2": round(choice["median_l2"], 4),
                    "body_rmse_in_those_8_frames": round(body_rmse(raw, edited_raw, frame_start, frame_stop), 5),
                    "body_rmse_whole_dance": round(body_rmse(raw, edited_raw, 0, real_frames), 5),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
                if place == "middle":
                    name = f"{branch}_{kind}"
                    draw_strip(edited_positions[:real_frames], OUTPUT / f"{name}_strip.png", f"{branch} {kind}: {choice['source']} -> {choice[kind]}")
                    render_skeleton_mp4(edited_positions[:real_frames], OUTPUT / f"{name}.mp4", audio, frame_rate=60)
    draw_strip(positions[:real_frames], OUTPUT / "unchanged_strip.png", "compressed dance, no code changed")
    (OUTPUT / "swaps.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps({"wrote": str(OUTPUT / "swaps.json"), "swaps": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
