"""Show one Bailando++ dance and the position-codebook compression of the real dance.

CPU only. Uses the supervised policy's top-1 sampler and the frozen position VQ-VAE.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.render_skeleton import render_skeleton_mp4
from scripts.representation_probe import (
    as_easy,
    body_rmse,
    decode_codes,
    draw_strip,
    loader_global,
    root_rmse,
    section,
    stage_song,
)
from scripts.smoke_infer import (
    import_models,
    load_config,
    load_strict,
    prepare_cond,
    require_hash,
    resolve,
    strip_module_prefix,
    torch_load,
    use_cpu_placeholders,
)

OUTPUT = PROJECT / "runs" / "show" / "mHO5"


def sample_top1(policy, initial, cond):
    import torch

    block_size = policy.get_block_size() - 1
    rate = policy.music_sample_size
    padding = policy.padding_size
    block_shift = block_size
    x_up, x_down = initial
    steps = cond.size(1) // rate - padding * 2
    started = time.perf_counter()
    with torch.no_grad():
        for k in range(steps):
            x_cond_up = x_up if x_up.size(1) <= block_size else x_up[:, -(block_shift + (k - block_size - 1) % (block_size - block_shift + 1)):]
            x_cond_down = x_down if x_down.size(1) <= block_size else x_down[:, -(block_shift + (k - block_size - 1) % (block_size - block_shift + 1)):]
            if k < block_size:
                cond_input = cond[:, :(k + 1 + padding * 2) * rate]
            else:
                start = (k + 1) * rate - (block_shift + (k - block_size - 1) % (block_size - block_shift + 1)) * rate
                cond_input = cond[:, start:(k + 1 + padding * 2) * rate]
            logits, _ = policy.forward((x_cond_up, x_cond_down), cond_input)
            logit_up, logit_down = logits
            ix_up = torch.topk(torch.softmax(logit_up[:, -1, :], dim=-1), k=1, dim=-1).indices
            ix_down = torch.topk(torch.softmax(logit_down[:, -1, :], dim=-1), k=1, dim=-1).indices
            x_up = torch.cat((x_up, ix_up), dim=1)
            x_down = torch.cat((x_down, ix_down), dim=1)
            if k == 0 or (k + 1) % 10 == 0 or k + 1 == steps:
                elapsed = time.perf_counter() - started
                print(f"generated {k + 1}/{steps} codes in {elapsed:.1f}s", flush=True)
    return x_up.numpy()[0].astype(np.int64), x_down.numpy()[0].astype(np.int64)


def main() -> None:
    import torch

    cfg = load_config(PROJECT / "configs" / "smoke_batch01.json")
    decoder_path = resolve(PROJECT, cfg["position_decoder"]["path"])
    policy_path = resolve(PROJECT, cfg["policy"]["path"])
    require_hash(decoder_path, cfg["position_decoder"]["sha256"])
    require_hash(policy_path, cfg["policy"]["sha256"])
    staged = stage_song(cfg)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("loading checkpoints", flush=True)
    use_cpu_placeholders()
    models = import_models(OUTPUT / "_overlay", PROJECT / "third_party" / "Bailando")
    decoder_ckpt = torch_load(decoder_path)
    policy_ckpt = torch_load(policy_path)
    decoder = models.SepVQVAER(as_easy(section(decoder_ckpt["config"], "structure"))).eval()
    policy = models.CrossCondGPT2MW(as_easy(section(policy_ckpt["config"], "structure_generate"))).eval()
    decoder_state, _ = strip_module_prefix(decoder_ckpt["model"])
    policy_state, _ = strip_module_prefix(policy_ckpt["model"])
    if not load_strict(decoder, decoder_state)["loaded"]:
        raise SystemExit("Position decoder did not load strictly")
    if not load_strict(policy, policy_state)["loaded"]:
        raise SystemExit("Supervised policy did not load strictly")
    print("loaded", flush=True)

    dance = staged["dance"]
    real_frames = staged["real_frames"]
    pose = torch.from_numpy(np.ascontiguousarray(dance)).unsqueeze(0).float()
    with torch.no_grad():
        quants = decoder.encode(pose.clone())
    real_upper = quants[0][0].numpy()[0].astype(np.int64)
    real_lower = quants[1][0].numpy()[0].astype(np.int64)
    raw, reconstructed = decode_codes(decoder, real_upper, real_lower)
    import torch as torch_mod
    integrated_root = torch_mod.tensor(raw)
    from scripts.smoke_infer import integrate_root
    integrated = integrate_root(integrated_root.unsqueeze(0)).numpy()[0]
    compression = {
        "song": "mHO5",
        "record": cfg["record_id"],
        "real_seconds": round(real_frames / cfg["frame_rate_hz"], 3),
        "real_frames": real_frames,
        "padded_frames_encoded": int(dance.shape[0]),
        "codes": int(len(real_upper)),
        "frames_per_code": 8,
        "codebook_size": 512,
        "unique_upper_codes": int(len(set(real_upper.tolist()))),
        "unique_lower_codes": int(len(set(real_lower.tolist()))),
        "body_rmse": body_rmse(dance, raw, 0, real_frames),
        "root_rmse_after_integration": root_rmse(dance[:real_frames, :3], integrated),
        "body_position_span": float(np.percentile(np.abs(dance[:real_frames, 3:]), 99)),
    }
    print(json.dumps({"compression": compression}, indent=2), flush=True)
    draw_strip(loader_global(dance[:real_frames]), OUTPUT / "real_dance_strip.png", "real mHO5 dancer")
    draw_strip(reconstructed[:real_frames], OUTPUT / "compressed_dance_strip.png", "same dance after codebook compression")
    render_skeleton_mp4(loader_global(dance[:real_frames]), OUTPUT / "real_dance.mp4", resolve(PROJECT, cfg["audio"]), frame_rate=60)
    render_skeleton_mp4(reconstructed[:real_frames], OUTPUT / "compressed_dance.mp4", resolve(PROJECT, cfg["audio"]), frame_rate=60)

    cond = prepare_cond(staged["music"], cfg)
    initial = (
        torch.tensor([[int(real_upper[0])]], dtype=torch.long),
        torch.tensor([[int(real_lower[0])]], dtype=torch.long),
    )
    print(f"sampling from codes {int(real_upper[0])}/{int(real_lower[0])}", flush=True)
    generated_upper, generated_lower = sample_top1(policy, initial, cond)
    generated_raw, generated_positions = decode_codes(decoder, generated_upper, generated_lower)
    np.savez(OUTPUT / "generated_codes.npz", upper=generated_upper, lower=generated_lower)
    np.save(OUTPUT / "generated_positions.npy", generated_positions.astype(np.float32))
    render_skeleton_mp4(
        generated_positions,
        OUTPUT / "generated_dance.mp4",
        resolve(PROJECT, cfg["audio"]),
        frame_rate=60,
    )
    draw_strip(generated_positions, OUTPUT / "generated_dance_strip.png", "Bailando++ generated dance, top-1")
    generation = {
        "init_upper_lower": [int(real_upper[0]), int(real_lower[0])],
        "codes": int(len(generated_upper)),
        "decoded_frames": int(len(generated_positions)),
        "seconds": round(len(generated_positions) / 60, 3),
        "unique_upper": int(len(set(generated_upper.tolist()))),
        "unique_lower": int(len(set(generated_lower.tolist()))),
        "sampler": "top-1, the released Bailando++ sampler",
    }
    (OUTPUT / "summary.json").write_text(json.dumps({"compression": compression, "generation": generation}, indent=2))
    print(json.dumps({"generation": generation, "output": str(OUTPUT)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
