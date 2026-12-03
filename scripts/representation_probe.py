"""One reconstruction, a few code edits, a small set of dances, and one grouping.

This is the representation check before any replay experiment. It uses the
frozen position VQ-VAE and the supervised policy. It does not train.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.render_skeleton import EDGES
from scripts.smoke_infer import (
    global_positions,
    import_models,
    integrate_root,
    load_config,
    load_strict,
    prepare_cond,
    require_hash,
    resolve,
    strip_module_prefix,
    torch_load,
    use_cpu_placeholders,
)
from infra.compat.released_test_loader import load_test_data_aist

OUTPUT = PROJECT / "runs" / "representation" / "mHO5"
GENERATED_STEPS = 37
DANCE_SEEDS = (0, 1, 2)


def stage_song(cfg: dict) -> dict:
    song = cfg["song_id"]
    motion_path = resolve(PROJECT, cfg["motion_record"])
    record = json.loads(motion_path.read_text())
    frames = int(cfg["native_music_frames"])
    music = record["music_array"]
    if record.get("id") != cfg["record_id"]:
        raise SystemExit(f"Motion id is {record.get('id')}")
    if len(music) < frames or len(music[0]) != 438:
        raise SystemExit(f"Unexpected music shape {(len(music), len(music[0]))}")

    work = OUTPUT / "_work"
    if work.exists():
        shutil.rmtree(work)
    external = work / "external"
    motion_dir = work / "motion"
    external.mkdir(parents=True)
    motion_dir.mkdir(parents=True)
    (external / f"{song}.json").write_text(json.dumps({"id": song, "music_array": music[:frames]}))
    shutil.copyfile(motion_path, motion_dir / motion_path.name)
    loader = cfg["released_loader"]
    music_data, dance_data, names = load_test_data_aist(
        str(motion_dir),
        rotmat=loader["rotmat"],
        move=loader["move"],
        external_wav=str(external),
        external_wav_rate=loader["external_wav_rate"],
        music_normalize=False,
        wav_padding=loader["wav_padding_frames"],
    )
    if names != [motion_path.name] or dance_data is None:
        raise SystemExit(f"Loader returned unexpected records: {names}")
    return {"music": music_data[0], "dance": dance_data[0], "real_frames": int(cfg["expected_shapes"]["real_motion_frames"])}


def as_easy(value):
    from easydict import EasyDict

    if isinstance(value, dict) and not isinstance(value, EasyDict):
        return EasyDict({key: as_easy(item) for key, item in value.items()})
    return value


def section(config_obj, name):
    if hasattr(config_obj, name):
        return getattr(config_obj, name)
    return config_obj[name]


def body_rmse(reference, candidate, start: int, stop: int) -> float:
    """RMSE of root-relative joint coordinates, channels after the root."""
    length = min(reference.shape[0], candidate.shape[0], stop)
    start = min(start, length)
    if start >= length:
        return float("nan")
    error = reference[start:length, 3:] - candidate[start:length, 3:]
    return float(np.sqrt(np.mean(error ** 2)))


def root_rmse(reference_root, integrated) -> float:
    length = min(len(reference_root), len(integrated))
    error = reference_root[:length] - integrated[:length, :3]
    return float(np.sqrt(np.mean(error ** 2)))


def codebook_vectors(decoder):
    upper = decoder.vqvae_up.bottleneck.level_blocks[0].k.detach().cpu().numpy()
    lower = decoder.vqvae_down.bottleneck.level_blocks[0].k.detach().cpu().numpy()
    return upper, lower


def neighbor_ids(table: np.ndarray, code: int) -> dict:
    vector = table[code]
    distance = np.linalg.norm(table - vector, axis=1)
    distance[code] = np.inf
    nearest = int(np.argmin(distance))
    distance[code] = -np.inf
    farthest = int(np.argmax(distance))
    order = np.argsort(np.linalg.norm(table - vector, axis=1))
    return {
        "source": int(code),
        "nearest": nearest,
        "nearest_l2": float(np.linalg.norm(table[nearest] - vector)),
        "farthest": farthest,
        "farthest_l2": float(np.linalg.norm(table[farthest] - vector)),
        "median_l2": float(np.median(np.linalg.norm(table - vector, axis=1))),
    }


def decode_codes(decoder, upper: np.ndarray, lower: np.ndarray):
    import torch

    pair = (
        [torch.tensor(upper, dtype=torch.long).view(1, -1)],
        [torch.tensor(lower, dtype=torch.long).view(1, -1)],
    )
    with torch.no_grad():
        raw = decoder.decode(pair).detach().cpu().numpy()[0]
    integrated = integrate_root(torch.tensor(raw).unsqueeze(0)).numpy()[0]
    return raw, global_positions(integrated)


def sample_policy(policy, initial, cond, stochastic: bool, seed: int):
    import torch

    block_size = policy.get_block_size() - 1
    rate = policy.music_sample_size
    padding = policy.padding_size
    block_shift = block_size
    x_up, x_down = initial
    steps = cond.size(1) // rate - padding * 2
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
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
            probs_up = torch.softmax(logit_up[:, -1, :], dim=-1)
            probs_down = torch.softmax(logit_down[:, -1, :], dim=-1)
            if stochastic:
                ix_up = torch.multinomial(probs_up, num_samples=1, generator=generator)
                ix_down = torch.multinomial(probs_down, num_samples=1, generator=generator)
            else:
                ix_up = torch.topk(probs_up, k=1, dim=-1).indices
                ix_down = torch.topk(probs_down, k=1, dim=-1).indices
            x_up = torch.cat((x_up, ix_up), dim=1)
            x_down = torch.cat((x_down, ix_down), dim=1)
            if (k + 1) % 10 == 0 or k + 1 == steps:
                print(f"  sample step {k + 1}/{steps}", flush=True)
    return x_up.numpy()[0].astype(np.int64), x_down.numpy()[0].astype(np.int64)


def speed_vector(positions: np.ndarray) -> np.ndarray:
    relative = positions - positions[:, :1, :]
    speed = np.linalg.norm(np.diff(relative, axis=0), axis=2)
    return np.concatenate([speed.mean(axis=0), speed.std(axis=0)])


def mean_embedding(upper_table, lower_table, upper, lower) -> np.ndarray:
    return np.concatenate([upper_table[upper].mean(axis=0), lower_table[lower].mean(axis=0)])


def two_groups(vectors: np.ndarray) -> list[int]:
    """Two-means initialized at the farthest pair. Labels are 0 and 1."""
    count = len(vectors)
    distance = np.linalg.norm(vectors[:, None, :] - vectors[None, :, :], axis=2)
    seed_a, seed_b = np.unravel_index(np.argmax(distance), distance.shape)
    centers = np.stack([vectors[seed_a], vectors[seed_b]])
    labels = np.zeros(count, dtype=int)
    for _ in range(20):
        gap = np.linalg.norm(vectors[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(gap, axis=1)
        for group in (0, 1):
            members = vectors[labels == group]
            if len(members):
                centers[group] = members.mean(axis=0)
    if labels[int(seed_a)] == 1:
        labels = 1 - labels
    return labels.tolist()


def draw_strip(positions: np.ndarray, path: Path, caption: str) -> None:
    picks = np.linspace(0, len(positions) - 1, 5).astype(int)
    frames = positions[picks]
    relative = frames - frames[:, :1, :]
    span = float(np.percentile(np.abs(relative[:, :, :2]), 99))
    span = max(span, 1e-4)
    width, height = 220, 280
    scale = 0.38 * min(width, height) / span
    canvas = Image.new("RGB", (width * len(picks), height + 28), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), caption, fill=(230, 230, 230))
    for index, pose in enumerate(relative):
        origin = index * width
        points = []
        for joint in pose:
            x = origin + width * 0.5 + float(joint[0]) * scale
            y = 36 + height * 0.42 - float(joint[1]) * scale
            points.append((x, y))
        for a, b in EDGES:
            color = (220, 230, 240) if min(a, b) == 0 else (120, 190, 255)
            draw.line([points[a], points[b]], fill=color, width=3)
        for x, y in points:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 210, 120))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def loader_global(dance: np.ndarray) -> np.ndarray:
    joints = dance.reshape(len(dance), 24, 3).copy()
    root = joints[:, 0, :].copy()
    joints = joints + root[:, None, :]
    joints[:, 0, :] = root
    return joints


def main() -> None:
    import torch

    cfg = load_config(PROJECT / "configs" / "smoke_batch01.json")
    decoder_path = resolve(PROJECT, cfg["position_decoder"]["path"])
    policy_path = resolve(PROJECT, cfg["policy"]["path"])
    require_hash(decoder_path, cfg["position_decoder"]["sha256"])
    require_hash(policy_path, cfg["policy"]["sha256"])
    staged = stage_song(cfg)
    OUTPUT.mkdir(parents=True, exist_ok=True)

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

    dance = staged["dance"]
    real_frames = staged["real_frames"]
    pose = torch.from_numpy(np.ascontiguousarray(dance)).unsqueeze(0).float()
    with torch.no_grad():
        quants = decoder.encode(pose.clone())
    upper = quants[0][0].numpy()[0].astype(np.int64)
    lower = quants[1][0].numpy()[0].astype(np.int64)
    raw, positions = decode_codes(decoder, upper, lower)
    reconstructed_root = integrate_root(torch.tensor(raw).unsqueeze(0)).numpy()[0, :, :3]
    upper_table, lower_table = codebook_vectors(decoder)

    reconstruction = {
        "real_motion_frames": real_frames,
        "encoded_codes": int(len(upper)),
        "decoded_frames": int(len(raw)),
        "frames_per_code": 8,
        "unique_upper": int(len(set(upper.tolist()))),
        "unique_lower": int(len(set(lower.tolist()))),
        "body_rmse_real_span": body_rmse(dance, raw, 0, real_frames),
        "root_rmse_after_integration": root_rmse(dance[:real_frames, :3], reconstructed_root),
        "encoder_zeros_root_before_lower_code": True,
        "note": (
            "Body error compares root-relative joints, channels 3 onward. "
            "The lower encoder sets the root channels to zero before quantization, "
            "so root travel is whatever the velocity head reconstructs."
        ),
    }
    print(json.dumps({"reconstruction": reconstruction}, indent=2), flush=True)
    draw_strip(loader_global(dance[:real_frames]), OUTPUT / "original_strip.png", "real mHO5")
    draw_strip(positions[:real_frames], OUTPUT / "reconstruction_strip.png", "encode then decode")

    edit_rows = []
    fraction_points = (0.25, 0.5, 0.75)
    for branch, table, source in (("upper", upper_table, upper), ("lower", lower_table, lower)):
        for fraction in fraction_points:
            index = int(round((len(source) - 1) * fraction))
            choice = neighbor_ids(table, int(source[index]))
            frame_start = index * 8
            frame_stop = frame_start + 8
            for kind in ("nearest", "farthest"):
                edited_upper = upper.copy()
                edited_lower = lower.copy()
                target = edited_upper if branch == "upper" else edited_lower
                target[index] = choice[kind]
                edited_raw, edited_positions = decode_codes(decoder, edited_upper, edited_lower)
                row = {
                    "branch": branch,
                    "code_index": index,
                    "motion_frames": [frame_start, frame_stop],
                    "kind": kind,
                    "from_code": choice["source"],
                    "to_code": choice[kind],
                    "codebook_l2": choice[f"{kind}_l2"],
                    "median_codebook_l2": choice["median_l2"],
                    "body_rmse_inside_code": body_rmse(raw, edited_raw, frame_start, frame_stop),
                    "body_rmse_full": body_rmse(raw, edited_raw, 0, len(raw)),
                }
                edit_rows.append(row)
                if fraction == 0.5:
                    draw_strip(
                        edited_positions[:real_frames],
                        OUTPUT / f"edit_{branch}_middle_{kind}.png",
                        f"{branch} middle {kind} code {choice['source']} -> {choice[kind]}",
                    )
                print(json.dumps(row), flush=True)

    cond = prepare_cond(staged["music"], cfg)
    need = (GENERATED_STEPS + policy.padding_size * 2) * policy.music_sample_size
    if cond.size(1) < need:
        raise SystemExit(f"Conditioning length {cond.size(1)} is shorter than {need}")
    cond = cond[:, :need].contiguous()
    init_positions = [0, len(upper) // 3, (2 * len(upper)) // 3]
    jobs = [("greedy", 0, "top1")]
    jobs.extend(("stochastic", seed, "multinomial") for seed in DANCE_SEEDS)
    dances = []
    for name, init_index in (("start", init_positions[0]), ("later", init_positions[1])):
        initial = (
            torch.tensor([[int(upper[init_index])]], dtype=torch.long),
            torch.tensor([[int(lower[init_index])]], dtype=torch.long),
        )
        selected = jobs if name == "start" else [("greedy", 0, "top1")]
        for mode, seed, draw in selected:
            label = f"{name}_{draw}" if name == "later" else f"{draw}_{seed}"
            if name == "later":
                label = "later_top1"
            print(f"generating {label}", flush=True)
            generated_upper, generated_lower = sample_policy(policy, initial, cond, stochastic=(draw == "multinomial"), seed=seed)
            generated_raw, generated_positions = decode_codes(decoder, generated_upper, generated_lower)
            np.savez(
                OUTPUT / f"{label}_codes.npz",
                upper=generated_upper,
                lower=generated_lower,
                init_upper=np.int64(upper[init_index]),
                init_lower=np.int64(lower[init_index]),
            )
            np.save(OUTPUT / f"{label}_positions.npy", generated_positions.astype(np.float32))
            draw_strip(generated_positions, OUTPUT / f"{label}_strip.png", label)
            dances.append({
                "label": label,
                "draw": draw,
                "seed": int(seed),
                "init_code_index_in_real_dance": int(init_index),
                "init_upper": int(upper[init_index]),
                "init_lower": int(lower[init_index]),
                "upper": generated_upper,
                "lower": generated_lower,
                "positions": generated_positions,
            })

    embeddings = np.stack([
        mean_embedding(upper_table, lower_table, item["upper"], item["lower"]) for item in dances
    ])
    speeds = np.stack([speed_vector(item["positions"]) for item in dances])
    code_labels = two_groups(embeddings)
    speed_labels = two_groups(speeds)
    flipped = [1 - label for label in speed_labels]
    agreement = max(
        sum(a == b for a, b in zip(code_labels, speed_labels)),
        sum(a == b for a, b in zip(code_labels, flipped)),
    ) / len(dances)
    code_distance = np.linalg.norm(embeddings[:, None, :] - embeddings[None, :, :], axis=2)
    labels = []
    for item, code_group, speed_group in zip(dances, code_labels, speed_labels):
        labels.append({
            "label": item["label"],
            "draw": item["draw"],
            "init_upper_lower": [item["init_upper"], item["init_lower"]],
            "code_embedding_group": int(code_group),
            "joint_speed_group": int(speed_group),
            "unique_upper": int(len(set(item["upper"].tolist()))),
            "unique_lower": int(len(set(item["lower"].tolist()))),
            "mean_joint_speed": float(speed_vector(item["positions"])[:24].mean()),
        })

    same_init = [item for item in dances if item["label"] != "later_top1"]
    pair_changes = []
    for left, right in zip(same_init, same_init[1:]):
        pair_changes.append({
            "a": left["label"],
            "b": right["label"],
            "code_disagreement": float(np.mean((left["upper"] != right["upper"]) | (left["lower"] != right["lower"]))),
        })

    findings = {
        "song": "mHO5",
        "decoder": "SepVQVAER position checkpoint epoch_500",
        "policy": "CrossCondGPT2MW supervised epoch_400 file, stored epoch 440",
        "generated_steps_after_init": GENERATED_STEPS,
        "generated_seconds": round((GENERATED_STEPS + 1) * 8 / cfg["frame_rate_hz"], 3),
        "reconstruction": reconstruction,
        "edits": edit_rows,
        "dances": labels,
        "same_init_code_disagreement": pair_changes,
        "group_agreement_code_embedding_vs_joint_speed": agreement,
        "code_embedding_distance": code_distance.round(4).tolist(),
        "grouping": (
            "Two-means on the mean of the frozen codebook vectors, compared with "
            "two-means on per-joint mean and standard deviation of speed. "
            "These groups are a description of six short clips, not a replay buffer."
        ),
    }
    (OUTPUT / "findings.json").write_text(json.dumps(findings, indent=2))
    np.savez(OUTPUT / "real_codes.npz", upper=upper, lower=lower)
    print(json.dumps({"wrote": str(OUTPUT / "findings.json"), "group_agreement": agreement}, indent=2), flush=True)


if __name__ == "__main__":
    main()
