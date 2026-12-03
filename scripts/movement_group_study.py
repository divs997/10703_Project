"""Movement groups across the project split, and beat timing inside those groups.

Groups are the frozen codebook clusters already saved for mHO5. Real dances are
the recorded motion in each split track. Generated dances are new stochastic
samples from the frozen supervised policy, using the midpoint starts, temperature,
and 20-second scoring window. They are not the draws in the round-25 test table.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.beat_metrics import motion_events, score_events, score_motion
from scripts.movement_groups import COLORS, font
from scripts.representation_probe import as_easy, section
from scripts.smoke_infer import (
    import_models,
    load_strict,
    require_hash,
    resolve,
    strip_module_prefix,
    torch_load,
    use_cpu_placeholders,
)

OUTPUT = PROJECT / "runs" / "movement_groups" / "study"
LABELS = PROJECT / "runs" / "movement_groups" / "mHO5" / "groups.npz"
SPLIT = PROJECT / "configs" / "midpoint_beat_split.json"
START_FRAME = 8
STOP_FRAME = 1208
PAD = 40
DRAWS = 2
BASE_SEED = 10703
UPPER_K = 4
LOWER_K = 4


def load_split() -> list[dict]:
    manifest = json.loads(SPLIT.read_text())
    if manifest["scored_interval"] != [START_FRAME, STOP_FRAME]:
        raise SystemExit("Split scoring window changed")
    if manifest["starts"] != [[436, 289], [179, 387]]:
        raise SystemExit("Split start codes changed")
    rows = []
    for pair in manifest["pairs"]:
        path = PROJECT / "assets" / "preprocessed_data" / "data" / "aistpp_test_full_wav" / f"{pair['record_id']}.json"
        rows.append({**pair, "path": path})
    return rows


def shares(codes: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    counts = np.bincount(labels[codes], minlength=k).astype(np.float64)
    total = counts.sum()
    if total == 0:
        raise ValueError("Empty code sequence")
    return counts / total


def effective(share: np.ndarray) -> float:
    positive = share[share > 0]
    return float(np.exp(-np.sum(positive * np.log(positive))))


def event_group_stats(events: np.ndarray, music: np.ndarray, codes: np.ndarray, labels: np.ndarray, k: int) -> dict:
    """Nearest-music distance and Gaussian credit of motion events, by the code covering that frame."""
    distances = [[] for _ in range(k)]
    credits = [[] for _ in range(k)]
    if len(events) == 0 or len(music) == 0:
        return {"counts": [0] * k, "mean_distance_ms": [None] * k, "mean_gaussian": [None] * k}
    for frame in events:
        code_index = int(frame) // 8
        if code_index < 0 or code_index >= len(codes):
            continue
        group = int(labels[int(codes[code_index])])
        distance = int(np.min(np.abs(music - int(frame))))
        distances[group].append(distance)
        credits[group].append(float(np.exp(-(distance ** 2) / 18)))
    mean_distance = []
    mean_credit = []
    counts = []
    for group in range(k):
        counts.append(len(distances[group]))
        if distances[group]:
            mean_distance.append(round(float(np.mean(distances[group]) * 1000 / 60), 2))
            mean_credit.append(round(float(np.mean(credits[group])), 4))
        else:
            mean_distance.append(None)
            mean_credit.append(None)
    return {"counts": counts, "mean_distance_ms": mean_distance, "mean_gaussian": mean_credit}


def timing_fields(scored: dict) -> dict:
    return {
        "bas": None if scored["bas"] is None else round(float(scored["bas"]), 4),
        "precision_100ms": None if scored["precision_100ms"] is None else round(float(scored["precision_100ms"]), 4),
        "recall_100ms": None if scored["recall_100ms"] is None else round(float(scored["recall_100ms"]), 4),
        "f1_100ms": None if scored["f1_100ms"] is None else round(float(scored["f1_100ms"]), 4),
        "music_to_motion_mean_ms": None if scored["music_to_motion_mean_ms"] is None else round(float(scored["music_to_motion_mean_ms"]), 2),
        "motion_to_music_mean_ms": None if scored["motion_to_music_mean_ms"] is None else round(float(scored["motion_to_music_mean_ms"]), 2),
        "music_beats": int(scored["music_beats"]),
        "motion_beats": int(scored["motion_beats"]),
    }


def occupancy_fields(upper: np.ndarray, lower: np.ndarray, upper_labels, lower_labels) -> dict:
    upper_share = shares(upper, upper_labels, UPPER_K)
    lower_share = shares(lower, lower_labels, LOWER_K)
    return {
        "codes": int(len(upper)),
        "seconds": round(len(upper) * 8 / 60, 3),
        "upper_share": [round(float(value), 4) for value in upper_share],
        "lower_share": [round(float(value), 4) for value in lower_share],
        "upper_effective": round(effective(upper_share), 3),
        "lower_effective": round(effective(lower_share), 3),
        "upper_max_share": round(float(upper_share.max()), 4),
        "lower_max_share": round(float(lower_share.max()), 4),
    }


def pad_music(native: np.ndarray) -> np.ndarray:
    extended = np.concatenate([native, native[-1:]], axis=0)
    padded = np.pad(extended, ((PAD, PAD), (0, 0)))
    return np.ascontiguousarray(padded[: STOP_FRAME + 2 * PAD])


def load_models():
    import torch

    cfg = json.loads((PROJECT / "configs" / "smoke_batch01.json").read_text())
    decoder_path = resolve(PROJECT, cfg["position_decoder"]["path"])
    policy_path = resolve(PROJECT, cfg["policy"]["path"])
    require_hash(decoder_path, cfg["position_decoder"]["sha256"])
    require_hash(policy_path, cfg["policy"]["sha256"])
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
    return decoder, policy


def loader_dance(dance: np.ndarray) -> np.ndarray:
    """Root-relative body, root restored, padded by repeating the last frame to a multiple of 8."""
    dance = np.asarray(dance, dtype=np.float32).copy()
    root = dance[:, :3].copy()
    dance = dance - np.tile(root, (1, 24))
    dance[:, :3] = root
    extra = (-len(dance)) % 8
    if extra:
        dance = np.concatenate([dance, np.repeat(dance[-1:], extra, axis=0)], axis=0)
    return dance


def global_joints(dance: np.ndarray) -> np.ndarray:
    joints = dance.reshape(len(dance), 24, 3).copy()
    root = joints[:, 0].copy()
    joints = joints + root[:, None, :]
    joints[:, 0] = root
    return joints.reshape(len(dance), 72)


def encode_real(decoder, dance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import torch

    pose = torch.from_numpy(np.ascontiguousarray(dance)).unsqueeze(0).float()
    with torch.no_grad():
        quants = decoder.encode(pose)
    upper = quants[0][0].numpy()[0].astype(np.int64)
    lower = quants[1][0].numpy()[0].astype(np.int64)
    if len(upper) != len(dance) // 8 or len(lower) != len(upper):
        raise RuntimeError(f"Encoded length {len(upper)} does not match {len(dance) // 8}")
    return upper, lower


def generate_one(policy, decoder, music: np.ndarray, start: list[int], seed: int):
    """Stochastic sample with the released forward windows. One init code plus 150 steps."""
    import torch

    padded = torch.from_numpy(pad_music(music[:, :55])).unsqueeze(0).float()
    stride = policy.music_sample_size
    cond = padded[:, stride:]
    steps = (STOP_FRAME - START_FRAME) // stride
    block_size = policy.get_block_size() - 1
    padding = policy.padding_size
    block_shift = block_size
    x_up = torch.tensor([[int(start[0])]], dtype=torch.long)
    x_down = torch.tensor([[int(start[1])]], dtype=torch.long)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    with torch.no_grad():
        for k in range(steps):
            x_cond_up = x_up if x_up.size(1) <= block_size else x_up[:, -(block_shift + (k - block_size - 1) % (block_size - block_shift + 1)):]
            x_cond_down = x_down if x_down.size(1) <= block_size else x_down[:, -(block_shift + (k - block_size - 1) % (block_size - block_shift + 1)):]
            if k < block_size:
                cond_input = cond[:, :(k + 1 + padding * 2) * stride]
            else:
                left = (k + 1) * stride - (block_shift + (k - block_size - 1) % (block_size - block_shift + 1)) * stride
                cond_input = cond[:, left:(k + 1 + padding * 2) * stride]
            logits, _ = policy.forward((x_cond_up, x_cond_down), cond_input)
            logit_up, logit_down = logits
            x_up = torch.cat((x_up, torch.multinomial(torch.softmax(logit_up[:, -1, :], dim=-1), 1, generator=generator)), dim=1)
            x_down = torch.cat((x_down, torch.multinomial(torch.softmax(logit_down[:, -1, :], dim=-1), 1, generator=generator)), dim=1)
            if (k + 1) % 25 == 0 or k + 1 == steps:
                print(f"  step {k + 1}/{steps}", flush=True)
    upper = x_up.numpy()[0].astype(np.int64)
    lower = x_down.numpy()[0].astype(np.int64)
    if len(upper) != steps + 1:
        raise RuntimeError(f"Unexpected code length {len(upper)}")
    with torch.no_grad():
        raw = decoder.decode(([torch.tensor(upper).view(1, -1)], [torch.tensor(lower).view(1, -1)])).detach().cpu().numpy()[0]
    if raw.shape != (STOP_FRAME, 72):
        raise RuntimeError(f"Decoded shape {raw.shape}")
    return upper, lower, raw


def study_row(kind: str, song: dict, upper, lower, event_upper, event_lower, upper_labels, lower_labels, events, music_events, scored) -> dict:
    upper_events = event_group_stats(events, music_events, event_upper, upper_labels, UPPER_K)
    lower_events = event_group_stats(events, music_events, event_lower, lower_labels, LOWER_K)
    return {
        "kind": kind,
        "song": song["song_id"],
        "split": song["split"],
        "genre": song["genre_code"],
        **occupancy_fields(upper, lower, upper_labels, lower_labels),
        **timing_fields(scored),
        "upper_event_counts": upper_events["counts"],
        "upper_event_distance_ms": upper_events["mean_distance_ms"],
        "upper_event_gaussian": upper_events["mean_gaussian"],
        "lower_event_counts": lower_events["counts"],
        "lower_event_distance_ms": lower_events["mean_distance_ms"],
        "lower_event_gaussian": lower_events["mean_gaussian"],
    }


def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        keys.add((row["kind"], row["song"], tuple(row.get("start") or []), row.get("draw")))
    return keys


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(np.mean(values)), 4)


def pooled_event_table(rows: list[dict], branch: str) -> list[dict]:
    table = []
    for group in range(UPPER_K if branch == "upper" else LOWER_K):
        counts = np.array([row[f"{branch}_event_counts"][group] for row in rows], dtype=float)
        distances = []
        credits = []
        for row, count in zip(rows, counts):
            distance = row[f"{branch}_event_distance_ms"][group]
            credit = row[f"{branch}_event_gaussian"][group]
            if count and distance is not None:
                distances.append(distance * count)
                credits.append(credit * count)
        total = float(counts.sum())
        table.append({
            "group": group + 1,
            "motion_events": int(total),
            "mean_distance_ms": None if total == 0 else round(float(np.sum(distances) / total), 2),
            "mean_gaussian": None if total == 0 else round(float(np.sum(credits) / total), 4),
            "share_of_events": None if total == 0 else round(total / sum(item[f"{branch}_event_counts"][g] for item in rows for g in range(len(item[f"{branch}_event_counts"]))), 4),
        })
    return table


def draw_bars(real_rows: list[dict], generated_rows: list[dict], path: Path) -> None:
    label = font(16)
    small = font(13)
    image = Image.new("RGB", (980, 460), (18, 18, 22))
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), "Share of codes in each movement group", fill=(230, 230, 230), font=label)
    draw.text((16, 36), "Filled bars average the 10 recorded dances. Outlines average the frozen-policy samples.", fill=(180, 180, 180), font=small)
    for panel, branch in enumerate(("upper", "lower")):
        origin = 48 + panel * 470
        draw.text((origin, 68), branch, fill=(230, 230, 230), font=label)
        real = np.mean([row[f"{branch}_share"] for row in real_rows], axis=0)
        generated = np.mean([row[f"{branch}_share"] for row in generated_rows], axis=0)
        peak = max(float(real.max()), float(generated.max()), 0.05)
        base = 360
        for group in range(len(real)):
            x = origin + group * 78
            color = COLORS[group % len(COLORS)]
            real_h = 230 * float(real[group]) / peak
            gen_h = 230 * float(generated[group]) / peak
            draw.rectangle((x, base - real_h, x + 22, base), fill=color)
            draw.rectangle((x + 28, base - gen_h, x + 50, base), outline=color, width=2)
            draw.text((x, base + 8), str(group + 1), fill=color, font=small)
            draw.text((x, base + 28), f"{100 * real[group]:.0f}/{100 * generated[group]:.0f}", fill=(170, 170, 170), font=small)
        draw.text((origin, 420), "numbers are real % / generated %", fill=(160, 160, 160), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def draw_timing(upper_table: list[dict], lower_table: list[dict], path: Path) -> None:
    label = font(16)
    small = font(13)
    image = Image.new("RGB", (980, 420), (18, 18, 22))
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), "Nearest music beat for motion events in each group", fill=(230, 230, 230), font=label)
    draw.text((16, 36), "Frozen-policy samples only. Bar height is mean distance in milliseconds. Lower is closer.", fill=(180, 180, 180), font=small)
    for panel, table in enumerate((upper_table, lower_table)):
        origin = 48 + panel * 470
        title = "upper" if panel == 0 else "lower"
        draw.text((origin, 68), title, fill=(230, 230, 230), font=label)
        heights = [row["mean_distance_ms"] or 0 for row in table]
        peak = max(max(heights), 1)
        base = 330
        for row in table:
            x = origin + (row["group"] - 1) * 78
            color = COLORS[(row["group"] - 1) % len(COLORS)]
            value = row["mean_distance_ms"] or 0
            draw.rectangle((x, base - 200 * value / peak, x + 36, base), fill=color)
            draw.text((x, base + 8), str(row["group"]), fill=color, font=small)
            draw.text((x, base + 28), "n/a" if row["mean_distance_ms"] is None else f"{row['mean_distance_ms']:.0f}", fill=(200, 200, 200), font=small)
        draw.text((origin, 390), "mean milliseconds to the nearest music beat", fill=(160, 160, 160), font=small)
    image.save(path)


def aggregate(rows: list[dict]) -> dict:
    real = [row for row in rows if row["kind"] == "real"]
    generated = [row for row in rows if row["kind"] == "generated"]
    def collect_means(subset, key):
        return mean([row[key] for row in subset])
    by_split = {}
    for split in ("adaptation", "validation", "test"):
        subset = [row for row in generated if row["split"] == split]
        by_split[split] = {
            "dances": len(subset),
            "bas": collect_means(subset, "bas"),
            "precision_100ms": collect_means(subset, "precision_100ms"),
            "f1_100ms": collect_means(subset, "f1_100ms"),
            "music_to_motion_mean_ms": collect_means(subset, "music_to_motion_mean_ms"),
            "upper_effective": collect_means(subset, "upper_effective"),
            "lower_effective": collect_means(subset, "lower_effective"),
            "upper_max_share": collect_means(subset, "upper_max_share"),
            "lower_max_share": collect_means(subset, "lower_max_share"),
        }
    return {
        "real_dances": len(real),
        "generated_dances": len(generated),
        "real_upper_effective": collect_means(real, "upper_effective"),
        "real_lower_effective": collect_means(real, "lower_effective"),
        "real_upper_max_share": collect_means(real, "upper_max_share"),
        "real_lower_max_share": collect_means(real, "lower_max_share"),
        "generated_upper_effective": collect_means(generated, "upper_effective"),
        "generated_lower_effective": collect_means(generated, "lower_effective"),
        "generated_upper_max_share": collect_means(generated, "upper_max_share"),
        "generated_lower_max_share": collect_means(generated, "lower_max_share"),
        "generated_bas": collect_means(generated, "bas"),
        "generated_precision_100ms": collect_means(generated, "precision_100ms"),
        "generated_f1_100ms": collect_means(generated, "f1_100ms"),
        "generated_music_to_motion_mean_ms": collect_means(generated, "music_to_motion_mean_ms"),
        "by_split": by_split,
        "generated_upper_events": pooled_event_table(generated, "upper"),
        "generated_lower_events": pooled_event_table(generated, "lower"),
        "real_upper_mean_share": np.mean([row["upper_share"] for row in real], axis=0).round(4).tolist() if real else [],
        "generated_upper_mean_share": np.mean([row["upper_share"] for row in generated], axis=0).round(4).tolist() if generated else [],
        "real_lower_mean_share": np.mean([row["lower_share"] for row in real], axis=0).round(4).tolist() if real else [],
        "generated_lower_mean_share": np.mean([row["lower_share"] for row in generated], axis=0).round(4).tolist() if generated else [],
    }


def write_report(rows: list[dict]) -> None:
    real = [row for row in rows if row["kind"] == "real"]
    generated = [row for row in rows if row["kind"] == "generated"]
    summary = aggregate(rows)
    summary["protocol"] = {
        "groups": "Upper and lower codebook clusters saved in runs/movement_groups/mHO5/groups.npz. Four groups each. Group 1 is the largest group in the real mHO5 phrase, not a ranked dance style.",
        "real": "Recorded dance, complete 8-frame codes only. Timing uses the stored joint positions and the music-beat column.",
        "generated": "Frozen CrossCondGPT2MW, temperature 1, stochastic. Two fixed starts, two draws, seeds 10703 + 100*song + 10*start + draw. Music is padded as in the midpoint runner. Scoring is frames [8, 1208).",
        "draws_are_new": "These are not the midpoint evaluation draws, so the averages are not expected to match the committed frozen test mean of 0.199 BAS and 0.328 F1.",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    if real and generated:
        draw_bars(real, generated, OUTPUT / "occupancy.png")
        draw_timing(summary["generated_upper_events"], summary["generated_lower_events"], OUTPUT / "beat_by_group.png")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-generated", type=int, default=40)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT / "dances.jsonl"
    if args.report_only:
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        write_report(rows)
        return

    labels = np.load(LABELS)
    upper_labels = labels["upper_labels"].astype(np.int64)
    lower_labels = labels["lower_labels"].astype(np.int64)
    if upper_labels.shape != (512,) or lower_labels.shape != (512,):
        raise SystemExit("Saved group labels are not one label per codebook entry")
    if int(upper_labels.max()) + 1 != UPPER_K or int(lower_labels.max()) + 1 != LOWER_K:
        raise SystemExit("Saved groups are not four and four")

    songs = load_split()
    missing = [song["song_id"] for song in songs if not song["path"].exists()]
    if missing:
        raise SystemExit(f"Missing motion records: {missing}")

    print("loading models", flush=True)
    decoder, policy = load_models()
    finished = done_keys(log_path)
    generated_done = 0
    with log_path.open("a", encoding="utf-8", newline="\n") as log:
        for song_index, song in enumerate(songs):
            record = json.loads(song["path"].read_text())
            if record.get("id") != song["record_id"]:
                raise SystemExit(f"Record id mismatch for {song['song_id']}")
            dance = np.asarray(record["dance_array"], dtype=np.float32)
            music = np.asarray(record["music_array"], dtype=np.float32)
            if dance.ndim != 2 or dance.shape[1] != 72 or music.shape[1] != 438:
                raise SystemExit(f"Unexpected arrays for {song['song_id']}: {dance.shape} {music.shape}")
            if len(music) < STOP_FRAME:
                raise SystemExit(f"{song['song_id']} music is shorter than the scoring window")
            real_key = ("real", song["song_id"], (), None)
            if real_key not in finished:
                prepared = loader_dance(dance)
                upper, lower = encode_real(decoder, prepared)
                stop = (len(dance) // 8) * 8
                upper, lower = upper[: stop // 8], lower[: stop // 8]
                events = motion_events(global_joints(prepared[:stop]))
                music_events = np.flatnonzero(music[:stop, 53] > 0.5).astype(np.int64)
                scored = score_events(np.flatnonzero(music[:, 53] > 0.5), events, 0, stop)
                row = study_row("real", song, upper, lower, upper, lower, upper_labels, lower_labels, events, music_events, scored)
                row["start"] = None
                row["draw"] = None
                row["seed"] = None
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps({"real": song["song_id"], "upper_effective": row["upper_effective"], "bas": row["bas"]}), flush=True)
            if generated_done >= args.max_generated:
                continue
            for start_index, start in enumerate([[436, 289], [179, 387]]):
                for draw in range(DRAWS):
                    if generated_done >= args.max_generated:
                        break
                    key = ("generated", song["song_id"], tuple(start), draw)
                    if key in finished:
                        generated_done += 1
                        continue
                    seed = BASE_SEED + 100 * song_index + 10 * start_index + draw
                    print(f"generating {song['song_id']} start {start_index} draw {draw}", flush=True)
                    upper, lower, raw = generate_one(policy, decoder, music, start, seed)
                    scored_upper = upper[1:]
                    scored_lower = lower[1:]
                    scored = score_motion(raw, music[:, 53].astype(np.int64), START_FRAME, STOP_FRAME)
                    events = np.asarray(scored["motion_events"], dtype=np.int64)
                    music_events = np.asarray(scored["music_events"], dtype=np.int64)
                    row = study_row(
                        "generated", song, scored_upper, scored_lower, upper, lower, upper_labels, lower_labels,
                        events, music_events, scored,
                    )
                    row["start"] = start
                    row["draw"] = draw
                    row["seed"] = seed
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    generated_done += 1
                    print(json.dumps({
                        "generated": song["song_id"], "draw": draw, "bas": row["bas"],
                        "precision_100ms": row["precision_100ms"],
                        "upper_effective": row["upper_effective"],
                    }), flush=True)
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    write_report(rows)


if __name__ == "__main__":
    main()
