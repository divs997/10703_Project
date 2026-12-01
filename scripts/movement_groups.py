"""Group the frozen position codebook and paint the dances we already have.

Upper and lower codes are grouped separately. A group is a cluster of codebook
vectors, not a claim about the correct dance taxonomy. The real mHO5 phrase and
the saved 20-second top-1 dance are labeled with the same groups.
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

from scripts.representation_probe import (
    as_easy,
    codebook_vectors,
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

OUTPUT = PROJECT / "runs" / "movement_groups" / "mHO5"
GENERATED = PROJECT / "runs" / "show" / "mHO5" / "generated_codes.npz"
UPPER_JOINTS = (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)
LOWER_JOINTS = (0, 1, 2, 4, 5, 7, 8, 10, 11)
COLORS = (
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
    (140, 140, 140),
)


def kmeans(vectors: np.ndarray, k: int, seed: int, steps: int = 40):
    rng = np.random.default_rng(seed)
    count = len(vectors)
    first = int(rng.integers(count))
    centers = [vectors[first]]
    for _ in range(1, k):
        current = np.stack(centers)
        distance = np.linalg.norm(vectors[:, None, :] - current[None, :, :], axis=2)
        nearest = np.min(distance, axis=1) ** 2
        total = float(nearest.sum())
        if total <= 0:
            centers.append(vectors[int(rng.integers(count))])
            continue
        pick = int(rng.choice(count, p=nearest / total))
        centers.append(vectors[pick])
    centers = np.stack(centers).astype(np.float64)
    labels = np.zeros(count, dtype=int)
    for _ in range(steps):
        distance = np.linalg.norm(vectors[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(distance, axis=1).astype(int)
        for group in range(k):
            members = vectors[labels == group]
            if len(members):
                centers[group] = members.mean(axis=0)
            else:
                centers[group] = vectors[int(rng.integers(count))]
    distance = np.linalg.norm(vectors[:, None, :] - centers[None, :, :], axis=2)
    labels = np.argmin(distance, axis=1).astype(int)
    inertia = float(np.mean(np.min(distance, axis=1) ** 2))
    return labels, centers, inertia


def choose_groups(vectors: np.ndarray) -> dict:
    """Pick a small k from the bend in the inertia curve, then keep that fit."""
    curve = []
    fits = {}
    for k in range(2, 9):
        best = None
        for seed in range(5):
            labels, centers, inertia = kmeans(vectors, k, seed)
            if best is None or inertia < best[0]:
                best = (inertia, labels, centers)
        fits[k] = best
        curve.append({"k": k, "mean_squared_distance": round(best[0], 6)})
    ks = np.array([row["k"] for row in curve], dtype=float)
    values = np.array([row["mean_squared_distance"] for row in curve], dtype=float)
    span_k = max(float(ks[-1] - ks[0]), 1.0)
    span_v = max(float(values[0] - values[-1]), 1e-8)
    start = np.array([0.0, 1.0])
    end = np.array([1.0, 0.0])
    line = end - start
    bend = []
    for k, value in zip(ks, values):
        point = np.array([(k - ks[0]) / span_k, (value - values[-1]) / span_v])
        area = abs(line[0] * (start[1] - point[1]) - line[1] * (start[0] - point[0]))
        bend.append(float(area))
    # The first and last k sit on the reference line, so the bend is interior.
    chosen = int(ks[1 + int(np.argmax(bend[1:-1]))])
    inertia, labels, centers = fits[chosen]
    return {
        "k": chosen,
        "labels": labels,
        "centers": centers,
        "inertia": inertia,
        "curve": curve,
    }


def renumber(labels: np.ndarray, primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """Largest presence in the real dance comes first, then the generated dance."""
    order = []
    for group in range(int(labels.max()) + 1):
        codes = np.flatnonzero(labels == group)
        real_hits = int(np.isin(primary, codes).sum()) if len(codes) else 0
        generated_hits = int(np.isin(secondary, codes).sum()) if len(codes) else 0
        order.append((real_hits, generated_hits, -group, group))
    order.sort(reverse=True)
    remap = {old: new for new, (_, _, _, old) in enumerate(order)}
    return np.array([remap[int(label)] for label in labels], dtype=int)


def project(vectors: np.ndarray) -> np.ndarray:
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T


def decode_isolated(decoder, upper_codes: np.ndarray, lower_codes: np.ndarray) -> np.ndarray:
    import torch

    upper = torch.tensor(np.asarray(upper_codes), dtype=torch.long).view(-1, 1)
    lower = torch.tensor(np.asarray(lower_codes), dtype=torch.long).view(-1, 1)
    with torch.no_grad():
        raw = decoder.decode(([upper], [lower])).detach().cpu().numpy()
    return raw.reshape(len(upper_codes), raw.shape[1], 24, 3)


def pair_distances(poses: np.ndarray, labels: np.ndarray, joints: tuple[int, ...]) -> dict:
    count = len(poses)
    flat = poses[:, :, joints, :].reshape(count, -1)
    distance = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=2) / np.sqrt(flat.shape[1])
    within = []
    across = []
    for left in range(count):
        for right in range(left + 1, count):
            bucket = within if labels[left] == labels[right] else across
            bucket.append(float(distance[left, right]))
    return {
        "same_group_mean_joint_rmse": None if not within else round(float(np.mean(within)), 5),
        "different_group_mean_joint_rmse": None if not across else round(float(np.mean(across)), 5),
        "same_group_pairs": len(within),
        "different_group_pairs": len(across),
    }


def font(size: int):
    for name in ("arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_pose(draw: ImageDraw.ImageDraw, pose: np.ndarray, origin: tuple[int, int], box: tuple[int, int], highlight: tuple[int, ...], color: tuple[int, int, int]) -> None:
    relative = pose - pose[:1, :]
    span = float(np.percentile(np.abs(relative[:, :2]), 99))
    span = max(span, 1e-4)
    width, height = box
    scale = 0.42 * min(width, height) / span
    points = []
    for joint in relative:
        x = origin[0] + width * 0.5 + float(joint[0]) * scale
        y = origin[1] + height * 0.55 - float(joint[1]) * scale
        points.append((x, y))
    from scripts.render_skeleton import EDGES

    highlight_set = set(highlight)
    for a, b in EDGES:
        bright = a in highlight_set or b in highlight_set
        ink = color if bright else (70, 74, 82)
        draw.line([points[a], points[b]], fill=ink, width=3 if bright else 2)
    for index, (x, y) in enumerate(points):
        ink = color if index in highlight_set else (90, 94, 102)
        radius = 3 if index in highlight_set else 2
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=ink)


def timeline(sequences: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], path: Path) -> None:
    label_font = font(16)
    small = font(13)
    cell_h = 28
    left = 168
    width = 1100
    row_gap = 8
    block_h = 36 + cell_h * 2 + row_gap + 28
    height = 48 + block_h * len(sequences) + 16
    image = Image.new("RGB", (left + width + 24, height), (18, 18, 22))
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), "Each block is one code, 8 frames, about 0.13 seconds. Same color in the upper and lower rows is not the same move.", fill=(230, 230, 230), font=label_font)
    top = 44
    for name, upper, lower, upper_groups, lower_groups in sequences:
        seconds = len(upper) * 8 / 60
        draw.text((16, top + 4), name, fill=(230, 230, 230), font=label_font)
        draw.text((16, top + 26), f"{seconds:.1f}s", fill=(180, 180, 180), font=small)
        cell_w = width / max(len(upper), 1)
        for row, (row_name, codes, groups) in enumerate((
            ("upper", upper, upper_groups),
            ("lower", lower, lower_groups),
        )):
            y = top + 8 + row * (cell_h + row_gap)
            draw.text((108, y + 6), row_name, fill=(180, 180, 180), font=small)
            for index, code in enumerate(codes):
                x0 = left + index * cell_w
                x1 = left + (index + 1) * cell_w
                color = COLORS[int(groups[int(code)]) % len(COLORS)]
                draw.rectangle((x0, y, max(x0 + 1, x1 - 1), y + cell_h), fill=color)
        axis_y = top + 8 + 2 * (cell_h + row_gap) + 4
        for second in range(int(seconds) + 1):
            x = left + second / seconds * width
            draw.line((x, axis_y, x, axis_y + 6), fill=(160, 160, 160))
            draw.text((x + 2, axis_y + 6), f"{second}s", fill=(160, 160, 160), font=small)
        top += block_h
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def occupancy(summary_rows: list[dict], path: Path) -> None:
    small = font(13)
    label_font = font(16)
    width, height = 980, 420
    image = Image.new("RGB", (width, height), (18, 18, 22))
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), "Share of the dance spent in each movement group", fill=(230, 230, 230), font=label_font)
    panels = ("upper", "lower")
    for panel_index, branch in enumerate(panels):
        rows = [row for row in summary_rows if row["branch"] == branch]
        origin_x = 40 + panel_index * 480
        draw.text((origin_x, 48), branch, fill=(230, 230, 230), font=label_font)
        max_share = max(max(row["real_share"], row["generated_share"]) for row in rows)
        max_share = max(max_share, 0.05)
        bar_w = 18
        for index, row in enumerate(rows):
            x = origin_x + index * 52
            base = 320
            real_h = 220 * row["real_share"] / max_share
            gen_h = 220 * row["generated_share"] / max_share
            color = COLORS[row["group"] % len(COLORS)]
            draw.rectangle((x, base - real_h, x + bar_w, base), fill=color)
            draw.rectangle((x + bar_w + 4, base - gen_h, x + 2 * bar_w + 4, base), outline=color, width=2)
            draw.text((x, base + 8), str(row["group"] + 1), fill=color, font=small)
        draw.text((origin_x, 348), "filled = real dance    outline = generated 20s", fill=(180, 180, 180), font=small)
    image.save(path)


def pose_sheet(examples: list[dict], distances: dict, path: Path) -> None:
    label_font = font(15)
    small = font(13)
    frame_w, frame_h = 180, 200
    columns = 3
    per_row_h = 28 + frame_h
    height = 96 + per_row_h * len(examples)
    width = 980
    image = Image.new("RGB", (width, height), (18, 18, 22))
    draw = ImageDraw.Draw(image)
    draw.text((16, 10), "One example move from each group. Highlighted joints are the half that the group describes.", fill=(230, 230, 230), font=label_font)
    upper = distances["upper"]
    lower = distances["lower"]
    draw.text(
        (16, 36),
        f"Upper-body joint distance: {upper['same_group_mean_joint_rmse']} inside a group, {upper['different_group_mean_joint_rmse']} across groups.",
        fill=(190, 190, 190),
        font=small,
    )
    draw.text(
        (16, 56),
        f"Lower-body joint distance: {lower['same_group_mean_joint_rmse']} inside a group, {lower['different_group_mean_joint_rmse']} across groups.",
        fill=(190, 190, 190),
        font=small,
    )
    for row_index, example in enumerate(examples):
        y = 88 + row_index * per_row_h
        color = COLORS[example["group"] % len(COLORS)]
        draw.text((16, y), example["caption"], fill=color, font=small)
        joints = UPPER_JOINTS if example["branch"] == "upper" else LOWER_JOINTS
        for frame_index, pose in enumerate(example["frames"]):
            draw_pose(draw, pose, (16 + frame_index * frame_w, y + 22), (frame_w, frame_h - 8), joints, color)
    image.save(path)


def codebook_map(upper_xy, lower_xy, upper_labels, lower_labels, real_upper, real_lower, generated_upper, generated_lower, path: Path) -> None:
    small = font(13)
    label_font = font(16)
    panel = 520
    image = Image.new("RGB", (panel * 2 + 20, panel + 40), (18, 18, 22))
    draw = ImageDraw.Draw(image)

    def paint(xy, labels, real_codes, generated_codes, origin, title):
        draw.text((origin + 12, 8), title, fill=(230, 230, 230), font=label_font)
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        margin = 36

        def place(point):
            x = origin + margin + (point[0] - lo[0]) / span[0] * (panel - 2 * margin)
            y = panel - margin - (point[1] - lo[1]) / span[1] * (panel - 2 * margin)
            return float(x), float(y)

        for point, label in zip(xy, labels):
            x, y = place(point)
            color = COLORS[int(label) % len(COLORS)]
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=tuple(int(c * 0.55) for c in color))
        for code in sorted(set(int(c) for c in generated_codes)):
            x, y = place(xy[code])
            color = COLORS[int(labels[code]) % len(COLORS)]
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=color)
        for code in sorted(set(int(c) for c in real_codes)):
            x, y = place(xy[code])
            color = COLORS[int(labels[code]) % len(COLORS)]
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        draw.text((origin + 12, panel + 8), "dim dot = codebook    ring = generated    filled = real dance", fill=(180, 180, 180), font=small)

    paint(upper_xy, upper_labels, real_upper, generated_upper, 0, "upper-body codes")
    paint(lower_xy, lower_labels, real_lower, generated_lower, panel + 20, "lower-body codes")
    image.save(path)


def mode(codes: np.ndarray) -> int:
    values, counts = np.unique(codes, return_counts=True)
    return int(values[int(np.argmax(counts))])


def main() -> None:
    import torch

    cfg = load_config(PROJECT / "configs" / "smoke_batch01.json")
    decoder_path = resolve(PROJECT, cfg["position_decoder"]["path"])
    require_hash(decoder_path, cfg["position_decoder"]["sha256"])
    if not GENERATED.exists():
        raise SystemExit(f"Missing generated codes at {GENERATED}")
    generated = np.load(GENERATED)
    generated_upper = generated["upper"].astype(np.int64)
    generated_lower = generated["lower"].astype(np.int64)

    print("loading decoder", flush=True)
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
    pose = torch.from_numpy(np.ascontiguousarray(dance)).unsqueeze(0).float()
    with torch.no_grad():
        quants = decoder.encode(pose.clone())
    real_upper = quants[0][0].numpy()[0].astype(np.int64)
    real_lower = quants[1][0].numpy()[0].astype(np.int64)
    upper_table, lower_table = codebook_vectors(decoder)
    print(f"encoded real dance: {len(real_upper)} codes", flush=True)

    branches = {}
    for name, table, real_codes, generated_codes in (
        ("upper", upper_table, real_upper, generated_upper),
        ("lower", lower_table, real_lower, generated_lower),
    ):
        fit = choose_groups(table)
        labels = renumber(fit["labels"], real_codes, generated_codes)
        branches[name] = {
            "table": table,
            "labels": labels,
            "k": fit["k"],
            "curve": fit["curve"],
            "real": real_codes,
            "generated": generated_codes,
        }
        print(json.dumps({"branch": name, "k": fit["k"], "curve": fit["curve"]}), flush=True)

    held_lower = mode(real_lower)
    held_upper = mode(real_upper)
    appearing_upper = np.array(sorted(set(real_upper.tolist()) | set(generated_upper.tolist())))
    appearing_lower = np.array(sorted(set(real_lower.tolist()) | set(generated_lower.tolist())))
    print(f"decoding {len(appearing_upper)} upper and {len(appearing_lower)} lower codes", flush=True)
    upper_poses = decode_isolated(decoder, appearing_upper, np.full(len(appearing_upper), held_lower))
    lower_poses = decode_isolated(decoder, np.full(len(appearing_lower), held_upper), appearing_lower)
    distances = {
        "upper": pair_distances(upper_poses, branches["upper"]["labels"][appearing_upper], UPPER_JOINTS),
        "lower": pair_distances(lower_poses, branches["lower"]["labels"][appearing_lower], LOWER_JOINTS),
        "held_partner": {"upper_code_while_comparing_lower": held_upper, "lower_code_while_comparing_upper": held_lower},
        "note": (
            "Distances compare the 8 decoded frames of codes that appear in the real dance or the generated dance. "
            "The other half of the body is held at the most common code in the real dance, so the change is the grouped half."
        ),
    }
    print(json.dumps(distances), flush=True)

    rows = []
    examples = []
    for name, poses, codes in (
        ("upper", upper_poses, appearing_upper),
        ("lower", lower_poses, appearing_lower),
    ):
        labels = branches[name]["labels"]
        table = branches[name]["table"]
        for group in range(branches[name]["k"]):
            members = np.flatnonzero(labels == group)
            real_hits = int(np.isin(branches[name]["real"], members).sum())
            generated_hits = int(np.isin(branches[name]["generated"], members).sum())
            rows.append({
                "branch": name,
                "group": group,
                "codebook_entries": int(len(members)),
                "real_steps": real_hits,
                "generated_steps": generated_hits,
                "real_share": round(real_hits / len(branches[name]["real"]), 4),
                "generated_share": round(generated_hits / len(branches[name]["generated"]), 4),
            })
            seen = codes[labels[codes] == group]
            if len(seen) == 0:
                continue
            center = table[seen].mean(axis=0)
            medoid = int(seen[int(np.argmin(np.linalg.norm(table[seen] - center, axis=1)))])
            pose_index = int(np.flatnonzero(codes == medoid)[0])
            clip = poses[pose_index]
            picks = (1, 4, 6) if clip.shape[0] > 6 else tuple(range(clip.shape[0]))
            examples.append({
                "branch": name,
                "group": group,
                "caption": f"{name} group {group + 1}   code {medoid}   real {real_hits} steps, generated {generated_hits}",
                "frames": [clip[index] for index in picks],
            })

    timeline(
        [
            ("real mHO5", real_upper, real_lower, branches["upper"]["labels"], branches["lower"]["labels"]),
            ("generated 20s", generated_upper, generated_lower, branches["upper"]["labels"], branches["lower"]["labels"]),
        ],
        OUTPUT / "timeline.png",
    )
    occupancy(rows, OUTPUT / "occupancy.png")
    pose_sheet(examples, distances, OUTPUT / "poses.png")
    codebook_map(
        project(upper_table),
        project(lower_table),
        branches["upper"]["labels"],
        branches["lower"]["labels"],
        real_upper,
        real_lower,
        generated_upper,
        generated_lower,
        OUTPUT / "codebook_map.png",
    )
    np.savez(
        OUTPUT / "groups.npz",
        upper_labels=branches["upper"]["labels"],
        lower_labels=branches["lower"]["labels"],
        real_upper=real_upper,
        real_lower=real_lower,
        generated_upper=generated_upper,
        generated_lower=generated_lower,
    )
    report = {
        "song": "mHO5",
        "what_a_group_is": (
            "Upper and lower codebooks are clustered separately by the frozen codebook vector. "
            "The number of groups is the bend in the distance curve from 2 to 8 groups. "
            "Group 1 is the group that occupies the most of the real dance. "
            "These labels describe the codes. They are not a known correct set of dance moves."
        ),
        "upper_k": branches["upper"]["k"],
        "lower_k": branches["lower"]["k"],
        "upper_curve": branches["upper"]["curve"],
        "lower_curve": branches["lower"]["curve"],
        "groups": rows,
        "motion_check": distances,
        "real_codes": int(len(real_upper)),
        "generated_codes": int(len(generated_upper)),
        "pictures": ["timeline.png", "occupancy.png", "poses.png", "codebook_map.png"],
    }
    (OUTPUT / "groups.json").write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"wrote": str(OUTPUT)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
