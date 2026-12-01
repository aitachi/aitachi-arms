import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import cv2
import numpy as np
import pyarrow.parquet as pq

RAW = Path("/root/piper_aligned_20261130_fuhJUM")
OUTPUT = Path(__file__).resolve().parent / "dataset"
HORIZON = 10
TASK = "Find the brown block and place it in the white bowl."
RECIPES = [
    ("baseline", 1.00, 0, 1.00, 1.00, 0, 0, 0.0),
    ("exposure_down", 1.00, -8, 1.00, 1.00, 0, 0, 0.0),
    ("exposure_up", 1.00, 8, 1.00, 1.00, 0, 0, 0.0),
    ("contrast_down", 0.90, 0, 1.00, 1.00, 0, 0, 0.0),
    ("contrast_up", 1.10, 0, 1.00, 1.00, 0, 0, 0.0),
    ("warm", 1.00, 0, 0.98, 1.035, 0, 0, 0.0),
    ("cool", 1.00, 0, 1.035, 0.98, 0, 0, 0.0),
    ("mild_blur", 1.00, 0, 1.00, 1.00, 0, 0, 0.65),
    ("crop_offset_left", 1.00, 0, 1.00, 1.00, -2, 1, 0.0),
    ("crop_offset_right", 1.00, 0, 1.00, 1.00, 2, -1, 0.0),
]


def load_image(episode, relative):
    path = episode / relative
    assert path.is_file() and path.resolve().is_relative_to(episode.resolve()), path
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert frame is not None and frame.shape == (480, 640, 3), path
    scaled = cv2.resize(frame, (224, 168), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(scaled, 28, 28, 0, 0, cv2.BORDER_CONSTANT)


def encode(frame, recipe):
    _, contrast, offset, blue, red, dx, dy, blur = recipe
    if (contrast, offset, blue, red) != (1.0, 0, 1.0, 1.0):
        gains = np.array([blue, 1.0, red], dtype=np.float32)
        content = np.clip(((frame[28:-28].astype(np.float32) - 127.5) * contrast + 127.5 + offset) * gains, 0, 255)
        frame = frame.copy()
        frame[28:-28] = content.astype(np.uint8)
    if dx or dy:
        frame = cv2.warpAffine(frame, np.float32([[1, 0, dx], [0, 1, dy]]), (224, 224),
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    if blur:
        frame = cv2.GaussianBlur(frame, (3, 3), blur)
    ok, payload = cv2.imencode(".jpg", frame, (cv2.IMWRITE_JPEG_QUALITY, 94))
    assert ok
    return payload.tobytes()


def audit(episode):
    manifest = json.loads((episode / "manifest.json").read_text())
    quality = json.loads((episode / "quality_report.json").read_text())
    assert manifest["complete"] and manifest["task"] == TASK and manifest["sample_fps"] == 20
    raw = [json.loads(line) for line in (episode / "samples.jsonl").read_text().splitlines()]
    frame_map = pq.read_table(episode / "training_frame_map.parquet").to_pylist()
    data = pq.read_table(episode / "lerobot_v3/data/chunk-000/file-000.parquet").to_pylist()
    assert len(raw) == quality["samples"]
    assert len(frame_map) == len(data) == quality["exported_training_frames"]
    state, action, segments, indices, source_ns, skew = [], [], [], [], [], []
    for mapping, row in zip(frame_map, data, strict=True):
        source = raw[mapping["source_sample_index"]]
        assert source["sample_index"] == mapping["source_sample_index"] and source["valid_for_training"]
        assert source["task"] == TASK and source["monotonic_ns"] == mapping["source_monotonic_ns"]
        assert row["episode_index"] == mapping["episode_index"] and row["frame_index"] == mapping["frame_index"]
        np.testing.assert_allclose(source["state"], row["observation.state"], atol=3e-7, rtol=0)
        np.testing.assert_allclose(source["action"], row["action"], atol=3e-7, rtol=0)
        state.append(row["observation.state"])
        action.append(row["action"])
        segments.append(mapping["episode_index"])
        indices.append(mapping["source_sample_index"])
        source_ns.append(int(mapping["source_monotonic_ns"]))
        skew.append(source["camera_skew_ms"])
    state = np.array(state, np.float32)
    action = np.array(action, np.float32)
    segments, indices, source_ns = map(np.array, (segments, indices, source_ns))
    assert np.isfinite(state).all() and np.isfinite(action).all()
    assert np.all(np.diff(indices) > 0) and np.all(np.diff(source_ns) > 0)
    lengths = np.unique(segments, return_counts=True)[1]
    same_run = segments[1:] == segments[:-1]
    gaps = np.diff(source_ns)[same_run] / 1e6
    windows = np.where(segments[:len(segments) - HORIZON + 1] == segments[HORIZON - 1:])[0]
    metrics = {
        "id": episode.name, "raw_rows": len(raw), "valid_rows": len(data),
        "segments": lengths.tolist(), "horizon_10_windows": len(windows),
        "source_time_ms_p50_p95_max": np.quantile(gaps, [0.5, 0.95, 1.0]).round(3).tolist(),
        "camera_skew_ms_p50_p95_max": np.quantile(skew, [0.5, 0.95, 1.0]).round(3).tolist(),
        "action_min": action.min(0).tolist(), "action_max": action.max(0).tolist(),
        "success_annotation": manifest["success_annotation"],
        "quality_flags": quality["missing_reasons"],
    }
    return frame_map, (state, action, segments, indices, source_ns, windows), metrics


def build_episode(episode, inputs):
    frame_map, arrays, metrics = inputs
    folder = OUTPUT / episode.name
    folder.mkdir(exist_ok=True)
    keys = ("state", "action", "segment", "source_index", "source_ns", "window_starts")
    np.savez(folder / "labels.npz", **dict(zip(keys, arrays, strict=True)))
    metrics["labels_sha256"] = hashlib.sha256((folder / "labels.npz").read_bytes()).hexdigest()

    # Write each copy transactionally and keep the row index identical to the
    # canonical float32 labels and source-frame map.
    with sqlite3.connect(folder / "rgb.sqlite3.part") as db:
        db.execute("CREATE TABLE rgb(variant INTEGER, frame INTEGER, base BLOB, wrist BLOB, PRIMARY KEY(variant, frame)) WITHOUT ROWID")
        rows = []
        for i, mapping in enumerate(frame_map):
            base = load_image(episode, mapping["image"])
            wrist = load_image(episode, mapping["wrist_image"])
            rows.extend((v, i, encode(base, r), encode(wrist, r)) for v, r in enumerate(RECIPES))
            if len(rows) >= 160:
                db.executemany("INSERT INTO rgb VALUES (?, ?, ?, ?)", rows)
                rows.clear()
        db.executemany("INSERT INTO rgb VALUES (?, ?, ?, ?)", rows)
        counts = dict(db.execute("SELECT variant, count(*) FROM rgb GROUP BY variant"))
        assert counts == dict.fromkeys(range(len(RECIPES)), len(frame_map)), counts
        assert db.execute("PRAGMA quick_check").fetchone() == ("ok",)
    (folder / "rgb.sqlite3.part").replace(folder / "rgb.sqlite3")
    return metrics


def main():
    cv2.setNumThreads(2)
    OUTPUT.mkdir(exist_ok=True)
    reports = []
    sheet = []
    variants = []
    episodes = sorted(episode for episode in RAW.iterdir() if (episode / "manifest.json").is_file())
    assert len(episodes) == 4
    for episode in episodes:
        inputs = audit(episode)
        sample_map = inputs[0]
        for camera in ("image", "wrist_image"):
            panels = [cv2.resize(load_image(episode, sample_map[int(q * (len(sample_map) - 1))][camera]), (176, 176))
                      for q in (0, .20, .40, .60, .80, .94, 1.0)]
            for i, panel in enumerate(panels):
                cv2.putText(panel, f"{episode.name[-10:]} {camera[0]} {i}", (5, 15),
                            cv2.FONT_HERSHEY_SIMPLEX, .36, (255, 255, 255), 1, cv2.LINE_AA)
            sheet.append(np.hstack(panels))
        report = build_episode(episode, inputs)
        print(json.dumps(report), flush=True)
        reports.append(report)
        variants.extend({"source_id": episode.name, "variant": i, "recipe": r[0],
                         "rows": report["valid_rows"], "group": episode.name}
                        for i, r in enumerate(RECIPES))
    assert len(variants) == 40
    assert cv2.imwrite(str(OUTPUT / "contact-sheet.jpg"), np.vstack(sheet))
    info = {"task": TASK, "fps": 20, "action_horizon": HORIZON,
            "variants": variants, "recipes": [list(r) for r in RECIPES],
            "recordings": reports, "new_independent_trajectories": 0,
            "actions": "absolute J1-J6 in radians and gripper opening in meters"}
    (OUTPUT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print("DATASET PASS: 40 variants, 4 independent sources", flush=True)


if __name__ == "__main__":
    main()
