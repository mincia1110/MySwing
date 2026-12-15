"""Build MySwing's baseball subset from the official Penn_Action.tar.gz archive."""

import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def read_labels(archive):
    selected = {}
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as tar:
        for item in tar:
            match = re.fullmatch(r"Penn_Action/labels/(\d+)\.mat", item.name)
            if not match or not item.isfile():
                continue
            raw = tar.extractfile(item).read()
            label = loadmat(io.BytesIO(raw), squeeze_me=True)
            if str(label["action"]).strip() == "baseball_swing":
                selected[match[1]] = (raw, label)
    if not selected:
        raise ValueError("Archive contains no baseball_swing labels")
    return selected


def pack_clip(folder, clip_id, label, output):
    files = sorted(folder.glob("*.jpg"))
    count = int(label["nframes"])
    if [f.name for f in files] != [f"{i:06}.jpg" for i in range(1, count + 1)]:
        raise ValueError(f"{clip_id}: missing or misnumbered source frames")
    visibility = label["visibility"]
    for key in ("x", "y", "visibility"):
        if label[key].shape != (count, 13):
            raise ValueError(f"{clip_id}: unexpected {key} shape")
    target = output / "media" / f"{clip_id}.avi"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "30",
            "-start_number",
            "1",
            "-i",
            str(folder / "%06d.jpg"),
            "-c:v",
            "copy",
            str(target),
        ],
        check=True,
    )
    video = cv2.VideoCapture(str(target))
    decoded = 0
    try:
        while video.read()[0]:
            decoded += 1
    finally:
        video.release()
    if decoded != count:
        raise ValueError(f"{clip_id}: decoded {decoded} of {count} frames")
    return {
        "clip_id": clip_id,
        "action": "baseball_swing",
        "frames": count,
        "source_split_code": int(label["train"]),
        "view": str(label["pose"]),
        "media": f"media/{clip_id}.avi",
        "label": f"source_labels/{clip_id}.mat",
        "media_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "label_sha256": hashlib.sha256(
            (output / "source_labels" / f"{clip_id}.mat").read_bytes()
        ).hexdigest(),
        "both_ankles_visible_frames": int(np.all(visibility[:, 11:13] != 0, axis=1).sum()),
        "source_fps": None,
        "playback_fps": 30,
    }


def read_phases(phase_archive):
    phases = {}
    with zipfile.ZipFile(phase_archive) as archive:
        for name in archive.namelist():
            match = re.fullmatch(r"penn_action_labels/(train|val)/baseball_swing/(\d+)\.npy", name)
            if match:
                values = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
                if match[2] in phases or values.ndim != 1:
                    raise ValueError(f"Invalid phase record {name}")
                if not np.array_equal(np.unique(values), [0, 1, 2]) or np.any(
                    np.diff(values.astype(int)) < 0
                ):
                    raise ValueError(f"Unexpected phase order in {name}")
                phases[match[2]] = (match[1], values)
    if not phases:
        raise ValueError("No baseball swing phases in ZIP")
    return phases


def build(archive, phase_archive, output):
    phases = read_phases(phase_archive)
    selected = read_labels(archive)
    records = []
    for subdir in ("media", "source_labels"):
        (output / subdir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as tar:
            for item in tar:
                match = re.fullmatch(r"Penn_Action/frames/(\d+)/(\d{6}\.jpg)", item.name)
                if not match or match[1] not in selected or not item.isfile():
                    continue
                folder = root / match[1]
                folder.mkdir(exist_ok=True)
                (folder / match[2]).write_bytes(tar.extractfile(item).read())
        for clip_id, (raw, label) in sorted(selected.items()):
            (output / "source_labels" / f"{clip_id}.mat").write_bytes(raw)
            record = pack_clip(root / clip_id, clip_id, label, output)
            record["phase_status"] = "unavailable"
            if clip_id in phases:
                split, values = phases[clip_id]
                record["phase_label_frames"] = len(values)
                record["phase_split"] = split
                if len(values) == record["frames"]:
                    record["phase_status"] = "matched"
                    record["phase_1_start"] = int(np.flatnonzero(values == 1)[0])
                    record["phase_2_start"] = int(np.flatnonzero(values == 2)[0])
                else:
                    record["phase_status"] = "length_mismatch"
            records.append(record)
    write_jsonl(output / "manifest.jsonl", records)
    print(f"{len(records)} clips, {sum(row['frames'] for row in records)} verified frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("phase_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archive, args.phase_archive, args.output)
