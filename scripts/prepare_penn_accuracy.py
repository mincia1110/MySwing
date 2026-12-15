"""Rebuild local Penn baseball videos with source-packet integrity checks.

AVI container hashes can change with FFmpeg versions even when every JPEG packet
is unchanged. Verify the pinned official archive, MAT labels and each compressed
JPEG packet, then write a LOCAL manifest with both canonical and local hashes.
No media or label redistribution is performed by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
from pathlib import Path

from scipy.io import loadmat

from scripts.build_penn_swing_dataset import pack_clip

ARCHIVE_SHA256 = "e3e41bd99deb7b3beb9785f78b209de272bb0fa60ff4432ffa88118907a797de"


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_packets(video: Path, jpegs: list[Path]) -> str:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_packets",
        "-show_data_hash",
        "sha256",
        "-show_entries",
        "packet=data_hash",
        "-of",
        "json",
        str(video),
    ]
    packets = json.loads(subprocess.check_output(command))["packets"]
    expected = [sha256(frame) for frame in jpegs]
    actual = [p["data_hash"].split(":", 1)[1].lower() for p in packets]
    if actual != expected:
        raise ValueError(f"{video.name}: video packets differ from source JPEGs")
    return hashlib.sha256("\n".join(expected).encode()).hexdigest()


def prepare(archive: Path, manifest: Path, output: Path) -> None:
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Official archive SHA-256 mismatch")
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    selected = {r["clip_id"] for r in rows}
    if len(selected) != len(rows) or any(not re.fullmatch(r"\d{4}", cid) for cid in selected):
        raise ValueError("Manifest must contain unique four-digit clip IDs")
    if any(
        row.get("label") != f"source_labels/{row['clip_id']}.mat"
        or row.get("media") != f"media/{row['clip_id']}.avi"
        for row in rows
    ):
        raise ValueError("Manifest media/label paths must follow the canonical Penn subset layout")
    for folder in ["frames", "media", "source_labels"]:
        (output / folder).mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as tar:
        for member in tar:
            frame = re.fullmatch(r"Penn_Action/frames/(\d+)/(\d{6}\.jpg)", member.name)
            label = re.fullmatch(r"Penn_Action/labels/(\d+)\.mat", member.name)
            target = None
            if frame and frame[1] in selected and member.isfile():
                target = output / "frames" / frame[1] / frame[2]
            elif label and label[1] in selected and member.isfile():
                target = output / "source_labels" / f"{label[1]}.mat"
            if target is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = tar.extractfile(member)
                assert stream is not None
                target.write_bytes(stream.read())
    results = []
    for number, row in enumerate(rows, 1):
        cid = row["clip_id"]
        label = output / row["label"]
        if sha256(label) != row["label_sha256"]:
            raise ValueError(f"{cid}: MAT label SHA-256 mismatch")
        packed = pack_clip(output / "frames" / cid, cid, loadmat(label, squeeze_me=True), output)
        if packed["frames"] != row["frames"]:
            raise ValueError(f"{cid}: frame count mismatch")
        source_hash = verify_packets(
            output / packed["media"], sorted((output / "frames" / cid).glob("*.jpg"))
        )
        results.append(
            {
                **row,
                "canonical_media_sha256": row["media_sha256"],
                "media_sha256": packed["media_sha256"],
                "source_jpeg_sequence_sha256": source_hash,
            }
        )
        if number % 25 == 0:
            print(f"Verified original JPEG packets: {number}/{len(rows)}", flush=True)
    (output / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results))
    (output / "preparation.json").write_text(
        json.dumps(
            {
                "archive_sha256": ARCHIVE_SHA256,
                "canonical_manifest_sha256": sha256(manifest),
                "local_manifest_sha256": sha256(output / "manifest.jsonl"),
                "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[
                    0
                ],
                "clips": len(results),
                "source_frames": sum(row["frames"] for row in results),
                "all_compressed_jpeg_packets_verified": True,
                "source_fps_known": False,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Prepared {len(results)} clips at {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=Path("datasets/penn_action_baseball/manifest.jsonl")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.manifest, args.output)


if __name__ == "__main__":
    main()
