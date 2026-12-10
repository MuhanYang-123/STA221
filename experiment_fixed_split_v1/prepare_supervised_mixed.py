"""Prepare a fixed video-ID 100/100/100 paired TIFF manifest.

Shared scene/animal relationships between video files have not been supplied.
The guaranteed separation is by complete video ID, not by animal or scene.
Normalization uses only noisy training videos; original/validation targets
are never used to fit the scale. Raw input and target share that same scale.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from paired_tiff_utils import discover, inspect
from fixed_split_plan import split_for, noise_group, NOISE_LAYOUTS


def fingerprint(path):
    path = Path(path)
    st = path.stat()
    return dict(path=str(path.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns)


def stable_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def prepare(original_root, noisy_root, output, noise_layout, seed=42):
    originals = discover(Path(original_root))
    if noise_layout not in NOISE_LAYOUTS:
        raise ValueError("Noise layout must be explicitly selected")
    assignment = {number: split_for(number) for number in originals}
    records = []
    for number, original in sorted(originals.items()):
        group = noise_group(number, noise_layout)
        noisy = Path(noisy_root)/f"group_{group}"/f"{original.stem}_pg.tif"
        records.append(dict(video=number, group=group, split=assignment[number],
                            original=fingerprint(original), noisy=fingerprint(noisy)))
    output = Path(output)
    manifest_path = output/"data_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        current = [{k: r[k] for k in ("video", "group", "split", "original", "noisy")}
                   for r in old["videos"]]
        if old["seed"] != seed or old["noise_layout"] != noise_layout or current != records:
            raise ValueError("Existing manifest differs from requested split/data; use a new output directory")
        print("Reusing verified manifest:", manifest_path, flush=True)
        return old
    histogram = np.zeros(65536, dtype=np.int64)
    for row in records:
        with tifffile.TiffFile(row["original"]["path"]) as clean, \
                tifffile.TiffFile(row["noisy"]["path"]) as noisy:
            shape = inspect(clean)
            if inspect(noisy) != shape or len(clean.pages) != len(noisy.pages):
                raise ValueError(f"Unpaired TIFF dimensions: video {row['video']}")
            row["shape"] = [len(clean.pages), *shape]
            if row["split"] == "train":
                indices = sorted({0, len(noisy.pages)//2, len(noisy.pages)-1})
                for index in indices:
                    pixels = noisy.pages[index].asarray()
                    histogram += np.bincount(pixels.reshape(-1), minlength=65536)
        if row["video"] % 25 == 0:
            print(f"Checked {row['video']}/300 video pairs", flush=True)
    cumulative = histogram.cumsum()
    scale = int(np.searchsorted(cumulative, .999*cumulative[-1], side="left"))
    if scale <= 0:
        raise ValueError("Training inputs have no usable intensity range")
    result = dict(version=1, seed=seed, split_unit="whole_video", has_test_set=True, noise_layout=noise_layout,
                  scene_independence="not established; no scene/animal IDs supplied",
                  train_videos=100, validation_videos=100, test_videos=100,
                  normalization=dict(scale=scale, offset=0,
                                     source="noisy TRAINING videos only: frames first/middle/last, pooled p99.9",
                                     paired=True, clip=False), videos=records)
    result["manifest_hash"] = stable_hash(result)
    output.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(manifest_path)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=Path("../extracted"))
    p.add_argument("--noisy", type=Path, required=True)
    p.add_argument("--noise-layout", choices=NOISE_LAYOUTS, required=True)
    p.add_argument("--output", type=Path, default=Path("training"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.seed < 0:
        p.error("seed must be nonnegative")
    result = prepare(args.original, args.noisy, args.output, args.noise_layout, args.seed)
    for group in range(1, 5):
        counts = {split: sum(r["group"] == group and r["split"] == split
                             for r in result["videos"]) for split in ("train", "validation", "test")}
        print(f"Group {group}: train={counts['train']}, validation={counts['validation']}, reserved test={counts['test']}")
    print("One mixed model. Total: train=100, validation=100, reserved test=100. Test set is not used during training.")
    print("Shared input/target normalization scale:", result["normalization"]["scale"])
    print("Manifest:", (args.output/"data_manifest.json").resolve())


if __name__ == "__main__":
    main()
