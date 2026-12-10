"""Regenerate four noise levels from ORIGINAL TIFF videos 1..300, 25 per group within each split.

Existing 300-video noisy data and trained models are not modified. This script
uses raw originals, never already-noisy files. Completed matching outputs are
reused after interruptions; noise is deterministic per video and frame.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from paired_tiff_utils import discover, inspect
from fixed_split_plan import LEVELS, noise_group, split_for
from prepare_supervised_mixed import fingerprint


NOISE_LAYOUT = "per_split_25"


def corrupt(raw, video, frame, seed=42):
    group = noise_group(video, NOISE_LAYOUT)
    gain, sigma = LEVELS[group-1]
    rng = np.random.default_rng(np.random.SeedSequence([seed, video, frame]))
    x = raw.astype(np.float64)
    y = gain*rng.poisson(x/gain)+rng.normal(0, sigma, x.shape)
    return np.clip(np.rint(y), 0, 65535).astype(np.uint16)


def generate(original_root, output, seed=42):
    originals = discover(original_root)
    output = Path(output)
    for video, source in sorted(originals.items()):
        group = noise_group(video, NOISE_LAYOUT)
        folder = output/f"group_{group}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/f"{source.stem}_pg.tif"
        marker = path.with_suffix(".json")
        gain, sigma = LEVELS[group-1]
        expected = dict(version=1, source=fingerprint(source), video=video,
                        group=group, split=split_for(video), noise_layout=NOISE_LAYOUT, gain=gain, sigma=sigma, seed=seed,
                        model="gain*Poisson(original/gain)+Normal(0,sigma)")
        if path.exists() or marker.exists():
            if path.exists() and marker.exists() and json.loads(marker.read_text()) == expected:
                print(f"[{video}/300] already complete: group {group}", flush=True)
                continue
            raise ValueError(f"Existing noisy output is not a verified match: {path}")
        temporary = path.with_name(path.name+".partial")
        try:
            with tifffile.TiffFile(source) as tif:
                shape = inspect(tif)
                with tifffile.TiffWriter(temporary, bigtiff=True) as writer:
                    for frame, page in enumerate(tif.pages):
                        raw = page.asarray()
                        if raw.shape != shape or raw.dtype != np.uint16:
                            raise ValueError(f"Inconsistent source frame in {source}")
                        writer.write(corrupt(raw, video, frame, seed),
                                     photometric="minisblack", contiguous=True, metadata=None)
            temporary.replace(path)
            temp_marker = marker.with_name(marker.name+".partial")
            temp_marker.write_text(json.dumps(expected, indent=2))
            temp_marker.replace(marker)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        print(f"[{video}/300] saved group {group}: g={gain:g}, sigma={sigma:g}", flush=True)
    print("All 300 noisy videos complete. Originals preserved.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=Path("../extracted"))
    p.add_argument("--output", type=Path, default=Path("noisy_groups"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.seed < 0:
        p.error("seed must be nonnegative")
    generate(args.original, args.output, args.seed)


if __name__ == "__main__":
    main()
