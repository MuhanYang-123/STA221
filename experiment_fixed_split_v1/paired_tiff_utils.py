"""Validate uniquely numbered, multipage grayscale TIFF video pairs."""

from pathlib import Path
import re

import numpy as np
import tifffile


def discover(root):
    files = sorted(p for p in Path(root).rglob("*")
                   if p.is_file() and p.suffix.lower() in (".tif", ".tiff"))
    numbered = {}
    for path in files:
        match = re.search(r"_(\d+)$", path.stem)
        if not match:
            raise ValueError(f"Cannot identify video number: {path.name}")
        number = int(match.group(1))
        if number in numbered:
            raise ValueError(f"Duplicate video ID {number}")
        numbered[number] = path
    if set(numbered) != set(range(1, 301)):
        raise ValueError(f"Expected exactly video IDs 1..300, found {len(files)} TIFFs")
    return numbered


def inspect(tif):
    if len(tif.series) != 1 or not len(tif.pages):
        raise ValueError("Expected a single grayscale TIFF video")
    first = tif.pages[0]
    if (first.dtype != np.dtype("uint16") or len(first.shape) != 2
            or first.samplesperpixel != 1
            or first.photometric != tifffile.PHOTOMETRIC.MINISBLACK
            or tif.series[0].shape != (len(tif.pages), *first.shape)):
        raise ValueError("Expected multipage uint16 grayscale TIFF")
    return first.shape
