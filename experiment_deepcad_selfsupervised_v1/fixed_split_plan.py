"""Explicit video-ID splits and selectable noise layouts for a new experiment."""

LEVELS = [(40., 220.), (80., 350.), (120., 480.), (160., 600.)]
NOISE_LAYOUTS = ("per_split_25", "legacy_75")


def split_for(video):
    if not 1 <= video <= 300:
        raise ValueError("Expected video IDs 1..300")
    return "train" if video <= 100 else "validation" if video <= 200 else "test"


def noise_group(video, layout):
    split_for(video)
    if layout == "per_split_25":
        return ((video-1) % 100)//25+1
    if layout == "legacy_75":
        return (video-1)//75+1
    raise ValueError("Noise layout must be explicitly selected")
