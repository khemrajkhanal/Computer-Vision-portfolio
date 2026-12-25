import json
import numpy as np
from pathlib import Path

files = list(Path(".").glob("sequence_*.jsonl"))

if not files:
    raise SystemExit("No sequence file found")

latest = max(files, key=lambda f: f.stat().st_mtime)

frames = []
hand_present = []

with open(latest, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        if record["hands"]:
            hand = np.array(
                record["hands"][0],
                dtype=np.float32
            )
            frames.append(hand)
            hand_present.append(True)

        else:
            frames.append(
                np.zeros((21, 3), dtype=np.float32)
            )
            hand_present.append(False)

        if len(frames) == 30:
            break

if not frames:
    raise SystemExit("The sequence file is empty")

sequence = np.stack(frames)
mask = np.array(hand_present)

print("File:", latest)
print("Sequence shape:", sequence.shape)
print("Data type:", sequence.dtype)
print("Frames with a hand:", mask.sum())