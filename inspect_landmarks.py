import json
import numpy as np
from pathlib import Path

files = list(Path(".").glob("sequence_*.jsonl"))

if not files:
    raise SystemExit("No sequence file found")

latest = max(files, key=lambda f: f.stat().st_mtime)

with open(latest, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        if record["hands"]:
            hand = np.array(record["hands"][0], dtype=np.float32)
            break
    else:
        raise SystemExit("No hand detected in the recording")

print("Frame:", record["frame"])
print("Hand shape:", hand.shape)

print("Wrist:", hand[0])
print("Index fingertip:", hand[8])
print("Index X:", hand[8, 0])
print("Index Y:", hand[8, 1])
print("Index Z:", hand[8, 2])