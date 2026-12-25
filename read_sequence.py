import json
from pathlib import Path

files = list(Path(".").glob("sequence_*.jsonl"))

if not files:
    print("No sequence file found.")
    exit()

latest = max(files, key=lambda f: f.stat().st_mtime)

print("Reading:", latest)

with open(latest, "r", encoding="utf-8") as file:
    record = json.loads(file.readline())

print("Frame:", record["frame"])
print("Time:", record["time_ms"])
print("Hands detected:", len(record["hands"]))
print("Body points:", len(record["body"]))
print("Face points:", len(record["face"]))

if record["hands"]:
    print("First hand points:", len(record["hands"][0]))