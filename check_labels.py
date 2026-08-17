from pathlib import Path
from collections import Counter

BASE = Path(r"D:/Fita")
SPLITS = ["train", "valid", "test"]

counter = Counter()

for split in SPLITS:
    labels_dir = BASE / split / "labels"
    if not labels_dir.exists():
        continue
    for txt in labels_dir.glob("*.txt"):
        for line in txt.read_text().strip().splitlines():
            parts = line.strip().split()
            if parts:
                counter[int(parts[0])] += 1

print("Índices encontrados nos labels:")
for idx, count in sorted(counter.items()):
    print(f"  classe {idx}: {count} anotações")