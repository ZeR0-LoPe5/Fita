from pathlib import Path

REMAP = {3: 0, 4: 1, 5: 2}

SPLITS = ["train", "valid", "test"]
BASE = Path(r"D:/Fita")

fixed_files = 0
fixed_lines = 0

for split in SPLITS:
    labels_dir = BASE / split / "labels"
    if not labels_dir.exists():
        continue
    for txt in labels_dir.glob("*.txt"):
        lines = txt.read_text().strip().splitlines()
        new_lines = []
        changed = False
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            cls = int(parts[0])
            if cls in REMAP:
                parts[0] = str(REMAP[cls])
                changed = True
                fixed_lines += 1
            new_lines.append(" ".join(parts))
        if changed:
            txt.write_text("\n".join(new_lines) + "\n")
            fixed_files += 1

print(f"Concluído: {fixed_lines} labels corrigidas em {fixed_files} arquivos")