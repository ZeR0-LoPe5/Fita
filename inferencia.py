"""
Inferência — Detecção de insetos em armadilhas adesivas amarelas
Projeto: CEBIO / IF Goiano — Dr. Alexandre Igor

Uso:
    python inferencia.py --source caminho/para/imagem.jpg
    python inferencia.py --source caminho/para/pasta/
    python inferencia.py --source caminho/para/video.mp4

Saída:
    resultados/
    ├── imagem_detectada.jpg   ← imagem com bounding boxes
    └── contagem.txt           ← contagem por classe por imagem
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
from collections import Counter
import json

# ─────────────────────────────────────────────
# CONFIGURAÇÃO
# ─────────────────────────────────────────────

MODEL_PATH  = r"D:/Fita/runs/yolov8s_insetos_v2_finetune-3/weights/best.pt"
OUTPUT_DIR  = Path(r"D:/Fita/laudos")

# Thresholds otimizados pelo teste de configurações
CONF        = 0.10
IOU         = 0.5

CLASSES     = {0: "Abelha", 1: "Crisopideo", 2: "Joaninha"}
IMG_SIZE    = 640

# ─────────────────────────────────────────────
# INFERÊNCIA
# ─────────────────────────────────────────────

def run_inference(source: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(MODEL_PATH)

    print(f"\n{'=' * 55}")
    print(f"Modelo  : {MODEL_PATH}")
    print(f"Fonte   : {source}")
    print(f"conf    : {CONF}  |  iou : {IOU}")
    print(f"Saída   : {OUTPUT_DIR}")
    print(f"{'=' * 55}\n")

    results = model.predict(
        source  = source,
        conf    = CONF,
        iou     = IOU,
        imgsz   = IMG_SIZE,
        device  = 0,
        save    = True,
        save_txt= False,
        project = str(OUTPUT_DIR.parent),
        name    = OUTPUT_DIR.name,
        exist_ok= True,
        verbose = False,
    )

    # Contagem por imagem
    all_counts = []
    total = Counter()

    print(f"{'Arquivo':<40} {'Abelha':>8} {'Crisop.':>9} {'Joaninha':>10} {'Total':>7}")
    print("-" * 78)

    for r in results:
        img_name = Path(r.path).name
        counts   = Counter()

        if r.boxes is not None and len(r.boxes):
            for cls_id in r.boxes.cls.cpu().numpy().astype(int):
                counts[CLASSES[cls_id]] += 1

        abelha    = counts.get("Abelha", 0)
        crisop    = counts.get("Crisopideo", 0)
        joaninha  = counts.get("Joaninha", 0)
        tot       = abelha + crisop + joaninha

        print(f"{img_name:<40} {abelha:>8} {crisop:>9} {joaninha:>10} {tot:>7}")

        total["Abelha"]     += abelha
        total["Crisopideo"] += crisop
        total["Joaninha"]   += joaninha

        all_counts.append({
            "arquivo":    img_name,
            "Abelha":     abelha,
            "Crisopideo": crisop,
            "Joaninha":   joaninha,
            "total":      tot,
        })

    # Totais
    print("-" * 78)
    print(
        f"{'TOTAL':<40} "
        f"{total['Abelha']:>8} "
        f"{total['Crisopideo']:>9} "
        f"{total['Joaninha']:>10} "
        f"{sum(total.values()):>7}"
    )

    # Salva JSON com contagens
    json_path = OUTPUT_DIR / "contagem.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "configuracao": {"conf": CONF, "iou": IOU},
            "imagens": all_counts,
            "total": dict(total),
        }, f, ensure_ascii=False, indent=2)

    print(f"\nImagens salvas em : {OUTPUT_DIR}")
    print(f"Contagens em      : {json_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detecção de insetos em fitas amarelas")
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Caminho para imagem, pasta de imagens ou vídeo"
    )
    args = parser.parse_args()
    run_inference(args.source)
