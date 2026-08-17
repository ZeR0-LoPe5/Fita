from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"D:/Fita/runs/yolov8s_insetos_v2_finetune-3/weights/best.pt")

    configs = [
        {"conf": 0.25, "iou": 0.7},   # padrão atual
        {"conf": 0.15, "iou": 0.7},   # confiança menor
        {"conf": 0.10, "iou": 0.7},   # confiança bem menor
        {"conf": 0.15, "iou": 0.5},   # confiança + IoU menores
        {"conf": 0.10, "iou": 0.5},   # mais agressivo
    ]

    print(f"\n{'conf':>6} {'iou':>5} | {'mAP50':>7} | {'P':>7} {'R':>7} | {'Abelha AP50':>12} {'Crisop AP50':>12} {'Joaninh AP50':>13}")
    print("-" * 90)

    for cfg in configs:
        metrics = model.val(
            data    = "D:/Fita/data.yaml",
            split   = "test",
            workers = 0,
            device  = 0,
            verbose = False,
            plots   = False,
            conf    = cfg["conf"],
            iou     = cfg["iou"],
        )
        m = metrics.box
        print(
            f"{cfg['conf']:>6.2f} {cfg['iou']:>5.1f} | "
            f"{m.map50:>7.4f} | "
            f"{m.mp:>7.4f} {m.mr:>7.4f} | "
            f"{m.ap50[0]:>12.4f} {m.ap50[1]:>12.4f} {m.ap50[2]:>13.4f}"
        )