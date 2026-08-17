from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"D:/Fita/runs/yolov8s_insetos_v1/weights/best.pt")

    model.train(
        data        = r"D:/Fita/data.yaml",
        epochs      = 50,
        imgsz       = 640,
        batch       = 16,
        workers     = 0,
        optimizer   = "AdamW",
        lr0         = 0.0001,
        lrf         = 0.01,
        patience    = 20,
        mosaic      = 1.0,
        hsv_h       = 0.015,
        hsv_s       = 0.7,
        hsv_v       = 0.4,
        project     = r"D:/Fita/runs",
        name        = "yolov8s_insetos_v2_finetune",
        exist_ok    = False,
        device      = 0,
        verbose     = True,
        save        = True,
        plots       = True,
        val         = True,
        cache       = False,
    )