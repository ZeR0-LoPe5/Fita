from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"D:/Fita/runs/yolov8s_insetos_v2_finetune-3/weights/best.pt")
    model.val(
        data="D:/Fita/data.yaml",
        split="test",
        plots=True,
        workers=0,
        device=0
    )