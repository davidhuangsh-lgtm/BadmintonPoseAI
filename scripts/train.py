from ultralytics import YOLO

def train_model():
    model = YOLO("models/yolov8m-pose-ela.yaml").load("yolov8m-pose.pt")

    model.train(
        data="data/badminton.yaml",
        epochs=150,
        imgsz=640,
        batch=16,
        device=0,
        optimizer="AdamW",
        lr0=1e-3,
        name="BadmintonPoseAI_ELA",
        project="runs/train"
    )

if __name__ == "__main__":
    train_model()
