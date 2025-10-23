import cv2
from ultralytics import YOLO

def run_inference(video_source="videos/match.mp4", model_path="runs/train/BadmintonPoseAI_ELA/weights/best.pt"):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_source)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        annotated = results[0].plot()
        cv2.imshow("Badminton Pose Detection", annotated)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC key
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_inference()
