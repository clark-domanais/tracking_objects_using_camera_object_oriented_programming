import cv2
from ultralytics import YOLO


class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt", confidence_threshold=0.5):
        self.model = YOLO(model_path)
        self.conf_threshold = confidence_threshold

    def detect_objects(self, frame):
        results = self.model(frame)
        detected_objects = []
        object_counter = 1

        for r in results:
            for box in r.boxes:
                class_id = int(box.cls[0])
                confidence = box.conf[0].item()

                if confidence > self.conf_threshold:
                    class_name = self.model.names[class_id]

                    if class_name == "person":
                        label = "person"
                    else:
                        label = f"object {object_counter}"
                        object_counter += 1

                    detected_objects.append(label)

                    # Draw bounding box
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    self.draw_box(frame, x1, y1, x2, y2, label)

        return frame, detected_objects

    def draw_box(self, frame, x1, y1, x2, y2, label):
        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Text background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)

        # Text
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)


class CameraApp:
    def __init__(self, detector, camera_index=0):
        self.detector = detector
        self.cap = cv2.VideoCapture(camera_index)

    def run(self):
        if not self.cap.isOpened():
            print("Error: Could not open camera.")
            return

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            frame, detected_objects = self.detector.detect_objects(frame)
            cv2.imshow("AI Vision", frame)

            if detected_objects:
                print("Detected:", detected_objects)

            # FIXED LINE
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cleanup()

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    detector = ObjectDetector()
    app = CameraApp(detector)
    app.run()