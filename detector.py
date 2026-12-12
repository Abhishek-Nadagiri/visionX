import cv2
from collections import Counter
from ultralytics import YOLO


class RoomObjectDetector:

    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)

    def detect_objects(self, image, confidence=0.35):
        results = self.model.predict(
            source=image,
            conf=confidence,
            verbose=False
        )

        detected_objects = []
        object_counts = Counter()

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                conf = float(box.conf[0])
                object_name = self.model.names[class_id]

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = f"{object_name}: {conf:.2f}"

                cv2.putText(
                    image,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                detected_objects.append({
                    "object": object_name,
                    "confidence": round(conf * 100, 2),
                    "box": (x1, y1, x2, y2)
                })

                object_counts[object_name] += 1

        return image, detected_objects, object_counts
