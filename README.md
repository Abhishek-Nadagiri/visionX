# VISION X | Object Detection System

**A computer vision application for detecting and identifying objects in images and videos using a pretrained YOLOv8 model.**

VISION X is a Python-based object detection application developed using Streamlit, OpenCV, and Ultralytics YOLOv8. It provides a user-friendly interface for uploading images, processing videos, detecting objects, viewing annotated results, and exploring detection statistics.

The application integrates an existing pretrained object detection model into an interactive web interface, making object detection accessible through a simple and structured workflow.

---

## Project Overview

Object detection is a computer vision technique used to identify and locate objects within images and video frames.

VISION X implements this technique using the pretrained YOLOv8 Nano model. Users can provide images or videos as input, adjust the detection confidence threshold, and view the resulting object predictions with bounding boxes and class labels.

The application also provides basic detection summaries and downloadable processed outputs.

## Features

### 1. Image Detection
- Upload images in JPG, JPEG, and PNG formats.
- Detect multiple objects within an image.
- Display bounding boxes and object class labels.
- Adjust the detection confidence threshold.
- View object-wise detection counts.
- Download annotated images.

### 2. Video Detection
- Upload videos in MP4, MOV, AVI, MKV, and WebM formats.
- Process videos frame by frame.
- Detect objects in individual frames.
- Generate annotated video output.
- View the processed video directly in the application.
- Download the resulting video.

### 3. Video URL Support
- Enter supported public video URLs.
- Retrieve videos using yt-dlp.
- Support direct video file URLs through HTTP requests.
- Process downloaded videos using the same detection pipeline.

*Note: Video downloading depends on website compatibility and access restrictions. Not all external video links are supported.*

### 4. Detection Analytics
- Display total object detections.
- Show the number of unique object categories.
- Present object-wise detection statistics.
- Visualize object distribution through charts.

### 5. User Interface
- Custom dark-themed interface.
- Modern dashboard layout.
- Dedicated image and video workspaces.
- Interactive navigation.
- Detection statistics and result panels.
- Downloadable detection outputs.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| YOLOv8 Nano | Pretrained object detection |
| Ultralytics | Model integration and inference |
| Streamlit | Web application interface |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Pillow | Image handling |
| Pandas | Detection data organization |
| yt-dlp | Video downloading |
| Requests | Direct video retrieval |
| FFmpeg | Video encoding and conversion |

---

## How the Application Works

VISION X follows a straightforward object detection workflow.

```text
           INPUT
             |
      +------+------+
      |             |
    IMAGE         VIDEO
      |             |
      |       Frame Extraction
      |             |
      +------+------+
             |
      PRETRAINED YOLOv8
             |
      OBJECT DETECTION
             |
      BOUNDING BOXES
             |
      RESULT GENERATION
             |
      +------+------+
      |             |
 IMAGE OUTPUT   VIDEO OUTPUT
      |             |
      +------+------+
             |
      DETECTION SUMMARY
             |
      DOWNLOAD RESULTS
```

## Project Structure

```text
VISION-X/
│
├── app.py
│
├── detector.py
│
├── requirements.txt
│
├── yolov8n.pt
│
└── README.md
```

| File | Description |
|---|---|
| `app.py` | Main application interface and processing workflows. |
| `detector.py` | Object detection implementation, if used separately. |
| `requirements.txt` | Required Python dependencies. |
| `yolov8n.pt` | Pretrained YOLOv8 Nano model weights. |
| `README.md` | Project documentation. |

---

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- pip package manager
- Visual Studio Code or another Python IDE
- Git (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
```

### 2. Navigate to the Project Directory

```bash
cd REPOSITORY
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python -m streamlit run app.py
```

Open the application at:

```text
http://localhost:8501
```

---

## Detection Model

The application uses the pretrained YOLOv8 Nano model (`yolov8n.pt`) provided by Ultralytics.

The model is used to:
- Identify objects belonging to its pretrained classes.
- Generate bounding box coordinates.
- Provide confidence scores for predictions.
- Process individual images and video frames.

**Important:** This project integrates an existing pretrained model. It does not involve developing, training, or fine-tuning a custom object detection model.

---

## Applications

Potential application areas include:

1. Object identification in images.
2. Object detection in recorded video footage.
3. Basic visual inspection.
4. Computer vision experimentation.
5. Educational demonstrations of object detection.

---

## Current Limitations

- Detection is limited to the classes supported by the pretrained model.
- Results depend on image quality, lighting, and object visibility.
- Processing time depends on video duration, resolution, and hardware.
- External video downloading depends on source website compatibility.
- Detection counts represent predictions across frames, not unique tracked objects.
- Results are maintained within the active application session.
- Real-time webcam detection and object tracking are not currently implemented.

---

## Future Scope

Possible improvements include:

- Webcam-based object detection.
- Object tracking across video frames.
- Custom dataset integration.
- Training and fine-tuning custom detection models.
- Detection history and database storage.
- Exportable CSV and PDF reports.
- Improved video processing performance.
- Additional analytical visualizations.

---

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Streamlit](https://streamlit.io/)
- [OpenCV](https://opencv.org/)
- [FFmpeg](https://ffmpeg.org/)

---

## License

This project is developed for educational and demonstration purposes. Refer to the respective dependencies and model licenses before redistribution.

---

**VISION X**

*See More. Understand More.*

A practical implementation of pretrained object detection using Python and computer vision technologies.