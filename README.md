# Smart Classroom Real-Time Object Detection System
### A Modern, AI-Powered Computer Vision & Scene Understanding Application

This project is a complete, modular, and beginner-friendly **Smart Classroom Real-Time Object Detection System** built using **Python**, **YOLOv8**, and **OpenCV**. It replicates a university-level computer vision lab project and fully satisfies academic final presentation requirements, boasting detailed codebase comments, an intuitive interactive launcher menu, and a comprehensive theoretical and experimental report.

---

## 🚀 Key Features

* **Real-Time Webcam Inference:** Processes live frames from a connected camera feed with negligible lag.
* **Dual Inference Modes:**
  1. **Pretrained COCO Mode:** Instantly runs on the stock pretrained YOLOv8 Nano model, applying a class filter to restrict display to classroom-relevant objects.
  2. **Custom Trained Mode:** Detects and loads your custom weights (`best.pt`) automatically if you run the training script.
* **15 Classroom Object Classes:** Specifically tracks *person, chair, laptop, cell phone, bottle, cup, book, scissors, keyboard, mouse, backpack, handbag, clock, tv, and pen*.
* **Intelligent Class Remapping:** Since "pen" is not a native COCO class, the system intercepts COCO class ID 79 (`toothbrush`—which shares a highly similar long cylindrical shape and handheld posture) and seamlessly displays it as **"Pen"** on the screen.
* **Premium Cyber-Style HUD Overlay:** Displays smoothed FPS calculations, confidence threshold gauges, active counts of each detected class, and a neat footer status bar.
* **Futuristic Bounding Boxes:** Replaces simple box outlines with sci-fi corner brackets and filled label badges that dynamically adjust their text color (black vs. white) depending on the background color's relative luminance (ensuring maximum legibility).
* **Keyboard Hotkeys:** Allows users to capture high-definition timestamped screenshots and modify model confidence thresholds on-the-fly.
* **CPU Optimized:** Gracefully falls back to CPU execution if NVIDIA GPU/CUDA hardware is not available.

---

## 🛠️ Technologies Used

* **Programming Language:** Python 3.8+
* **Deep Learning Framework:** Ultralytics YOLOv8 (PyTorch under-the-hood)
* **Computer Vision Library:** OpenCV (Open Source Computer Vision Library)
* **Data Processing & YAML:** NumPy, PyYAML

---

## 📂 Project Structure

```
cvfinal/
│
├── main.py                # Main project entry point & interactive console launcher
├── train.py               # Transfer learning & mock dataset generation script
├── detect.py              # Real-time frame loop & inference script
├── utils.py               # Styling, color generators, custom bounding boxes, and HUD
├── config.py              # Central settings, paths, and class configurations
├── requirements.txt       # List of third-party python dependencies
├── README.md              # Documentation manual (this file)
│
├── models/                # Stores pretrained models & best custom-trained weights (best.pt)
├── screenshots/           # Saved frames captured during execution
├── outputs/               # Video/image output exports
├── datasets/              # Dataset structures (stores classroom_sample for train.py)
├── assets/                # Visual media and system assets
└── reports/               # Project reports
    ├── classroom_detection_report.md  # 15-section academic project report
    └── viva_preparation_guide.md      # Q&A guide covering 10 viva questions
```

---

## 💻 System Architecture Flowchart

Below is the computational pipeline mapping the flow of image data:

```
+------------------------+
|  Webcam / Video Input  |
+-----------+------------+
            | (cv2.VideoCapture frame query)
            v
+------------------------+
|  OpenCV Frame Capture  |
+-----------+------------+
            | (BGR Frame Matrix in RAM)
            v
+------------------------+
|  YOLOv8 Model Inference| <--- Automatically maps to CUDA / CPU
+-----------+------------+
            | (Extracts: coordinates, classes, confidences)
            v
+------------------------+
| Intelligent Remapping  | <--- Remaps COCO ID 79 (toothbrush) to "Pen"
+-----------+------------+
            | (Filtered bounding boxes list)
            v
+------------------------+
|   Visual Rendering     | <--- Custom corner brackets & labels
|  (Bounding Boxes & HUD)|      Translucent overlay & adaptive colors
+-----------+------------+
            | (Rendered frame)
            v
+------------------------+
|   CV2 Display Window   | <--- Polling keys: Q (quit), S (save), +/- (conf)
+------------------------+
```

---

## ⌨️ Keyboard Controls

Interact with the active webcam display window using these hotkeys:

| Key | Action | On-Screen Visual Feedback |
| :--- | :--- | :--- |
| **`Q`** | Quit and return to menu | Instantly closes all window assets |
| **`S`** | Capture a timestamped screenshot | Green **"SCREENSHOT SAVED"** banner flashes |
| **`+`** or **`=`** | Increase confidence threshold by $5\%$ | Updates **"CONF THRESHOLD"** metric in HUD |
| **`-`** or **`_`** | Decrease confidence threshold by $5\%$ | Updates **"CONF THRESHOLD"** metric in HUD |

---

## 📦 Installation Instructions

1. **Clone or navigate** to the project workspace directory:
   ```bash
   cd "c:\Users\HP\OneDrive - Higher Education Commission\Desktop\6th sem\comp vision\cvfinal"
   ```

2. **Install all required dependencies** using `pip`:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: This will download PyTorch, Ultralytics YOLOv8, OpenCV, and other support libraries.*

---

## 🚀 How to Run the Application

Execute `main.py` to open the interactive CLI banner launcher:

```bash
python main.py
```

### Launcher Menu Options:
1. **Option 1 (Webcam Stream):** Launches real-time classroom object detection on your webcam (Camera `0`). Make sure your camera is not being used by Zoom, Teams, or another application.
2. **Option 2 (Custom Training):** Automatically generates a 15-class YAML configuration and a lightweight mock local classroom dataset inside the `datasets/` directory. It then initiates PyTorch transfer learning for 5 epochs on CPU, saving the resulting weights to `models/best.pt` for direct use.
3. **Option 3 (File Inference):** Allows you to drag-and-drop or type the path to a video file (e.g. `.mp4`) or picture (e.g. `.jpg`) to run inference on static files.
4. **Option 4 (Viva Study Cheat-Sheet):** Displays the project's Viva Q&A guide directly inside the terminal window for fast revision.
5. **Option 5 (Exit):** Cleanly exits the command line process.

---

## 🎯 Target Object Classes

The application restricts detection to the following 15 classroom objects:
* **Human Presence:** `person`
* **Student Assets:** `backpack`, `handbag`, `laptop`, `cell phone`, `book`, `scissors`, `mouse`, `keyboard`, `pen` *(remapped from toothbrush)*
* **Classroom Furnishings & Accessories:** `chair`, `tv` *(classroom screens)*, `clock`, `bottle`, `cup`

---

## 📝 Future Improvements

1. **Active Attendance Logging:** Integrate face recognition (`face_recognition` library) to log names of students as they are detected.
2. **Drowsiness & Engagement Index:** Overlay facial landmark detection to identify if students are sleeping or raising their hands.
3. **Seating Density Heatmaps:** Trace bounding box coordinates over time to plot heatmaps highlighting standard occupancy layouts.
