import streamlit as st
import cv2
import numpy as np
import os
import time
from collections import deque
from ultralytics import YOLO
import config
import utils

# ==============================================================================
# SMART CLASSROOM OBJECT DETECTION -- STREAMLIT HUD FRONTEND
# ==============================================================================
# A premium, high-performance web dashboard featuring live webcam feed,
# static image processing, video inference, and academic viva reports.
# Styled with glassmorphism, glowing accents, and responsive UI controls.

# Set Streamlit Page Config
st.set_page_config(
    page_title="Smart Classroom AI Monitor HUD",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Custom CSS for Sci-Fi/Cyberpunk HUD Aesthetics
st.markdown("""
<style>
    /* Primary font & body adjustments */
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@500;700&display=swap');
    
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Cyber Title */
    .cyber-title {
        font-family: 'Orbitron', sans-serif;
        background: linear-gradient(90deg, #00d7ff 0%, #00bcff 50%, #0072ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 900;
        font-size: 2.6rem;
        letter-spacing: 2px;
        margin-bottom: 0px;
        padding-bottom: 5px;
        text-shadow: 0px 0px 20px rgba(0, 215, 255, 0.2);
    }
    
    .cyber-subtitle {
        font-family: 'Rajdhani', sans-serif;
        color: #8b9bb4;
        font-weight: 700;
        font-size: 1.1rem;
        text-transform: uppercase;
        letter-spacing: 4px;
        margin-bottom: 2rem;
        border-bottom: 1px solid rgba(0, 215, 255, 0.15);
        padding-bottom: 10px;
    }

    /* Metric Cards Glassmorphism */
    div[data-testid="stMetricValue"] {
        font-family: 'Orbitron', sans-serif;
        color: #00d7ff !important;
        font-size: 1.8rem !important;
        font-weight: 700;
    }
    
    div[data-testid="stMetricLabel"] {
        font-family: 'Rajdhani', sans-serif;
        color: #8b9bb4 !important;
        font-size: 0.9rem !important;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 700;
    }

    div[data-testid="metric-container"] {
        background: rgba(24, 27, 32, 0.8) !important;
        border: 1px solid rgba(0, 215, 255, 0.2) !important;
        border-radius: 10px !important;
        padding: 15px 20px !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4) !important;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease-in-out;
    }
    
    div[data-testid="metric-container"]:hover {
        border-color: rgba(0, 215, 255, 0.7) !important;
        box-shadow: 0 0 20px rgba(0, 215, 255, 0.25) !important;
        transform: translateY(-2px);
    }

    /* Sidebar Styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background-color: #0f1013 !important;
        border-right: 1px solid rgba(0, 215, 255, 0.15) !important;
    }
    
    .sidebar-header {
        font-family: 'Orbitron', sans-serif;
        font-weight: 700;
        font-size: 1.2rem;
        color: #00d7ff;
        letter-spacing: 1px;
        margin-bottom: 1rem;
        text-align: center;
        border-bottom: 1px dashed rgba(0, 215, 255, 0.3);
        padding-bottom: 10px;
    }

    /* Buttons */
    .stButton>button {
        font-family: 'Rajdhani', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: 1px !important;
        text-transform: uppercase !important;
        border-radius: 6px !important;
        transition: all 0.2s ease !important;
    }
    
    .stButton>button:hover {
        border-color: #00d7ff !important;
        color: #00d7ff !important;
        box-shadow: 0 0 10px rgba(0, 215, 255, 0.3) !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-family: 'Rajdhani', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        letter-spacing: 1px !important;
        text-transform: uppercase !important;
        color: #8b9bb4 !important;
    }
    
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #00d7ff !important;
        border-bottom-color: #00d7ff !important;
    }

    /* Glowing status indicator */
    .status-indicator {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
        box-shadow: 0 0 10px currentColor;
    }
    .status-ready { color: #00ff66; background-color: #00ff66; }
    .status-alert { color: #ff3366; background-color: #ff3366; }
</style>
""", unsafe_allow_html=True)


# ── HELPER FUNCTIONS & CACHED RESOURCES ──────────────────────────────────────

@st.cache_resource
def load_yolo_model(weights_choice):
    """
    Loads YOLOv8 model and caches it so switching tabs doesn't trigger re-load.
    """
    if weights_choice == "Custom Trained (best.pt)":
        # Check standard locations for custom trained weights
        paths_to_try = [
            os.path.join(config.MODELS_DIR, "best.pt"),
            os.path.join(config.BASE_DIR, "runs", "train", "yolo_classroom", "weights", "best.pt"),
            "best.pt"
        ]
        model_path = None
        for p in paths_to_try:
            if os.path.exists(p):
                model_path = p
                break
        
        if model_path is None:
            # Fall back to COCO with warning if best.pt is not found
            st.sidebar.warning("⚠️ Custom 'best.pt' not found. Falling back to pretrained COCO.")
            model_path = os.path.join(config.BASE_DIR, "yolov8n.pt")
            if not os.path.exists(model_path):
                model_path = "yolov8n.pt"
            is_custom = False
        else:
            is_custom = True
    else:
        model_path = os.path.join(config.BASE_DIR, "yolov8n.pt")
        if not os.path.exists(model_path):
            model_path = "yolov8n.pt"
        is_custom = False

    # Check device availability
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    model = YOLO(model_path)
    model.to(device)
    return model, is_custom, device.upper()


def _get_hud_style():
    return {
        'bg':     config.HUD_BG,
        'alpha':  config.HUD_ALPHA,
        'text':   config.HUD_TEXT,
        'accent': config.HUD_ACCENT,
        'scale':  config.FONT_SCALE,
        'thick':  config.FONT_THICK,
    }


# ── MAIN LAYOUT ──────────────────────────────────────────────────────────────

# Sidebar header
st.sidebar.markdown('<div class="sidebar-header">AI MONITOR PANEL</div>', unsafe_allow_html=True)

# Detect if custom trained weights are available
has_custom_weights = (
    os.path.exists(os.path.join(config.MODELS_DIR, "best.pt")) or
    os.path.exists(os.path.join(config.BASE_DIR, "runs", "train", "yolo_classroom", "weights", "best.pt"))
)

# Sidebar weight selection
weights_options = ["Pretrained COCO (yolov8n.pt)"]
if has_custom_weights:
    weights_options.insert(0, "Custom Trained (best.pt)")

weights_choice = st.sidebar.selectbox(
    "🧬 Model Weights",
    options=weights_options,
    index=0
)

# Load the model
model, is_custom, device_name = load_yolo_model(weights_choice)

# Sidebar model information status
st.sidebar.markdown(f"""
<div style="background: rgba(255,255,255,0.03); padding: 10px; border-radius: 6px; margin-bottom: 20px; border: 1px solid rgba(0, 215, 255, 0.1);">
    <div style="font-size: 0.8rem; color: #8b9bb4;">ENGINE: <b style="color:#00d7ff;">YOLOv8 Nano</b></div>
    <div style="font-size: 0.8rem; color: #8b9bb4;">HARDWARE: <b style="color:#00d7ff;">{device_name}</b></div>
    <div style="font-size: 0.8rem; color: #8b9bb4;">MODE: <b style="color:#00d7ff;">{'CUSTOM WEIGHTS' if is_custom else 'COCO FILTERED'}</b></div>
</div>
""", unsafe_allow_html=True)

# Sidebar parameters
st.sidebar.markdown('<div style="font-family:\'Rajdhani\'; font-weight:700; color:#00d7ff; margin-bottom: 5px;">DETECTION SETTINGS</div>', unsafe_allow_html=True)

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=float(config.MIN_CONF),
    max_value=float(config.MAX_CONF),
    value=float(config.DEFAULT_CONF),
    step=float(config.CONF_STEP),
    format="%.0f%%"
)

# Class filters multi-select
available_classes = config.CUSTOM_CLASSES
selected_classes = st.sidebar.multiselect(
    "Class Filter",
    options=available_classes,
    default=available_classes,
    help="Select which classroom objects you want the system to detect."
)

# Main Title and Subtitle
st.markdown('<h1 class="cyber-title">SMART CLASSROOM MONITOR HUD</h1>', unsafe_allow_html=True)
st.markdown('<div class="cyber-subtitle">Advanced Scene Understanding & Object Detection System</div>', unsafe_allow_html=True)

# Create tabs for clean navigation
tab1, tab2, tab3, tab4 = st.tabs([
    "📹 Live Webcam Stream", 
    "🖼️ Static Image Analyzer", 
    "🎞️ Video Processing Studio", 
    "📘 Academic Reports & Viva Guide"
])

# ── TAB 1: LIVE WEBCAM MONITORING ─────────────────────────────────────────────
with tab1:
    st.markdown("### 🔴 Real-Time Room Analytics")
    st.write("Acquire and analyze real-time video frames from your connected webcam device.")

    col_ctrl, col_feed = st.columns([1, 3])

    with col_ctrl:
        st.info("💡 Make sure your camera is connected and not locked by another app (e.g. Zoom, Teams).")
        
        # Web camera source select
        webcam_idx = st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
        
        # Start/Stop toggle
        run_webcam = st.toggle("🔌 Activate Stream Link", value=False)
        
        st.write("---")
        # Screenshot trigger (uses session state)
        capture_btn = st.button("📸 Capture HUD Screenshot", use_container_width=True)
        if capture_btn:
            st.session_state.snap_requested = True
            
        st.write("---")
        st.markdown("**Keyboard Shortcuts Reference:**")
        st.caption("• `Q` - Quit stream (in standard CLI)")
        st.caption("• `S` - Capture snapshot")
        st.caption("• `+` / `-` - Adjust threshold")

    with col_feed:
        # Placeholders for dynamic live feedback
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        m_fps = metric_col1.empty()
        m_objs = metric_col2.empty()
        m_top = metric_col3.empty()

        st.write("")
        frame_placeholder = st.empty()

        # Capture list gallery
        st.write("")
        st.markdown("##### 📁 In-App Capture Gallery (Last 4 snapshots)")
        gallery_cols = st.columns(4)
        gallery_placeholders = [col.empty() for col in gallery_cols]

        def update_screenshot_gallery():
            """Finds recent screenshots and populates the gallery cols."""
            if not os.path.exists(config.SCREENSHOTS_DIR):
                return
            snaps = sorted(
                [f for f in os.listdir(config.SCREENSHOTS_DIR) if f.endswith(('.jpg', '.png'))],
                key=lambda x: os.path.getmtime(os.path.join(config.SCREENSHOTS_DIR, x)),
                reverse=True
            )[:4]
            for i, ph in enumerate(gallery_placeholders):
                if i < len(snaps):
                    path = os.path.join(config.SCREENSHOTS_DIR, snaps[i])
                    ph.image(path, caption=snaps[i], use_container_width=True)
                else:
                    ph.empty()

        update_screenshot_gallery()

        # Live webcam processing loop
        if run_webcam:
            cap = cv2.VideoCapture(webcam_idx)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            if not cap.isOpened():
                st.error(f"❌ Could not initialize webcam index {webcam_idx}. Verify hardware connections.")
            else:
                ftimes = deque(maxlen=30)
                colors = utils.generate_class_colors(config.CUSTOM_CLASSES)
                style = _get_hud_style()

                try:
                    while run_webcam:
                        t0 = time.time()
                        ret, frame = cap.read()
                        if not ret:
                            st.warning("⚠️ End of frame stream or webcam disconnected.")
                            break

                        # Process detections using YOLOv8
                        results = model(frame, conf=conf_threshold, verbose=False)[0]
                        counts = {c: 0 for c in config.CUSTOM_CLASSES}

                        if results.boxes is not None:
                            for box in results.boxes:
                                xyxy = box.xyxy[0].tolist()
                                score = float(box.conf[0].item())
                                cls_id = int(box.cls[0].item())

                                # Class remapping logic
                                if is_custom:
                                    name = (config.CUSTOM_CLASSES[cls_id]
                                            if 0 <= cls_id < len(config.CUSTOM_CLASSES)
                                            else None)
                                else:
                                    name = config.COCO_CLASSES_MAP.get(cls_id)

                                if name is None or name not in selected_classes:
                                    continue  # Skip filtered or untracked classes

                                counts[name] += 1
                                utils.draw_corner_box(frame, xyxy, colors[name], name.capitalize(), score)

                        # FPS Calculation
                        ftimes.append(time.time() - t0)
                        fps = (1.0 / np.mean(ftimes)) if ftimes else 0.0

                        # Draw cyber HUD and footers
                        utils.draw_hud(frame, fps, conf_threshold, counts, style)
                        utils.draw_footer(frame, style)

                        # Check for screenshot trigger
                        if st.session_state.get('snap_requested', False):
                            st.session_state.snap_requested = False
                            ts = time.strftime("%Y%m%d_%H%M%S")
                            snap_path = os.path.join(config.SCREENSHOTS_DIR, f"webcam_{ts}.jpg")
                            cv2.imwrite(snap_path, frame)
                            st.toast(f"✅ Screenshot saved: {ts}.jpg", icon="📸")
                            update_screenshot_gallery()

                        # Update metrics
                        m_fps.metric("System Speed", f"{fps:.1f} FPS")
                        total_objs = sum(counts.values())
                        m_objs.metric("Active Detections", f"{total_objs} Objects")
                        
                        top_cls = "None"
                        if total_objs > 0:
                            top_cls = max(counts, key=counts.get).capitalize()
                        m_top.metric("Primary Target", top_cls)

                        # Render processed frame into the Streamlit placeholder
                        frame_placeholder.image(frame, channels="BGR", use_container_width=True)

                        # Small delay to keep UI responsive and thread safe
                        time.sleep(0.01)

                finally:
                    cap.release()
                    frame_placeholder.empty()
                    m_fps.empty()
                    m_objs.empty()
                    m_top.empty()
        else:
            frame_placeholder.info("🔌 Toggle the 'Activate Stream Link' switch to begin capturing live video.")


# ── TAB 2: STATIC IMAGE ANALYZER ──────────────────────────────────────────────
with tab2:
    st.markdown("### 🖼️ High-Fidelity Static Image Inference")
    st.write("Upload static classroom images (`.jpg`, `.png`, `.jpeg`, `.webp`) to verify object counts and locate items instantly.")

    uploaded_img = st.file_uploader("Upload Image Asset", type=["jpg", "jpeg", "png", "webp", "bmp"])

    if uploaded_img is not None:
        col_img1, col_img2 = st.columns(2)

        # Read uploaded image bytes
        file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
        raw_img = cv2.imdecode(file_bytes, 1)
        h, w = raw_img.shape[:2]

        with col_img1:
            st.markdown("##### Original Uploaded Frame")
            st.image(uploaded_img, use_container_width=True)

        with col_img2:
            st.markdown("##### YOLOv8 Processed Overlay")
            
            # Processing image
            with st.spinner("Analyzing scene pixels..."):
                processed_frame = raw_img.copy()
                results = model(processed_frame, conf=conf_threshold, verbose=False)[0]
                
                counts = {c: 0 for c in config.CUSTOM_CLASSES}
                detections_list = []
                colors = utils.generate_class_colors(config.CUSTOM_CLASSES)
                style = _get_hud_style()

                if results.boxes is not None:
                    for box in results.boxes:
                        xyxy = box.xyxy[0].tolist()
                        score = float(box.conf[0].item())
                        cls_id = int(box.cls[0].item())

                        if is_custom:
                            name = (config.CUSTOM_CLASSES[cls_id]
                                    if 0 <= cls_id < len(config.CUSTOM_CLASSES)
                                    else None)
                        else:
                            name = config.COCO_CLASSES_MAP.get(cls_id)

                        if name is None or name not in selected_classes:
                            continue

                        counts[name] += 1
                        detections_list.append({
                            "Class": name.capitalize(),
                            "Confidence": f"{score:.1%}",
                            "Bounding Box (x1, y1, x2, y2)": f"[{int(xyxy[0])}, {int(xyxy[1])}, {int(xyxy[2])}, {int(xyxy[3])}]"
                        })
                        utils.draw_corner_box(processed_frame, xyxy, colors[name], name.capitalize(), score)

                # Draw static HUD overlays
                utils.draw_hud(processed_frame, 0.0, conf_threshold, counts, style)
                utils.draw_footer(processed_frame, style)

                st.image(processed_frame, channels="BGR", use_container_width=True)

        # Dynamic metrics below images
        st.write("---")
        st.markdown("#### 📊 Analytical Statistics")
        
        stat1, stat2, stat3 = st.columns(3)
        stat1.metric("Width x Height", f"{w} x {h} px")
        stat2.metric("Total Items Found", f"{sum(counts.values())} Objects")
        
        top_found = "None"
        if sum(counts.values()) > 0:
            top_found = max(counts, key=counts.get).capitalize()
        stat3.metric("Dominant Class", top_found)

        # Detailed breakdown chart and tables
        st.write("")
        chart_col, table_col = st.columns(2)

        with chart_col:
            st.markdown("##### 📈 Distribution of Classroom Objects")
            filtered_counts = {k: v for k, v in counts.items() if v > 0}
            if filtered_counts:
                st.bar_chart(filtered_counts)
            else:
                st.caption("No detections registered to populate charts.")

        with table_col:
            st.markdown("##### 📋 Localization Data Coordinates")
            if detections_list:
                st.dataframe(detections_list, use_container_width=True)
            else:
                st.caption("No detections registered.")


# ── TAB 3: VIDEO PROCESSING STUDIO ────────────────────────────────────────────
with tab3:
    st.markdown("### 🎞️ Video Analysis Studio")
    st.write("Process pre-recorded classroom CCTV feeds or mobile video uploads. Transcribe bounding boxes on-the-fly and export the output.")

    uploaded_vid = st.file_uploader("Upload Video File", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_vid is not None:
        st.info("🎥 Click 'Process Video' to begin frame rendering. To prevent server performance bottlenecks, processing will run on the first 120 frames.")
        
        col_v1, col_v2 = st.columns([1, 2])
        
        # Save temp uploaded video
        t_path = os.path.join(config.OUTPUTS_DIR, "temp_upload.mp4")
        with open(t_path, "wb") as f:
            f.write(uploaded_vid.read())

        with col_v1:
            st.markdown("##### 📁 Input File Settings")
            max_frames = st.slider("Max Frames to Process", min_value=30, max_value=300, value=120, step=10)
            process_btn = st.button("🚀 Process & Annotate Video", use_container_width=True)

        with col_v2:
            if process_btn:
                cap = cv2.VideoCapture(t_path)
                total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps_in = cap.get(cv2.CAP_PROP_FPS)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                frames_to_run = min(total_f, max_frames)
                
                # Setup output file writer
                out_name = "classroom_detections.mp4"
                out_path = os.path.join(config.OUTPUTS_DIR, out_name)
                fourcc = cv2.VideoWriter_fourcc(*'mp4v') # use standard mp4 codec
                writer = cv2.VideoWriter(out_path, fourcc, fps_in if fps_in > 0 else 25.0, (w, h))

                progress_bar = st.progress(0)
                status_text = st.empty()
                video_placeholder = st.empty()

                colors = utils.generate_class_colors(config.CUSTOM_CLASSES)
                style = _get_hud_style()

                try:
                    for f_idx in range(frames_to_run):
                        ret, frame = cap.read()
                        if not ret:
                            break

                        # Inference
                        results = model(frame, conf=conf_threshold, verbose=False)[0]
                        counts = {c: 0 for c in config.CUSTOM_CLASSES}

                        if results.boxes is not None:
                            for box in results.boxes:
                                xyxy = box.xyxy[0].tolist()
                                score = float(box.conf[0].item())
                                cls_id = int(box.cls[0].item())

                                if is_custom:
                                    name = (config.CUSTOM_CLASSES[cls_id]
                                            if 0 <= cls_id < len(config.CUSTOM_CLASSES)
                                            else None)
                                else:
                                    name = config.COCO_CLASSES_MAP.get(cls_id)

                                if name is None or name not in selected_classes:
                                    continue

                                counts[name] += 1
                                utils.draw_corner_box(frame, xyxy, colors[name], name.capitalize(), score)

                        # Overlays
                        utils.draw_hud(frame, fps_in, conf_threshold, counts, style)
                        utils.draw_footer(frame, style)

                        # Save annotated frame
                        writer.write(frame)

                        # Update UI
                        pct = int((f_idx + 1) / frames_to_run * 100)
                        progress_bar.progress(pct)
                        status_text.caption(f"Processing frame {f_idx + 1}/{frames_to_run} ({pct}%)")
                        
                        # Show small sample render
                        if f_idx % 5 == 0:
                            video_placeholder.image(frame, channels="BGR", use_container_width=True)

                    status_text.success("🎉 Video processing complete!")
                    
                finally:
                    cap.release()
                    writer.release()
                    video_placeholder.empty()

                # Provide download button for output video
                if os.path.exists(out_path):
                    with open(out_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Annotated Video File",
                            data=f,
                            file_name="smart_classroom_detections.mp4",
                            mime="video/mp4",
                            use_container_width=True
                        )
                else:
                    st.error("Error creating output file.")


# ── TAB 4: ACADEMIC REPORTS & VIVA GUIDE ──────────────────────────────────────
with tab4:
    st.markdown("### 📘 Embedded Academic Research Hub")
    st.write("Browse and read full project reports, methodologies, and preparing questions for your final semester project viva presentation.")

    rep_tab1, rep_tab2 = st.tabs(["📄 Comprehensive 15-Section Report", "🎓 Oral Viva Q&A Guide"])

    # Load 15-section report
    with rep_tab1:
        report_path = os.path.join(config.REPORTS_DIR, "classroom_detection_report.md")
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                report_content = f.read()
            st.markdown(report_content)
        else:
            st.warning("⚠️ Academic report document (`classroom_detection_report.md`) was not found in the reports folder.")

    # Load Viva guide
    with rep_tab2:
        viva_path = os.path.join(config.REPORTS_DIR, "viva_preparation_guide.md")
        if os.path.exists(viva_path):
            with open(viva_path, "r", encoding="utf-8") as f:
                viva_content = f.read()
            st.markdown(viva_content)
        else:
            st.warning("⚠️ Viva study guide (`viva_preparation_guide.md`) was not found in the reports folder.")


# ── FOOTER STATUS ────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #8b9bb4; font-family: 'Rajdhani', sans-serif; font-size: 0.9rem; letter-spacing: 1px;">
    SMART CLASSROOM REAL-TIME OBJECT DETECTION SYSTEM &copy; 2026 | BUILT WITH STREAMLIT, OPENCV, AND ULTRALYTICS YOLOv8
</div>
""", unsafe_allow_html=True)
