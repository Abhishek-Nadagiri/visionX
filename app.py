
import streamlit as st
import cv2
import os
import glob
import tempfile
import subprocess
import requests
import yt_dlp
import imageio_ffmpeg
import pandas as pd

from collections import Counter
from PIL import Image
from ultralytics import YOLO


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="VISION X | AI Computer Vision",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM DESIGN SYSTEM
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #090B0A;
    --panel: #111512;
    --panel2: #151A16;
    --border: #252D27;
    --lime: #C5F467;
    --lime-dark: #9CCB3E;
    --text: #F1F4EF;
    --muted: #8C968E;
    --cyan: #62D9E8;
}

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: #0D110E;
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

.brand {
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: white;
    margin-bottom: 2px;
}

.brand span {
    color: var(--lime);
}

.brand-caption {
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    letter-spacing: 2px;
    margin-bottom: 35px;
}

.nav-caption {
    color: #68736A;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    margin: 22px 0 10px 0;
}

section[data-testid="stSidebar"] .stRadio label {
    color: #B6C0B7 !important;
    font-size: 13px !important;
    font-weight: 600;
}

section[data-testid="stSidebar"] .stRadio > div {
    gap: 9px;
}

section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    color: var(--lime) !important;
}

/* HEADINGS */

h1, h2, h3 {
    color: var(--text) !important;
    letter-spacing: -1px !important;
}

h1 {
    font-size: 36px !important;
    font-weight: 800 !important;
}

h2 {
    font-size: 25px !important;
    font-weight: 750 !important;
}

h3 {
    font-size: 18px !important;
    font-weight: 700 !important;
}

p, li {
    color: #B5BFB7;
}

/* HERO */

.hero {
    background:
        radial-gradient(circle at 85% 20%, #34471C 0%, transparent 30%),
        linear-gradient(115deg, #151D16, #101511 65%, #1A2418);
    border: 1px solid #34432C;
    border-radius: 22px;
    padding: 36px 38px;
    margin-bottom: 25px;
    position: relative;
    overflow: hidden;
}

.hero-tag {
    color: var(--lime);
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    margin-bottom: 15px;
}

.hero-title {
    color: white;
    font-size: clamp(32px, 4vw, 48px);
    line-height: 1.1;
    font-weight: 800;
    letter-spacing: -2px;
}

.hero-title span {
    color: var(--lime);
}

.hero-desc {
    color: #AAB6AC;
    font-size: 14px;
    max-width: 550px;
    line-height: 1.8;
    margin-top: 13px;
}

/* SECTION LABEL */

.eyebrow {
    color: var(--lime);
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

/* CARDS */

.metric-card {
    background: linear-gradient(145deg, #151B16, #101410);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    min-height: 120px;
}

.metric-label {
    color: var(--muted);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.metric-value {
    color: white;
    font-size: 32px;
    font-weight: 800;
    margin-top: 10px;
    letter-spacing: -1px;
}

.metric-note {
    color: var(--lime);
    font-size: 11px;
    margin-top: 4px;
}

.feature-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 23px;
    min-height: 180px;
    transition: all 0.2s ease;
}

.feature-card:hover {
    border-color: #829C52;
    transform: translateY(-3px);
}

.feature-icon {
    font-size: 24px;
    margin-bottom: 17px;
}

.feature-title {
    color: white;
    font-size: 17px;
    font-weight: 750;
    margin-bottom: 8px;
}

.feature-desc {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.7;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    background: var(--lime) !important;
    color: #11170D !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 800 !important;
    padding: 10px 20px !important;
    min-height: 43px;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #D9FF91 !important;
    transform: translateY(-2px);
}

.stButton > button:focus,
.stDownloadButton > button:focus {
    box-shadow: 0 0 0 2px var(--lime-dark) !important;
}

/* INPUTS */

.stTextInput input,
.stNumberInput input {
    background: #151B16 !important;
    color: white !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

.stSlider [data-testid="stThumbValue"] {
    color: var(--lime);
}

.stFileUploader {
    background: #111712;
    border: 1px dashed #536448;
    border-radius: 15px;
    padding: 10px;
}

.stFileUploader label {
    color: white !important;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    border-bottom: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    color: var(--muted);
    background: transparent;
    border-radius: 8px 8px 0 0;
}

.stTabs [aria-selected="true"] {
    color: var(--lime) !important;
    border-bottom: 2px solid var(--lime) !important;
}

/* DATAFRAME */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* STATUS */

.status-pill {
    display: inline-block;
    background: #1B2B19;
    color: var(--lime);
    border: 1px solid #405632;
    border-radius: 30px;
    padding: 6px 12px;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 1px;
}

.divider {
    height: 1px;
    background: var(--border);
    margin: 25px 0;
}

.footer {
    color: #68736A;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    text-align: center;
    padding: 25px 0 5px 0;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "image_result": None,
    "image_counts": {},
    "video_result": None,
    "video_counts": {},
    "video_frames": 0,
    "total_detections": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# VIDEO DOWNLOAD
# --------------------------------------------------

def download_video(url, folder):

    output_template = os.path.join(
        folder, "source.%(ext)s"
    )

    options = {
        "format": "best[height<=720]/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True
    }

    try:

        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.download([url])

        files = glob.glob(
            os.path.join(folder, "source.*")
        )

        if files:
            return files[0]

        ytdlp_error = "No downloadable video returned."

    except Exception as error:
        ytdlp_error = str(error)

    # Direct video URL fallback

    try:

        response = requests.get(
            url,
            stream=True,
            timeout=(15, 60)
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        extension = os.path.splitext(
            url.split("?")[0]
        )[1].lower()

        allowed_extensions = [
            ".mp4", ".webm", ".mov", ".avi", ".mkv"
        ]

        if not (
            content_type.startswith("video/")
            or extension in allowed_extensions
        ):
            raise ValueError(
                "The URL does not appear to be a direct video."
            )

        video_path = os.path.join(
            folder, "source_video"
        )

        with open(video_path, "wb") as file:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):
                if chunk:
                    file.write(chunk)

        return video_path

    except Exception as error:

        raise RuntimeError(
            f"Unable to download video.\n"
            f"yt-dlp: {ytdlp_error}\n"
            f"Direct URL: {error}"
        )


# --------------------------------------------------
# VIDEO PROCESSING
# --------------------------------------------------

def process_video(video_path, output_path, confidence):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video dimensions.")

    raw_path = output_path.replace(
        ".mp4", "_raw.avi"
    )

    writer = cv2.VideoWriter(
        raw_path,
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Unable to create output video.")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    progress = st.progress(0)
    status = st.empty()

    all_objects = Counter()
    frame_count = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            results = model.predict(
                frame,
                conf=confidence,
                verbose=False
            )

            annotated_frame = results[0].plot()
            writer.write(annotated_frame)

            if results[0].boxes is not None:

                for class_id in results[0].boxes.cls.tolist():

                    name = model.names[int(class_id)]
                    all_objects[name] += 1

            frame_count += 1

            if total_frames > 0:

                progress.progress(
                    min(frame_count / total_frames, 1.0)
                )

            status.write(
                f"Processing frame {frame_count} / "
                f"{total_frames if total_frames else '?'}"
            )

    finally:

        cap.release()
        writer.release()

    if frame_count == 0:
        raise ValueError("No frames could be processed.")

    # Browser-compatible video conversion

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-y",
        "-i", raw_path,
        "-i", video_path,
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-shortest",
        "-movflags", "+faststart",
        output_path
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        command = [
            ffmpeg,
            "-y",
            "-i", raw_path,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

    if result.returncode != 0:

        raise RuntimeError(
            "Video conversion failed: "
            + result.stderr[-1200:]
        )

    os.remove(raw_path)

    progress.progress(1.0)
    status.success("Processing completed successfully!")

    return all_objects, frame_count


# --------------------------------------------------
# REUSABLE UI COMPONENTS
# --------------------------------------------------

def metric_card(label, value, note):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def section_heading(tag, heading, description):

    st.markdown(
        f'<div class="eyebrow">{tag}</div>',
        unsafe_allow_html=True
    )

    st.subheader(heading)

    if description:
        st.caption(description)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div class="brand">VISION<span>X</span></div>
    <div class="brand-caption">INTELLIGENCE REDEFINED</div>
    <div class="nav-caption">WORKSPACE</div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Image Intelligence",
            "Video Intelligence",
            "Analytics",
            "Settings"
        ],
        label_visibility="collapsed"
    )

    st.markdown(
        '<div class="divider"></div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="nav-caption">SYSTEM STATUS</div>
    <div class="status-pill">● MODEL READY</div>
    <br><br>
    <div style="color:#89958B;font-size:12px;">
        YOLOv8 Nano<br>
        Computer Vision Engine<br>
        Local Processing
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="divider"></div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="color:#69746B;font-size:10px;">
        VISION X / VERSION 1.0<br>
        BUILT FOR INTELLIGENCE
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# TOP HEADER
# --------------------------------------------------

col1, col2 = st.columns([4, 1])

with col1:

    st.markdown(
        '<div class="eyebrow">AI COMPUTER VISION PLATFORM</div>',
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        '<div style="text-align:right;">'
        '<span class="status-pill">● ONLINE</span>'
        '</div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">WELCOME TO VISION X / 001</div>
        <div class="hero-title">
            See beyond<br>
            the <span>ordinary.</span>
        </div>
        <div class="hero-desc">
            Transform images and videos into intelligent insights.
            Detect, identify and analyze real-world objects
            with next-generation computer vision.
        </div>
    </div>
    """, unsafe_allow_html=True)

    section_heading(
        "YOUR WORKSPACE / OVERVIEW",
        "Intelligence at a glance",
        "Your computer vision activity and detection statistics."
    )

    total_image_objects = sum(
        st.session_state.image_counts.values()
    )

    total_video_objects = sum(
        st.session_state.video_counts.values()
    )

    total = total_image_objects + total_video_objects

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total detections",
            total,
            "Objects identified"
        )

    with c2:
        metric_card(
            "Image detections",
            total_image_objects,
            "Image workspace"
        )

    with c3:
        metric_card(
            "Video detections",
            total_video_objects,
            "Video workspace"
        )

    with c4:
        metric_card(
            "Model",
            "YOLOv8",
            "Nano architecture"
        )

    st.markdown(
        '<div class="divider"></div>',
        unsafe_allow_html=True
    )

    section_heading(
        "EXPLORE THE PLATFORM",
        "Choose your workspace",
        "Start an analysis using one of the available tools."
    )

    a, b = st.columns(2)

    with a:

        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">◈</div>
            <div class="feature-title">Image Intelligence</div>
            <div class="feature-desc">
                Analyze images, identify objects, visualize
                bounding boxes and inspect detection results.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Image Workspace", use_container_width=True):
            st.session_state["navigation_target"] = "Image Intelligence"
            st.rerun()

    with b:

        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">▣</div>
            <div class="feature-title">Video Intelligence</div>
            <div class="feature-desc">
                Process uploaded videos or supported video URLs.
                Track detections frame by frame.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Video Workspace", use_container_width=True):
            st.session_state["navigation_target"] = "Video Intelligence"
            st.rerun()

    st.markdown(
        '<div class="divider"></div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="footer">
        VISION X · SEE MORE. UNDERSTAND MORE.
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# IMAGE INTELLIGENCE PAGE
# --------------------------------------------------

elif page == "Image Intelligence":

    section_heading(
        "WORKSPACE / 01",
        "Image Intelligence",
        "Upload an image and let the vision engine identify its contents."
    )

    left, right = st.columns([1, 1])

    with left:

        st.markdown("### Input image")

        uploaded_image = st.file_uploader(
            "Drop your image here",
            type=["jpg", "jpeg", "png"],
            key="image_upload"
        )

        confidence = st.slider(
            "Detection confidence",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05,
            key="image_confidence"
        )

        st.caption(
            "Higher confidence values make the detector more selective."
        )

        detect_image = st.button(
            "Run Image Detection  →",
            use_container_width=True
        )

    if uploaded_image:

        image = Image.open(
            uploaded_image
        ).convert("RGB")

        with left:

            st.image(
                image,
                caption="Original image",
                use_container_width=True
            )

        if detect_image:

            with st.spinner("Analyzing image with YOLOv8..."):

                results = model.predict(
                    image,
                    conf=confidence,
                    verbose=False
                )

                annotated = results[0].plot()

                annotated = cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                )

                names = []

                if results[0].boxes is not None:

                    for class_id in results[0].boxes.cls.tolist():

                        names.append(
                            model.names[int(class_id)]
                        )

                counts = Counter(names)

                st.session_state.image_result = annotated
                st.session_state.image_counts = dict(counts)

                st.session_state.total_detections = (
                    sum(counts.values())
                )

    with right:

        st.markdown("### Detection output")

        if st.session_state.image_result is not None:

            st.image(
                st.session_state.image_result,
                caption="YOLOv8 annotated output",
                use_container_width=True
            )

            image_bytes = cv2.imencode(
                ".png",
                cv2.cvtColor(
                    st.session_state.image_result,
                    cv2.COLOR_RGB2BGR
                )
            )[1].tobytes()

            st.download_button(
                "Download Annotated Image",
                image_bytes,
                file_name="vision_x_detection.png",
                mime="image/png",
                use_container_width=True
            )

        else:

            st.markdown("""
            <div class="feature-card">
                <div class="feature-icon">⌗</div>
                <div class="feature-title">Awaiting image analysis</div>
                <div class="feature-desc">
                    Your annotated image will appear here
                    after the detection process.
                </div>
            </div>
            """, unsafe_allow_html=True)

    if st.session_state.image_counts:

        st.markdown(
            '<div class="divider"></div>',
            unsafe_allow_html=True
        )

        section_heading(
            "IMAGE REPORT",
            "Detection summary",
            "Objects identified in the uploaded image."
        )

        c1, c2 = st.columns(2)

        with c1:

            metric_card(
                "Objects identified",
                sum(st.session_state.image_counts.values()),
                "Total detections"
            )

        with c2:

            metric_card(
                "Unique categories",
                len(st.session_state.image_counts),
                "Different object classes"
            )

        st.dataframe(
            pd.DataFrame([
                {
                    "Object": name,
                    "Count": count
                }
                for name, count
                in st.session_state.image_counts.items()
            ]),
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# VIDEO INTELLIGENCE PAGE
# --------------------------------------------------

elif page == "Video Intelligence":

    section_heading(
        "WORKSPACE / 02",
        "Video Intelligence",
        "Analyze video streams frame by frame and generate annotated output."
    )

    source = st.radio(
        "Select input source",
        ["Upload Video", "Video URL"],
        horizontal=True
    )

    video_file = None
    video_url = None

    left, right = st.columns([1.2, 0.8])

    with left:

        st.markdown("### Video input")

        if source == "Upload Video":

            video_file = st.file_uploader(
                "Upload your video",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                key="video_upload"
            )

        else:

            video_url = st.text_input(
                "Video URL",
                placeholder="Paste a public YouTube or direct video URL"
            )

            st.caption(
                "Some websites restrict downloading. "
                "Public supported URLs and direct video links work best."
            )

    with right:

        st.markdown("### Detection settings")

        video_confidence = st.slider(
            "Confidence threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05,
            key="video_confidence"
        )

        st.markdown("""
        <div class="feature-card">
            <div class="feature-title">Processing engine</div>
            <div class="feature-desc">
                YOLOv8 Nano<br>
                Frame-by-frame inference<br>
                H.264 video export
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="divider"></div>',
        unsafe_allow_html=True
    )

    analyze = st.button(
        "Start Video Analysis  →",
        use_container_width=True
    )

    if analyze:

        if source == "Upload Video" and video_file is None:

            st.warning("Please upload a video first.")

        elif source == "Video URL" and not video_url:

            st.warning("Please enter a video URL.")

        else:

            with tempfile.TemporaryDirectory() as temp_folder:

                try:

                    if source == "Upload Video":

                        input_path = os.path.join(
                            temp_folder,
                            video_file.name
                        )

                        with open(input_path, "wb") as file:
                            file.write(video_file.getbuffer())

                    else:

                        with st.spinner("Downloading source video..."):

                            input_path = download_video(
                                video_url,
                                temp_folder
                            )

                    st.success("Video source loaded.")

                    output_path = os.path.join(
                        temp_folder,
                        "annotated_video.mp4"
                    )

                    with st.spinner("Running object detection..."):

                        counts, frames = process_video(
                            input_path,
                            output_path,
                            video_confidence
                        )

                    with open(output_path, "rb") as file:
                        video_bytes = file.read()

                    st.session_state.video_result = video_bytes
                    st.session_state.video_counts = dict(counts)
                    st.session_state.video_frames = frames

                except Exception as error:

                    st.error(str(error))

    if st.session_state.video_result is not None:

        st.markdown(
            '<div class="divider"></div>',
            unsafe_allow_html=True
        )

        section_heading(
            "PROCESSED OUTPUT",
            "Your analyzed video",
            "Review and download your annotated video."
        )

        st.video(
            st.session_state.video_result,
            format="video/mp4"
        )

        st.download_button(
            "Download Analyzed Video",
            st.session_state.video_result,
            file_name="vision_x_annotated_video.mp4",
            mime="video/mp4",
            use_container_width=True
        )

        st.markdown(
            '<div class="divider"></div>',
            unsafe_allow_html=True
        )

        counts = st.session_state.video_counts

        c1, c2, c3 = st.columns(3)

        with c1:

            metric_card(
                "Frames processed",
                st.session_state.video_frames,
                "Video analysis"
            )

        with c2:

            metric_card(
                "Total detections",
                sum(counts.values()),
                "Across all frames"
            )

        with c3:

            metric_card(
                "Object categories",
                len(counts),
                "Unique classes"
            )

        if counts:

            st.markdown("### Detected object categories")

            st.dataframe(
                pd.DataFrame([
                    {
                        "Object": name,
                        "Total detections": count
                    }
                    for name, count in
                    Counter(counts).most_common()
                ]),
                use_container_width=True,
                hide_index=True
            )


# --------------------------------------------------
# ANALYTICS PAGE
# --------------------------------------------------

elif page == "Analytics":

    section_heading(
        "WORKSPACE / 03",
        "Detection Analytics",
        "Explore the object detection results collected during this session."
    )

    combined = Counter(
        st.session_state.image_counts
    )

    combined.update(
        st.session_state.video_counts
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        metric_card(
            "Total detections",
            sum(combined.values()),
            "Image and video"
        )

    with c2:

        metric_card(
            "Unique objects",
            len(combined),
            "Detected categories"
        )

    with c3:

        metric_card(
            "Video frames",
            st.session_state.video_frames,
            "Frames processed"
        )

    st.markdown(
        '<div class="divider"></div>',
        unsafe_allow_html=True
    )

    if combined:

        section_heading(
            "OBJECT DISTRIBUTION",
            "Detection breakdown",
            "Compare the number of detections for each object category."
        )

        chart_data = pd.DataFrame(
            list(combined.items()),
            columns=["Object", "Detections"]
        ).set_index("Object")

        st.bar_chart(
            chart_data,
            color="#C5F467"
        )

        st.dataframe(
            chart_data,
            use_container_width=True
        )

    else:

        st.info(
            "No analysis data available yet. "
            "Run an image or video detection first."
        )


# --------------------------------------------------
# SETTINGS PAGE
# --------------------------------------------------

elif page == "Settings":

    section_heading(
        "WORKSPACE / 04",
        "System Settings",
        "Model information and application configuration."
    )

    st.markdown("""
    <div class="feature-card">
        <div class="eyebrow">VISION ENGINE</div>
        <div class="feature-title">YOLOv8 Nano</div>
        <div class="feature-desc">
            Real-time object detection model used for image
            and video inference.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Model configuration")

    st.write("Model file: `yolov8n.pt`")
    st.write("Detection framework: Ultralytics YOLO")
    st.write("Image processing: OpenCV")
    st.write("Video encoding: H.264")
    st.write("Inference mode: Local processing")

    st.markdown(
        '<div class="divider"></div>',
        unsafe_allow_html=True
    )

    st.markdown("### Session controls")

    if st.button("Clear Session Results"):

        for key in [
            "image_result",
            "image_counts",
            "video_result",
            "video_counts",
            "video_frames",
            "total_detections"
        ]:

            st.session_state[key] = (
                {} if key.endswith("counts") else
                None if key.endswith("result") else
                0
            )

        st.success("Session results cleared.")
        st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    VISION X &nbsp; / &nbsp; AI COMPUTER VISION PLATFORM
    <br><br>
    SEE MORE. UNDERSTAND MORE.
</div>
""", unsafe_allow_html=True)
