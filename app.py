"""
================================================================
 AI DEFECT SCANNER  —  Real-Time Industrial Defect Detection Demo
================================================================
A simple Gradio web app that uses a YOLOv8 model (trained on the
NEU Metal Surface Defects dataset) to detect surface defects in
an uploaded IMAGE or VIDEO.

6 defect classes:
  crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches

This file is written to be beginner-friendly: every section is
explained with comments. Read top to bottom!
"""

import os
import cv2
import pandas as pd
import gradio as gr
from ultralytics import YOLO


# ==================================================================
# 1. LOAD THE TRAINED YOLOv8 MODEL
# ==================================================================
# We expect "best.pt" (your trained weights) to sit next to this file.
MODEL_PATH = "best.pt"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Could not find '{MODEL_PATH}'. Make sure your trained weights "
        f"file is placed in the SAME FOLDER as app.py before running."
    )

# Loading the model happens once, when the app starts (not on every click).
model = YOLO(MODEL_PATH)

# A fixed, distinct color per defect class, used to color the results
# table text. Chosen for maximum readability on a dark panel.
DEFECT_COLORS = {
    "crazing": "#22D3EE",       # cyan
    "inclusion": "#34D399",     # emerald
    "patches": "#FBBF24",       # amber
    "pitted_surface": "#F472B6",  # pink
    "rolled-in_scale": "#A78BFA", # violet
    "scratches": "#60A5FA",     # blue
}


# ==================================================================
# 2. HELPER FUNCTION: build a clean summary table from detections
# ==================================================================
def build_summary_table(class_names_found, confidences_found):
    """
    Takes a flat list of detected class names + their confidence scores
    (gathered from one image OR every frame of a video) and returns a
    pandas DataFrame with columns: Defect Type | Count | Avg Confidence
    """
    # If nothing was detected, show a friendly "all clear" row.
    if len(class_names_found) == 0:
        return pd.DataFrame(
            [["✅ No defects detected", "-", "-"]],
            columns=["Defect Type", "Count", "Avg Confidence"],
        )

    df = pd.DataFrame({"class": class_names_found, "confidence": confidences_found})

    # Group by defect class -> count how many times it appeared + average confidence
    summary = (
        df.groupby("class")["confidence"]
        .agg(["count", "mean"])
        .reset_index()
        .sort_values("count", ascending=False)
    )

    rows = []
    for _, row in summary.iterrows():
        label = f"🔴 {row['class']}"
        rows.append([label, int(row["count"]), f"{row['mean'] * 100:.1f}%"])

    return pd.DataFrame(rows, columns=["Defect Type", "Count", "Avg Confidence"])


# ==================================================================
# 3. IMAGE DETECTION FUNCTION
# ==================================================================
def detect_on_image(input_image, conf_threshold=0.25):
    """
    Runs the YOLOv8 model on a single uploaded image.
    Args:
        - input_image: the uploaded image
        - conf_threshold: only keep detections the model is at least this
          confident about (0.0 - 1.0). Lower it to see weaker/borderline
          detections that would otherwise be hidden.
    Returns:
        - annotated_rgb: the image with bounding boxes drawn (for display)
        - table: a pandas DataFrame summarizing detections
    """
    if input_image is None:
        return None, build_summary_table([], [])

    results = model.predict(source=input_image, conf=conf_threshold, verbose=False)
    result = results[0]

    # result.plot() returns a numpy image (BGR format, like OpenCV) with
    # boxes + class labels + confidence scores already drawn on it.
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # Collect every detection's class name + confidence for the table.
    class_names_found = []
    confidences_found = []
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_names_found.append(model.names[cls_id])
            confidences_found.append(conf)

    table = build_summary_table(class_names_found, confidences_found)
    return annotated_rgb, table


# ==================================================================
# 4. VIDEO DETECTION FUNCTION
# ==================================================================
def detect_on_video(input_video_path, conf_threshold=0.25, progress=gr.Progress()):
    """
    Runs the YOLOv8 model on every frame of a short uploaded video.
    Args:
        - input_video_path: path to the uploaded video
        - conf_threshold: only keep detections the model is at least this
          confident about (0.0 - 1.0).
    Returns:
        - output_path: path to a new video file with boxes drawn on every frame
        - table: a pandas DataFrame summarizing detections across the whole video

    NOTE: This is a simple demo. It runs the model on EVERY frame, which
    is fine for short clips (a few seconds) on a free CPU, but will be
    slow for long videos. Keep test clips short (under ~10 seconds).
    """
    if input_video_path is None:
        return None, build_summary_table([], [])

    cap = cv2.VideoCapture(input_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    # Set up the output video writer. mp4v codec -> .mp4 file that plays
    # in the browser and works on Hugging Face Spaces free tier.
    output_path = "output_scanned.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    all_class_names = []
    all_confidences = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # no more frames

        # Run YOLO on this single frame.
        results = model.predict(source=frame, conf=conf_threshold, verbose=False)
        result = results[0]

        annotated_bgr = result.plot()
        writer.write(annotated_bgr)

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                all_class_names.append(model.names[cls_id])
                all_confidences.append(conf)

        frame_idx += 1
        # Update the progress bar shown in the Gradio UI.
        progress(frame_idx / total_frames, desc=f"⚡ Scanning frame {frame_idx}/{total_frames}")

    cap.release()
    writer.release()

    table = build_summary_table(all_class_names, all_confidences)
    return output_path, table


# ==================================================================
# 5. CUSTOM DARK / NEON THEME
# ==================================================================
# gr.themes.Base is the most "blank slate" built-in theme, so we can
# fully restyle it into ONE clean, high-contrast, professional dark theme.
# We lean almost entirely on Gradio's built-in theme system (the .set()
# call below) because those values are guaranteed to reach every
# component correctly — that's the fix for the "nothing is visible"
# issue: hand-written CSS selectors don't always reach inside Gradio's
# internal components, but theme tokens always do.
theme = gr.themes.Base(
    primary_hue="cyan",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#0B0F14",
    body_background_fill_dark="#0B0F14",
    background_fill_primary="#141922",
    background_fill_primary_dark="#141922",
    background_fill_secondary="#171E2A",
    background_fill_secondary_dark="#171E2A",
    block_background_fill="#141922",
    block_background_fill_dark="#141922",
    block_border_color="#232A35",
    block_border_color_dark="#232A35",
    block_label_text_color="#94A3B8",
    block_label_text_color_dark="#94A3B8",
    block_title_text_color="#F1F5F9",
    block_title_text_color_dark="#F1F5F9",
    border_color_accent="#22D3EE",
    border_color_primary="#232A35",
    button_primary_background_fill="#22D3EE",
    button_primary_background_fill_hover="#67E8F9",
    button_primary_text_color="#0B0F14",
    button_primary_border_color="#22D3EE",
    body_text_color="#F1F5F9",
    body_text_color_dark="#F1F5F9",
    body_text_color_subdued="#94A3B8",
    body_text_color_subdued_dark="#94A3B8",
    input_background_fill="#171E2A",
    input_background_fill_dark="#171E2A",
)

# ==================================================================
# 6. CUSTOM CSS — only for things the theme system doesn't cover
#    (the header banner, footer strip, table row colors). Kept minimal
#    on purpose so nothing here can accidentally hide content.
# ==================================================================
custom_css = """
#header-box {
    text-align: center;
    padding: 24px 10px 6px 10px;
}
#header-title {
    font-size: 2.1rem;
    font-weight: 700;
    letter-spacing: 0.3px;
    color: #F1F5F9;
    margin: 0;
}
#header-title span {
    color: #22D3EE;
}
#header-tagline {
    color: #94A3B8;
    margin-top: 6px;
    font-size: 0.95rem;
}

table thead th {
    color: #22D3EE !important;
    font-weight: 700 !important;
}
table tbody tr:hover {
    background-color: rgba(34, 211, 238, 0.08) !important;
}

#footer-strip {
    text-align: center;
    color: #4B5563;
    font-size: 0.78rem;
    margin-top: 14px;
}
"""


# ==================================================================
# 7. BUILD THE GRADIO INTERFACE
# ==================================================================
with gr.Blocks(theme=theme, css=custom_css, title="AI Defect Scanner") as demo:

    # ---- Header ----
    gr.HTML(
        """
        <div id="header-box">
            <div id="header-title">🔍 <span>Defect</span> Scanner</div>
            <div id="header-tagline">
                Upload a surface image or video — get instant defect detection
            </div>
        </div>
        """
    )

    # ---- Tabs: Image scan / Video scan ----
    with gr.Tabs():

        # ============== IMAGE TAB ==============
        with gr.TabItem("🖼️ Image Scan"):
            with gr.Row():
                with gr.Column(scale=1):
                    image_input = gr.Image(
                        type="numpy",
                        label="⬆️ Upload Surface Image",
                    )
                    image_conf_slider = gr.Slider(
                        minimum=0.01,
                        maximum=0.95,
                        value=0.25,
                        step=0.01,
                        label="🎚️ Confidence Threshold",
                        info="Lower this to reveal weaker / borderline detections the model isn't very sure about.",
                    )
                    image_button = gr.Button("🔍 Scan for Defects", variant="primary")
                with gr.Column(scale=1):
                    image_output = gr.Image(label="🔍 Scan Result")

            gr.Markdown("### 📊 Detection Report")
            image_table = gr.Dataframe(
                headers=["Defect Type", "Count", "Avg Confidence"],
                label="Defects Found",
                interactive=False,
            )

            image_button.click(
                fn=detect_on_image,
                inputs=[image_input, image_conf_slider],
                outputs=[image_output, image_table],
            )

        # ============== VIDEO TAB ==============
        with gr.TabItem("🎥 Video Scan"):
            with gr.Row():
                with gr.Column(scale=1):
                    video_input = gr.Video(label="⬆️ Upload Short Video (a few seconds)")
                    video_conf_slider = gr.Slider(
                        minimum=0.01,
                        maximum=0.95,
                        value=0.25,
                        step=0.01,
                        label="🎚️ Confidence Threshold",
                        info="Lower this to reveal weaker / borderline detections the model isn't very sure about.",
                    )
                    video_button = gr.Button("🔍 Scan for Defects", variant="primary")
                with gr.Column(scale=1):
                    video_output = gr.Video(label="🔍 Scan Result")

            gr.Markdown("### 📊 Detection Report")
            video_table = gr.Dataframe(
                headers=["Defect Type", "Count", "Avg Confidence"],
                label="Defects Found (across all frames)",
                interactive=False,
            )

            video_button.click(
                fn=detect_on_video,
                inputs=[video_input, video_conf_slider],
                outputs=[video_output, video_table],
            )

    gr.HTML(
        '<div id="footer-strip">YOLOv8n &nbsp;·&nbsp; trained on NEU Metal Surface Defects '
        "&nbsp;·&nbsp; runs 100% free & local 🌱</div>"
    )


# ==================================================================
# 8. LAUNCH THE APP
# ==================================================================
if __name__ == "__main__":
        demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))