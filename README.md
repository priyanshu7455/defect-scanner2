---
title: AI Defect Scanner
emoji: ⚡
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# ⚡ AI Defect Scanner

A simple, free, deployable **Gradio** demo that uses a **YOLOv8** model to detect
surface defects on metal parts, trained on the **NEU Metal Surface Defects**
dataset (6 classes: `crazing`, `inclusion`, `patches`, `pitted_surface`,
`rolled-in_scale`, `scratches`).

Upload an **image** or a **short video** and the app will:
- Draw bounding boxes + class name + confidence score on every detected defect
- Show the annotated result directly in the browser
- Show a summary table: defect type, how many were found, average confidence

No paid APIs, no paid database — everything runs locally or on Hugging Face
Spaces' free CPU tier.

---

## 📁 Files in this project

| File | Purpose |
|---|---|
| `app.py` | The full Gradio app (single file, commented) |
| `requirements.txt` | Python packages needed to run the app |
| `best.pt` | **You provide this** — your trained YOLOv8 weights file |
| `README.md` | This file |

⚠️ **Important:** `best.pt` must sit in the **same folder** as `app.py`. This repo
does not include it — copy your trained weights file in before running.

---

## 🖥️ Running it locally

### 1. Install Python
Make sure you have **Python 3.9–3.11** installed.

### 2. Create a project folder and add your files
Put `app.py`, `requirements.txt`, and your trained `best.pt` all in the same
folder.

### 3. (Recommended) Create a virtual environment
```bash
python -m venv venv

# Activate it:
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
```

### 4. Install the dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the app
```bash
python app.py
```

### 6. Open it in your browser
Gradio will print a local URL in the terminal, usually:
```
http://127.0.0.1:7860
```
Open that link, upload an image or a short video, and click **⚡ RUN SCAN**.

---

## ☁️ Deploying to Hugging Face Spaces (Free CPU tier)

### 1. Create a Hugging Face account
Go to [huggingface.co](https://huggingface.co) and sign up (it's free).

### 2. Create a new Space
- Click your profile picture → **New Space**
- Give it a name (e.g. `ai-defect-scanner`)
- **SDK:** choose **Gradio**
- **Hardware:** choose **CPU basic (free)**
- Click **Create Space**

### 3. Upload your files
In your new Space, go to the **Files** tab and click **Add file → Upload files**.
Upload all of these:
- `app.py`
- `requirements.txt`
- `README.md` (this file — it already has the metadata Hugging Face needs at the top)
- `best.pt` (your trained model weights)

Alternatively, if you're comfortable with `git`, you can clone the Space's git
repo and push the files:
```bash
git clone https://huggingface.co/spaces/<your-username>/ai-defect-scanner
cd ai-defect-scanner
# copy app.py, requirements.txt, best.pt, README.md into this folder
git add .
git commit -m "Add AI Defect Scanner app"
git push
```

### 4. Wait for the build
The Space will automatically install everything from `requirements.txt` and
launch `app.py`. This takes a few minutes the first time. You can watch
progress in the **Logs** tab.

### 5. Done!
Once the build finishes, your Space's page will show the live app — share
the URL with anyone.

---

## ⚠️ Notes & Limitations (it's a demo, not production)

- **Video speed:** the app runs the model on *every* frame, which is fine for
  short clips (a few seconds) on free CPU hardware, but will be slow for long
  videos. Keep test clips short.
- **Confidence threshold:** set to `0.25` in `app.py` — lower it to catch more
  (possibly false) detections, raise it to be stricter. Search for `conf=0.25`
  in `app.py` to change it.
- **CPU only:** free Hugging Face Spaces don't include a GPU, so inference is
  slower than on your own GPU machine — this is expected for a free demo.
- **No database/auth:** this app doesn't save uploads or results anywhere; it's
  a stateless single-session demo.

---

## 🎨 Customizing the look

All the dark/neon styling lives in `app.py`:
- `theme = gr.themes.Base(...)` — colors, fonts, borders
- `custom_css = """ ... """` — glow effects, header, table styling

Change the hex color codes (like `#1de9ff` for cyan or `#7d5fff` for purple)
to restyle the whole app.
