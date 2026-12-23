# 🌿 Eco-Eye: Smart Leaf Doctor (AR Plant Health Checker)

A futuristic, camera-based leaf health scanner built with Flask + OpenCV on the
backend and a sci-fi themed HTML/CSS/JS frontend.

## Features
- **Live camera feed** opened in the browser via `getUserMedia` (works on
  desktop and mobile, no server-side camera access needed).
- **Human-in-frame guard**: rejects the scan with a friendly nudge if a face
  is detected instead of a leaf.
- **Leaf disease scanner**: HSV color-threshold analysis (green vs. yellow vs.
  brown/necrotic pixel ratios) classifies the leaf as Healthy, Nutrient
  Deficient, Fungal Spot, or Blight — with a treatment recommendation.
- **Species identification**: identifies the plant via the Plant.id API (if
  a key is configured) and shows its advantages/disadvantages, falling back
  to a local shape-based guess otherwise.
- **Shutter + sci-fi loader animation** on scan, and a clean result modal.

## Project structure
```
eco_eye_leaf_doctor/
├── app.py                 # Flask backend (analysis + Plant.id routes)
├── requirements.txt
├── templates/
│   └── index.html         # Main UI
└── static/
    ├── css/style.css      # Sci-fi dark theme + animations
    └── js/script.js       # Camera, shutter/loader/modal + fetch logic
```

## Setup

1. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Set your Plant.id API key** for real species identification.
   Without this, the app still works — it just falls back to a rougher,
   local shape-based guess.
   ```bash
   export PLANT_ID_API_KEY="your_key_here"      # Windows: set PLANT_ID_API_KEY=your_key_here
   ```

4. **Run the app**
   ```bash
   python app.py
   ```

5. **Open in your browser**
   ```
   http://127.0.0.1:5000
   ```

   The browser will prompt for camera permission the first time — allow it.
   Camera access only works over `https://` or `http://localhost`; a plain
   `http://` LAN IP will be blocked by the browser.

## How the diagnosis works

`analyze_leaf()` in `app.py` converts each captured frame to HSV and masks
three color bands:

| Band   | HSV Hue range | Meaning                          |
|--------|---------------|-----------------------------------|
| Green  | 35–85         | Healthy chlorophyll-rich tissue   |
| Yellow | 20–34         | Chlorosis / nutrient stress       |
| Brown  | 0–20 (low V)  | Necrosis / fungal spots / blight  |

The ratio of brown/yellow pixels to total plant-tissue pixels decides the
diagnosis via a simple, tunable threshold tree — no ML model or internet
connection required. You can freely adjust the HSV ranges and thresholds in
`analyze_leaf()` to better match your camera, lighting, and target plant
species.

## How species identification works

If `PLANT_ID_API_KEY` is set, each scan is sent to the
[Plant.id](https://plant.id) API for a real identification. The match is
looked up against a small hand-written table (`TREE_DB` in `app.py`) for
advantages/disadvantages; species not in that table get a lighter summary
built from whatever Plant.id returns (edible parts, description, etc.).
Repeated scans of the same frame are cached briefly so they don't cost
extra API credits.

Without a key — or if the API call fails or the free-tier quota runs out —
`identify_tree()` kicks in instead: a local, offline guess based on the
leaf silhouette's aspect ratio and solidity against the same table. It's a
reasonable hint, not a certified ID, so results are always labeled with
their confidence and source.

## Notes & tips
- Works best with good, even lighting and the leaf filling most of the frame.
- This uses classical computer vision for disease detection (color
  thresholding), not a trained deep-learning model — it's a lightweight,
  fast, fully local heuristic intended for demos and prototyping.

