"""
Eco-Eye: Smart Leaf Doctor (AR Plant Health Checker)
------------------------------------------------------
Flask backend that:
  1. Serves the page. The camera itself is opened in the BROWSER via
     getUserMedia (see static/js/script.js) — the server does NOT touch
     any webcam. This is what fixes the "black feed" issue: server-side
     OpenCV camera capture only ever worked if Flask happened to run on
     the same machine as a free, permitted, correctly-indexed webcam.
  2. Receives a single captured frame as a base64 JPEG from the browser
     and runs an HSV color-threshold analysis to estimate leaf health
     (green vs. yellow vs. brown pixel ratios), returning a JSON
     diagnosis (/scan_leaf).

Run with:  python app.py
Then open: http://127.0.0.1:5000
(Camera access requires https:// or http://localhost — plain http on a
LAN IP will be blocked by the browser.)
"""

import base64
import hashlib
import sys
import time
import traceback

import cv2
import numpy as np
import requests
from flask import Flask, jsonify, render_template, request

# Windows consoles often use a legacy codepage (cp1252/437) that can't
# print certain characters (em dashes, curly quotes, etc.), which would
# otherwise crash a bare print() with UnicodeEncodeError mid-request.
# Forcing UTF-8 here makes console logging crash-proof everywhere.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

app = Flask(__name__)

# Hardcoded per your request for local testing. If you ever share this
# project (zip it up, push to GitHub, etc.) swap this back to
# os.environ.get("PLANT_ID_API_KEY", "") and pass the key via an
# environment variable instead — a key sitting in a plain .py file will
# leak the moment the file is shared.
PLANT_ID_API_KEY = "7tbxC9raye6Sjtp8eIv9iMUJTqOPOe2UvtIM1ThFBXV9jCBVvZ"
PLANT_ID_ENDPOINT = "https://api.plant.id/v3/identification"

# Haar cascade for a quick "is there a person in frame" check. Skin tones
# sit in roughly the same HSV band as necrotic/brown leaf tissue, so without
# this a face would otherwise get color-thresholded and misdiagnosed as
# blight instead of being rejected as "not a leaf".
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if FACE_CASCADE.empty():
    print("[Eco-Eye] WARNING: face-detection cascade failed to load — the "
          "human-in-frame check will be skipped (everything still scans fine).")


def contains_human(frame: np.ndarray) -> bool:
    if FACE_CASCADE.empty():
        return False
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        return len(faces) > 0
    except cv2.error as exc:
        print(f"[Eco-Eye] Face detection failed, skipping this check: {exc}")
        return False


# ---------------------------------------------------------------------------
# Tree Species Matcher
# ---------------------------------------------------------------------------
# Rough shape-based lookup for common Indian trees/plants. Aspect ratio
# (length/width of the leaf's bounding box) and solidity (contour area vs.
# its convex hull area — low for toothed/serrated/compound leaves, high for
# smooth-edged ones) are enough to narrow it down without a trained model.
# This is a best-effort match, not a certified ID.
TREE_DB = [
    {
        "name": "Mango (Mangifera indica)",
        "ar": (3.3, 6.0), "sol": (0.90, 0.98),
        "advantages": ["Fast-growing shade tree", "Edible fruit with high commercial value",
                       "Leaves used in traditional/Ayurvedic remedies"],
        "disadvantages": ["Sap can irritate skin for some people", "Heavy leaf and fruit litter",
                           "Roots can damage nearby pavement over time"],
    },
    {
        "name": "Neem (Azadirachta indica)",
        "ar": (2.0, 3.5), "sol": (0.72, 0.87),
        "advantages": ["Natural pesticide and antibacterial properties", "Very drought tolerant",
                       "Improves soil quality as it decomposes"],
        "disadvantages": ["Bitter fruit drop can be messy", "Allelopathic — can inhibit some nearby plants",
                           "Can turn invasive outside its native range"],
    },
    {
        "name": "Peepal / Sacred Fig (Ficus religiosa)",
        "ar": (1.2, 1.8), "sol": (0.90, 0.97),
        "advantages": ["Long-lived with a large, cooling canopy", "Culturally and religiously significant",
                       "Supports birds and insects"],
        "disadvantages": ["Aggressive roots can damage foundations and pipes", "Hard to remove once mature",
                           "Needs a lot of open space"],
    },
    {
        "name": "Banyan (Ficus benghalensis)",
        "ar": (1.3, 1.8), "sol": (0.91, 0.98),
        "advantages": ["Massive shade canopy", "Aerial roots let it live for centuries",
                       "Rich habitat for local wildlife"],
        "disadvantages": ["Needs a very large space to grow", "Invasive root system",
                           "Not suitable for small gardens or near buildings"],
    },
    {
        "name": "Guava (Psidium guajava)",
        "ar": (1.8, 2.6), "sol": (0.86, 0.95),
        "advantages": ["Edible fruit, rich in vitamin C", "Leaves used in herbal tea and home remedies",
                       "Hardy and easy to grow"],
        "disadvantages": ["Prone to fruit fly infestation", "Can spread and become weedy in warm climates"],
    },
    {
        "name": "Hibiscus (Hibiscus rosa-sinensis)",
        "ar": (1.4, 2.0), "sol": (0.74, 0.87),
        "advantages": ["Ornamental flowers most of the year", "Used in hair oil and herbal tea",
                       "Attracts pollinators like bees and butterflies"],
        "disadvantages": ["Prone to aphids and mealybugs", "Individual flowers last only a day or two",
                           "Needs regular pruning to stay tidy"],
    },
    {
        "name": "Curry Leaf (Murraya koenigii)",
        "ar": (2.0, 3.0), "sol": (0.80, 0.91),
        "advantages": ["Everyday culinary staple in Indian cooking", "Used in hair-care and digestive remedies",
                       "Attracts butterflies"],
        "disadvantages": ["Sensitive to cold and frost", "Slow growing", "Susceptible to leaf-miner pests"],
    },
    {
        "name": "Money Plant / Pothos (Epipremnum aureum)",
        "ar": (1.1, 1.5), "sol": (0.92, 0.99),
        "advantages": ["Known for indoor air purification", "Very low maintenance",
                       "Grows easily in soil or plain water"],
        "disadvantages": ["Mildly toxic to pets if chewed", "Can turn invasive if it escapes outdoors"],
    },
    {
        "name": "Rose (Rosa spp.)",
        "ar": (1.6, 2.2), "sol": (0.78, 0.89),
        "advantages": ["Ornamental and fragrant flowers", "Commercial value (rose water, perfumes)",
                       "Wide variety of colors and forms"],
        "disadvantages": ["Thorny stems need careful handling", "Prone to black spot and powdery mildew",
                           "Needs regular watering and pruning"],
    },
    {
        "name": "Marigold (Tagetes spp.)",
        "ar": (2.2, 4.0), "sol": (0.50, 0.72),
        "advantages": ["Natural pest repellent when planted near vegetables", "Long-lasting, low-maintenance flowers",
                       "Used in traditional medicine and natural dyes"],
        "disadvantages": ["Strong scent some people dislike", "Prone to spider mites and powdery mildew in humidity",
                           "Mostly an annual — needs replanting each season"],
    },
]


def identify_tree(plant_mask: np.ndarray) -> dict | None:
    """Best-effort species guess from leaf silhouette shape. Not a trained
    classifier — just aspect ratio + solidity matched against TREE_DB, so
    treat the result as a hint rather than a certain ID."""
    try:
        # cv2.findContours returns 2 values on OpenCV 4.x but 3 on 3.x —
        # handle both instead of crashing on whichever one isn't installed.
        found = cv2.findContours(plant_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = found[1] if len(found) == 3 else found[0]
        if not contours:
            return None

        leaf = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(leaf)
        if area < 400:
            return None

        _, _, w, h = cv2.boundingRect(leaf)
        aspect_ratio = max(w, h) / max(min(w, h), 1)

        hull_area = cv2.contourArea(cv2.convexHull(leaf))
        solidity = (area / hull_area) if hull_area else 0

        best_match, best_score = None, float("inf")
        for tree in TREE_DB:
            ar_mid = sum(tree["ar"]) / 2
            sol_mid = sum(tree["sol"]) / 2
            ar_span = tree["ar"][1] - tree["ar"][0]
            sol_span = tree["sol"][1] - tree["sol"][0]
            score = ((aspect_ratio - ar_mid) / ar_span) ** 2 + ((solidity - sol_mid) / sol_span) ** 2
            if score < best_score:
                best_match, best_score = tree, score

        confidence_pct = max(35, min(90, round(90 - best_score * 25)))
        return {
            "name": best_match["name"],
            "common_name": None,
            "source": "shape-heuristic",
            "confidence_pct": confidence_pct,
            "advantages": best_match["advantages"],
            "disadvantages": best_match["disadvantages"],
        }
    except Exception as exc:
        print(f"[Eco-Eye] Local shape matcher failed, skipping species ID: {exc}")
        return None


# ---------------------------------------------------------------------------
# Plant.id species lookup (real ID, uses your API key/quota)
# ---------------------------------------------------------------------------
# Cache recent lookups by image content so re-scanning the same frame
# (double-clicking "Scan Again", the dramatic-pause retry, etc.) doesn't
# burn a second credit on a free-tier key.
_ID_CACHE: dict = {}
_ID_CACHE_TTL_SECONDS = 300


def _curated_pros_cons(scientific_name: str, common_names: list) -> dict | None:
    """See if Plant.id's result lines up with a species we already have
    hand-written advantages/disadvantages for."""
    candidates = [n.lower() for n in [scientific_name, *common_names] if n]
    for tree in TREE_DB:
        tree_label = tree["name"].lower()
        short_name = tree_label.split(" (")[0]
        if any(c in tree_label or short_name in c for c in candidates):
            return tree
    return None


def _fallback_pros_cons(details: dict) -> tuple:
    """No curated entry for this species — build a lighter summary from
    whatever fields Plant.id returned instead of leaving it empty."""
    advantages = []

    edible = details.get("edible_parts")
    if edible:
        advantages.append(f"Edible parts reported: {', '.join(edible)}")

    description = details.get("description")
    if isinstance(description, dict) and description.get("value"):
        snippet = description["value"].strip()
        if len(snippet) > 180:
            snippet = snippet[:180].rsplit(" ", 1)[0] + "…"
        advantages.append(snippet)

    if not advantages:
        advantages.append("Species recognized — no extra care details were returned for it.")

    disadvantages = ["No curated pros/cons list for this species yet — treat this as a general pointer, not advice."]
    return advantages, disadvantages


def plant_id_lookup(jpeg_bytes: bytes) -> dict | None:
    """Ask Plant.id for a real species match. Returns None on any failure
    (missing key, network error, empty quota, no match) so the caller can
    silently fall back to the local shape-based guesser — a hiccup here
    should never take down the scan."""
    if not PLANT_ID_API_KEY:
        return None  # startup banner already told you this — see __main__ below

    cache_key = hashlib.sha256(jpeg_bytes).hexdigest()
    cached = _ID_CACHE.get(cache_key)
    if cached and time.time() - cached[0] < _ID_CACHE_TTL_SECONDS:
        return cached[1]

    try:
        resp = requests.post(
            PLANT_ID_ENDPOINT,
            params={"details": "common_names,url,description,edible_parts"},
            headers={"Api-Key": PLANT_ID_API_KEY, "Content-Type": "application/json"},
            json={"images": [base64.b64encode(jpeg_bytes).decode("ascii")], "similar_images": False},
            timeout=10,
        )
    except requests.RequestException as exc:
        print(f"[Plant.id] Network error, falling back to local guesser: {exc}")
        return None

    if resp.status_code == 401:
        print("[Plant.id] 401 Unauthorized — your PLANT_ID_API_KEY is missing/invalid. "
              "Falling back to local guesser.")
        return None
    if resp.status_code == 429:
        print("[Plant.id] 429 Too Many Requests — free-tier quota likely exhausted. "
              "Falling back to local guesser.")
        return None
    if not resp.ok:
        print(f"[Plant.id] API returned {resp.status_code}: {resp.text[:300]} — falling back to local guesser.")
        return None

    payload = resp.json()

    try:
        if payload.get("result", {}).get("is_plant", {}).get("binary") is False:
            print("[Plant.id] Server-side model says this isn't a plant — falling back to local guesser.")
            return None

        suggestions = payload.get("result", {}).get("classification", {}).get("suggestions", [])
        if not suggestions:
            print("[Plant.id] No suggestions returned — falling back to local guesser.")
            return None

        top = suggestions[0]
        probability = top.get("probability", 0)

        # A very low-confidence top guess is worse than no guess — don't present
        # it as a real identification.
        if probability < 0.10:
            print(f"[Plant.id] Top match '{top.get('name')}' only {probability:.0%} confident — "
                  f"too low to trust, falling back to local guesser.")
            return None

        details = top.get("details") or {}
        common_names = details.get("common_names") or []

        curated = _curated_pros_cons(top.get("name", ""), common_names)
        if curated:
            advantages, disadvantages = curated["advantages"], curated["disadvantages"]
        else:
            advantages, disadvantages = _fallback_pros_cons(details)

        match = {
            "name": top.get("name", "Unknown species"),
            "common_name": common_names[0] if common_names else None,
            "source": "plant.id",
            "confidence_pct": round(probability * 100),
            "advantages": advantages,
            "disadvantages": disadvantages,
        }

        print(f"[Plant.id] Matched '{match['name']}' ({match['confidence_pct']}% confidence).")
        _ID_CACHE[cache_key] = (time.time(), match)
        return match
    except Exception as exc:
        print(f"[Plant.id] Unexpected response shape, falling back to local guesser: {exc}")
        return None


# ---------------------------------------------------------------------------
# Leaf Analysis Engine
# ---------------------------------------------------------------------------
# Diagnosis knowledge base keyed by a short "condition code".
DIAGNOSIS_DB = {
    "healthy": {
        "status": "Healthy",
        "disease": "No disease detected",
        "confidence_label": "Leaf tissue is predominantly green and uniform.",
        "treatment": "No treatment needed. Maintain regular watering and sunlight.",
    },
    "fungal": {
        "status": "Infected",
        "disease": "Fungal Leaf Spot",
        "confidence_label": "Noticeable brown/necrotic spotting detected on the leaf surface.",
        "treatment": "Apply a copper-based fungicide. Remove and destroy infected leaves. "
                      "Improve air circulation around the plant.",
    },
    "nutrient": {
        "status": "Stressed",
        "disease": "Nitrogen / Nutrient Deficiency",
        "confidence_label": "Yellowing (chlorosis) detected with low brown-spot ratio.",
        "treatment": "Apply a balanced nitrogen-rich fertilizer. Check soil pH and drainage.",
    },
    "blight": {
        "status": "Critical",
        "disease": "Possible Blight / Advanced Infection",
        "confidence_label": "High ratio of dark/brown necrotic tissue across the leaf.",
        "treatment": "Isolate the plant immediately. Remove severely affected leaves. "
                      "Apply a systemic fungicide.",
    },
    "no_leaf": {
        "status": "Unknown",
        "disease": "No leaf detected in frame",
        "confidence_label": "Not enough green plant tissue found in the camera view.",
        "treatment": "Hold a leaf clearly in front of the camera, fill the frame, and scan again.",
    },
    "human_detected": {
        "status": "Unknown",
        "disease": "That's a person, not a leaf",
        "confidence_label": "A face was detected in the frame instead of plant material.",
        "treatment": "Please point the camera at a leaf and scan again.",
    },
}


def analyze_leaf(frame: np.ndarray, jpeg_bytes: bytes | None = None) -> dict:
    """Analyze a BGR frame and return a diagnosis dict.

    Approach (classic CV, no ML model required):
      1. Convert to HSV — hue-based thresholds are more lighting-robust
         than RGB for foliage color segmentation.
      2. Mask three color bands: green (healthy), yellow (early stress /
         nutrient deficiency), brown/dark (necrosis / fungal spots).
      3. Compute each band's share of total detected plant-tissue pixels.
      4. Map the ratios to a diagnosis via simple, explainable thresholds.
    """
    if contains_human(frame):
        return {**DIAGNOSIS_DB["human_detected"], "metrics": {}, "code": "human_detected"}

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # --- Green: healthy chlorophyll-rich tissue ---
    green_mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))

    # --- Yellow: chlorosis / early nutrient stress ---
    yellow_mask = cv2.inRange(hsv, np.array([20, 40, 40]), np.array([34, 255, 255]))

    # --- Brown/dark: necrotic tissue, fungal spots, blight ---
    brown_mask = cv2.inRange(hsv, np.array([0, 40, 20]), np.array([20, 255, 180]))

    green_px = int(cv2.countNonZero(green_mask))
    yellow_px = int(cv2.countNonZero(yellow_mask))
    brown_px = int(cv2.countNonZero(brown_mask))

    plant_px = green_px + yellow_px + brown_px
    total_px = frame.shape[0] * frame.shape[1]
    plant_coverage = (plant_px / total_px) if total_px else 0

    metrics = {
        "green_pixels": green_px,
        "yellow_pixels": yellow_px,
        "brown_pixels": brown_px,
        "plant_coverage_pct": round(plant_coverage * 100, 2),
    }

    # Not enough plant material visible -> can't diagnose
    if plant_px < 500 or plant_coverage < 0.02:
        return {**DIAGNOSIS_DB["no_leaf"], "metrics": metrics, "code": "no_leaf"}

    brown_ratio = brown_px / plant_px
    yellow_ratio = yellow_px / plant_px
    green_ratio = green_px / plant_px

    metrics["brown_ratio"] = round(brown_ratio, 3)
    metrics["yellow_ratio"] = round(yellow_ratio, 3)
    metrics["green_ratio"] = round(green_ratio, 3)

    # Simple, tunable decision tree
    if brown_ratio > 0.35:
        code = "blight"
    elif brown_ratio > 0.12:
        code = "fungal"
    elif yellow_ratio > 0.25:
        code = "nutrient"
    else:
        code = "healthy"

    result = {**DIAGNOSIS_DB[code], "metrics": metrics, "code": code}

    tree_match = None
    if jpeg_bytes:
        tree_match = plant_id_lookup(jpeg_bytes)
    if not tree_match:
        plant_mask = cv2.bitwise_or(cv2.bitwise_or(green_mask, yellow_mask), brown_mask)
        tree_match = identify_tree(plant_mask)
    if tree_match:
        result["tree_match"] = tree_match

    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/scan_leaf", methods=["POST"])
def scan_leaf():
    data = request.get_json(silent=True) or {}
    image_data = data.get("image", "")

    if not image_data:
        return jsonify({
            "status": "Error",
            "disease": "No image received",
            "confidence_label": "The browser didn't send a captured frame.",
            "treatment": "Make sure camera access is allowed for this page, then try again.",
            "metrics": {},
            "code": "error",
        }), 400

    try:
        # image_data looks like "data:image/jpeg;base64,/9j/4AAQ..."
        header, encoded = image_data.split(",", 1) if "," in image_data else ("", image_data)
        img_bytes = base64.b64decode(encoded)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        frame = None

    if frame is None:
        return jsonify({
            "status": "Error",
            "disease": "Could not decode image",
            "confidence_label": "The captured frame was invalid or corrupted.",
            "treatment": "Try scanning again.",
            "metrics": {},
            "code": "error",
        }), 400

    try:
        result = analyze_leaf(frame, jpeg_bytes=img_bytes)
    except Exception as exc:
        # Whatever went wrong, the frontend always gets valid JSON back
        # instead of an HTML error page (which is what was showing up as
        # the generic "Connection failed" message in the UI). The exact
        # error is shown in the modal itself too, not just the terminal,
        # so you never have to go hunting for it.
        print("[Eco-Eye] analyze_leaf() crashed:")
        print(traceback.format_exc())
        return jsonify({
            "status": "Error",
            "disease": "Analysis failed",
            "confidence_label": f"{type(exc).__name__}: {exc}",
            "treatment": "Send this exact error message back for a fix.",
            "metrics": {},
            "code": "error",
        }), 500

    return jsonify(result)


if __name__ == "__main__":
    if PLANT_ID_API_KEY:
        print(f"[Eco-Eye] Plant.id species ID: ENABLED (key ends in ...{PLANT_ID_API_KEY[-4:]})")
    else:
        print("[Eco-Eye] Plant.id species ID: DISABLED — PLANT_ID_API_KEY is not set in this shell.")
        print("[Eco-Eye] Using the local shape-based guesser instead (rougher, and only")
        print("[Eco-Eye] knows the 9 species in TREE_DB — e.g. it does NOT know marigold).")
        print('[Eco-Eye] Fix: export PLANT_ID_API_KEY="your_key_here"  then restart this app.')

    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)