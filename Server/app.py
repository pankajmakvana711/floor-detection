from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from ultralytics import YOLO
from flask.json.provider import DefaultJSONProvider
import os
import cv2
import numpy as np

class NumpyJSONProvider(DefaultJSONProvider):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

app = Flask(__name__)
app.json_provider_class = NumpyJSONProvider
app.json = NumpyJSONProvider(app)
CORS(app)

model = YOLO("yolov8n.pt")

ROOM_OBJECTS = [
    "bed", "chair", "couch", "sofa", "dining table", "tv", "laptop",
    "keyboard", "mouse", "book", "potted plant", "vase",
    "clock", "refrigerator", "microwave", "oven", "sink",
    "toilet", "teddy bear", "lamp"
]

REGION_COLORS = {
    "Floor":      (245, 158,  11),
    "Ceiling":    ( 96, 165, 250),
    "Left Wall":  (167, 139, 250),
    "Right Wall": ( 52, 211, 153),
    "Front Wall": (248, 113, 113),
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def line_angle(x1, y1, x2, y2):
    return np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1) + 1e-6))

def line_center(x1, y1, x2, y2):
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def dominant_y(lines):
    """Average Y-center of a list of lines."""
    return float(np.mean([(y1 + y2) / 2 for x1, y1, x2, y2 in lines]))

def dominant_x(lines):
    """Average X-center of a list of lines."""
    return float(np.mean([(x1 + x2) / 2 for x1, y1, x2, y2 in lines]))

def cluster_lines_by_position(lines, axis="y", n_clusters=2):
    """
    Simple 1-D k-means to split lines into n groups by Y or X position.
    Returns list of groups (each group is a list of lines).
    """
    if not lines:
        return []
    positions = np.array(
        [(y1 + y2) / 2 if axis == "y" else (x1 + x2) / 2
         for x1, y1, x2, y2 in lines], dtype=np.float32
    ).reshape(-1, 1)

    n_clusters = min(n_clusters, len(lines))
    criteria   = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, labels, _ = cv2.kmeans(positions, n_clusters, None, criteria, 10,
                               cv2.KMEANS_RANDOM_CENTERS)
    groups = [[] for _ in range(n_clusters)]
    for i, line in enumerate(lines):
        groups[labels[i][0]].append(line)
    return groups


# ── Core detection ────────────────────────────────────────────────────────────

def detect_room_regions(img):
    """
    Detect actual room regions from the image using edges + lines.
    Returns a dict: { "Floor": (x1,y1,x2,y2), "Ceiling": ..., ... }
    Only regions that are confidently detected are returned.
    """
    h, w = img.shape[:2]
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 40, 120, apertureSize=3)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=60,
        minLineLength=w // 8,
        maxLineGap=30
    )

    h_lines, v_lines, d_lines = [], [], []

    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]
            angle = line_angle(x1, y1, x2, y2)
            if angle < 18:
                h_lines.append((x1, y1, x2, y2))
            elif angle > 72:
                v_lines.append((x1, y1, x2, y2))
            else:
                d_lines.append((x1, y1, x2, y2))

    regions = {}

    # ── Floor & Ceiling from horizontal lines ────────────────────────
    if len(h_lines) >= 2:
        groups = cluster_lines_by_position(h_lines, axis="y", n_clusters=2)
        ys = sorted([dominant_y(g) for g in groups if g])

        if len(ys) >= 2:
            top_y    = ys[0]   # candidate ceiling boundary
            bottom_y = ys[-1]  # candidate floor boundary

            # Ceiling: only if top_y is in top 45% of image
            if top_y < h * 0.45:
                regions["Ceiling"] = (0, 0, w, int(top_y))

            # Floor: only if bottom_y is in bottom 45% of image
            if bottom_y > h * 0.55:
                regions["Floor"] = (0, int(bottom_y), w, h)

        elif len(ys) == 1:
            y = ys[0]
            if y < h * 0.40:
                regions["Ceiling"] = (0, 0, w, int(y))
            elif y > h * 0.60:
                regions["Floor"] = (0, int(y), w, h)

    # Fallback: if no strong horizontal lines, use edge density
    if "Floor" not in regions:
        bottom_strip = edges[int(h * 0.65):, :]
        if np.count_nonzero(bottom_strip) / bottom_strip.size > 0.03:
            regions["Floor"] = (0, int(h * 0.70), w, h)

    if "Ceiling" not in regions:
        top_strip = edges[:int(h * 0.25), :]
        if np.count_nonzero(top_strip) / top_strip.size > 0.02:
            regions["Ceiling"] = (0, 0, w, int(h * 0.22))

    # ── Walls from vertical lines ────────────────────────────────────
    ceiling_bottom = regions["Ceiling"][3] if "Ceiling" in regions else int(h * 0.15)
    floor_top      = regions["Floor"][1]   if "Floor"   in regions else int(h * 0.75)

    if len(v_lines) >= 2:
        groups = cluster_lines_by_position(v_lines, axis="x", n_clusters=3)
        xs = sorted([dominant_x(g) for g in groups if g])

        left_xs  = [x for x in xs if x < w * 0.40]
        right_xs = [x for x in xs if x > w * 0.60]
        mid_xs   = [x for x in xs if w * 0.30 <= x <= w * 0.70]

        if left_xs:
            lx = int(left_xs[-1])    # rightmost of left candidates
            regions["Left Wall"] = (0, ceiling_bottom, lx, floor_top)

        if right_xs:
            rx = int(right_xs[0])    # leftmost of right candidates
            regions["Right Wall"] = (rx, ceiling_bottom, w, floor_top)

        # Front wall: between left & right vertical boundaries
        fw_x1 = int(left_xs[-1])  if left_xs  else int(w * 0.25)
        fw_x2 = int(right_xs[0])  if right_xs else int(w * 0.75)
        if fw_x2 - fw_x1 > w * 0.15:   # only if there's meaningful space
            regions["Front Wall"] = (fw_x1, ceiling_bottom, fw_x2, floor_top)

    elif len(v_lines) == 1:
        x1, y1, x2, y2 = v_lines[0]
        vx = int((x1 + x2) / 2)
        if vx < w * 0.40:
            regions["Left Wall"] = (0, ceiling_bottom, vx, floor_top)
        elif vx > w * 0.60:
            regions["Right Wall"] = (vx, ceiling_bottom, w, floor_top)

    # Fallback: use vertical edge density per column band
    if not any(k in regions for k in ("Left Wall", "Right Wall", "Front Wall")):
        left_band  = edges[ceiling_bottom:floor_top, :int(w * 0.30)]
        right_band = edges[ceiling_bottom:floor_top, int(w * 0.70):]
        mid_band   = edges[ceiling_bottom:floor_top, int(w * 0.30):int(w * 0.70)]

        if left_band.size  > 0 and np.count_nonzero(left_band)  / left_band.size  > 0.03:
            regions["Left Wall"]  = (0,           ceiling_bottom, int(w * 0.30), floor_top)
        if right_band.size > 0 and np.count_nonzero(right_band) / right_band.size > 0.03:
            regions["Right Wall"] = (int(w * 0.70), ceiling_bottom, w,            floor_top)
        if mid_band.size   > 0 and np.count_nonzero(mid_band)   / mid_band.size   > 0.02:
            regions["Front Wall"] = (int(w * 0.30), ceiling_bottom, int(w * 0.70), floor_top)

    return regions


# ── Drawing ───────────────────────────────────────────────────────────────────

def draw_labeled_image(image_path, output_path):
    img     = cv2.imread(image_path)
    h, w    = img.shape[:2]
    regions = detect_room_regions(img)

    if not regions:
        cv2.imwrite(output_path, img)
        return list(regions.keys())

    overlay = img.copy()

    for label, (x1, y1, x2, y2) in regions.items():
        color = REGION_COLORS[label]
        bgr   = (int(color[2]), int(color[1]), int(color[0]))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bgr, -1)

    cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)

    font       = cv2.FONT_HERSHEY_DUPLEX
    font_scale = max(0.38, min(w / 1600.0, 0.65))
    thickness  = 1

    for label, (x1, y1, x2, y2) in regions.items():
        color = REGION_COLORS[label]
        bgr   = (int(color[2]), int(color[1]), int(color[0]))

        cv2.rectangle(img, (x1, y1), (x2, y2), bgr, 2)

        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        pad = 5

        # Pin label to the safe edge of each region
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        if label == "Ceiling":
            lx, ly = cx - tw // 2, y1 + th + pad + 4
        elif label == "Floor":
            lx, ly = cx - tw // 2, y2 - pad - 6
        elif label == "Left Wall":
            lx, ly = x1 + pad + 4, cy + th // 2
        elif label == "Right Wall":
            lx, ly = x2 - tw - pad - 4, cy + th // 2
        else:  # Front Wall
            lx, ly = cx - tw // 2, cy + th // 2

        # Clamp to image bounds
        lx = max(pad, min(lx, w - tw - pad))
        ly = max(th + pad, min(ly, h - pad))

        cv2.rectangle(img,
                      (lx - pad, ly - th - pad),
                      (lx + tw + pad, ly + pad),
                      (15, 15, 15), -1)
        cv2.rectangle(img,
                      (lx - pad, ly - th - pad),
                      (lx + tw + pad, ly + pad),
                      bgr, 1)
        cv2.putText(img, label, (lx, ly),
                    font, font_scale, bgr, thickness, cv2.LINE_AA)

    cv2.imwrite(output_path, img)
    return list(regions.keys())


# ── Route ─────────────────────────────────────────────────────────────────────

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["image"]

    os.makedirs("uploads", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    input_path  = os.path.join("uploads", file.filename)
    output_path = os.path.join("outputs", "labeled_" + file.filename)
    file.save(input_path)

    # Validate room via YOLO
    results          = model(input_path)
    detected_objects = list({model.names[int(c)] for r in results for c in r.boxes.cls})
    is_room          = any(obj in ROOM_OBJECTS for obj in detected_objects)

    if not is_room:
        return jsonify({"status": "error", "message": "Please upload a room image"})

    detected_labels = draw_labeled_image(input_path, output_path)
    response = send_file(output_path, mimetype="image/jpeg")
    response.headers["X-Detected-Regions"] = ",".join(detected_labels)
    return response


if __name__ == "__main__":
    app.run(debug=True)