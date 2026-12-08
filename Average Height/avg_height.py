from pathlib import Path
import sys
import cv2 
import numpy as np
import importlib

"""CURRENT_DIR = Path(__file__).resolve().parent        # .../AGCAM/Average Height
REPO_ROOT = CURRENT_DIR.parent                       # .../AGCAM
PLANT_FINDERS_DIR = REPO_ROOT / "plant_finders"      # .../AGCAM/plant_finders

for p in (CURRENT_DIR, REPO_ROOT, PLANT_FINDERS_DIR, Path("/mnt/db/agcam")):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from reference_tag_util import findTags
from legacyHSV_plant_finder import find_plants, GREEN_bounds
"""

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Dynamic imports matching your AgCam repo layout
pf = importlib.import_module("plant_finders.legacyHSV_plant_finder")
scanner_util = importlib.import_module("utils.reference_tag_util")

IMG_DIR = ROOT / "images"
GRPH_DIR = Path(__file__).resolve().parent / "graphs"

def calibrate_from_reference_tags(image, tag_size_cm=7.0):
    reference_tags = scanner_util.findTags(image)

    if not reference_tags:
        raise RuntimeError("No tag detected in image.") 
    
    def tag_area(tag):
        c = tag["corners"]
        pts = np.array(
            [c["top_left"], c["top_right"],
            c["bottom_right"], c["bottom_left"]],dtype=np.float32
        )
        return cv2.contourArea(pts)
    tag = max(reference_tags, key=tag_area)
    c = tag["corners"]

    tl = np.array(c["top_left"], dtype=np.float32)
    tr = np.array(c["top_right"], dtype=np.float32)
    br = np.array(c["bottom_right"], dtype=np.float32)
    bl = np.array(c["bottom_left"], dtype=np.float32)

    edge_lenths = [
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - tr),
        np.linalg.norm(bl - br),
        np.linalg.norm(tl - bl),
    ]

    avg_edge_px = float(np.mean(edge_lenths))
    pixels_per_cm = avg_edge_px / tag_size_cm

    y_ground = float((bl[1] + br[1]) / 2.0)
    return {"tag_id": tag["data"],
            "corners_ordered": np.array([tl, tr, br, bl], dtype=np.float32),
            "pixels_per_cm": pixels_per_cm,
            "y_ground": y_ground,
            }
def compute_section_heights(mask, y_ground, pixels_per_cm, num_sections=4):
    H,W = mask.shape[:2]
    section_width = W / num_sections
    section_results = []

    for i in range(num_sections):
        x_start = int(round(i * section_width))
        x_end = int(round((i + 1) * section_width))

        slice_mask = mask[:, x_start:x_end]
        ys, xs = np.where(slice_mask > 0)

        valid = ys < y_ground
        if not np.any(valid):
            section_results.append({
                "section": i + 1,
                "x_range": (x_start, x_end), 
                "peak_xy": None,
                "height_cm": None,
            })
            continue
        ys = ys[valid]
        xs = xs[valid]

        min_idx = int(np.argmin(ys))
        peak_y = int(ys[min_idx])
        peak_x = int(xs[min_idx]) + x_start

        height_cm = (y_ground - peak_y)/ pixels_per_cm

        section_results.append({
            "section": i + 1, 
            "x_range": (x_start, x_end),
            "peak_xy": (peak_x, peak_y),
            "height_cm": round(float(height_cm), 2),
        })
    valid_heights = [
        s["height_cm"] for s in section_results if s["height_cm"] is not None
    ]
    avg_height_cm = round(float(np.mean(valid_heights)), 2) if valid_heights else 0.0
    
    return avg_height_cm, section_results
def load_key_mask(key_path):
    key_gray = cv2.imread(str(key_path), cv2.IMREAD_GRAYSCALE)
    if key_gray is None:
        raise FileNotFoundError(f"Could not load key mask: {key_path}")
    _, binary_mask = cv2.threshold(key_gray, 127,255, cv2.THRESH_BINARY_INV)
    return binary_mask
def save_debug_overlay(image, calibration, detected_sections, key_sections, out_path):
    vis = image.copy()
    H,W = vis.shape[:2]

    pts = calibration["corners_ordered"].astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis, [pts], isClosed=True, color=(0,255,255), thickness=4)

    y_g = int(round(calibration["y_ground"]))
    cv2.line(vis, (0, y_g), (W, y_g), color=(255,255,0), thickness=4)
    cv2.putText(
        vis, f"Tag ID {calibration['tag_id']} Baseline (y={y_g}px)", (10, y_g - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 1.55, (255, 255, 0), 2
    )

    for s in detected_sections:
        x_start, _ = s["x_range"]
        if x_start > 0:
            cv2.line(vis, (x_start, 0), (x_start, H), color=(180,180,180), thickness=1)
    for s in detected_sections:
        if s["peak_xy"] is not None:
            px, py = s["peak_xy"]
            cv2.line(vis, (px, y_g), (px, py), color=(255,100,0), thickness=4)
            cv2.circle(vis, (px, py), 6, (255,0,0), -1)
            cv2.putText(
                vis, f"Det S{s['section']}: {s['height_cm']}cm", (px - 45, max(20, py - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 2
            )     
    if key_sections is not None:
        for s in key_sections:
            if s["peak_xy"] is not None:
                px, py = s["peak_xy"]
                cv2.circle(vis, (px, py), 6, (0, 200, 0), -1)
                cv2.putText(
                    vis, f"Key S{s['section']}: {s['height_cm']}cm", (px - 45, py + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 0), 2
                )

    cv2.imwrite(str(out_path), vis)
def measure_plant_height(
        image_path,
        key_path=None, 
        tag_size_cm=7.0,
        num_sections=4,
        save_overlays=True,
):
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image:{image_path}")
    cal = calibrate_from_reference_tags(image, tag_size_cm=tag_size_cm)
    print(f" [AprilTag] ID={cal['tag_id']} | Scale={cal['pixels_per_cm']:.2f} px/cm | y_ground={cal['y_ground']:.1f}px")

    plant_mask = pf.find_plants(image_path, color_bounds=pf.GREEN_BOUNDS)

    det_avg, det_sections = compute_section_heights(
        plant_mask, cal["y_ground"], cal["pixels_per_cm"], num_sections=num_sections

    )
    print("\n--Detected Plant Heights--")
    for s in det_sections:
        print(f" Section {s['section']} (x={s['x_range']}): {s['height_cm']} cm (peak={s['peak_xy']})")
    print(f" >> Average Height: {det_avg} cm")

    key_sections = None
    Key_avg = None
    if key_path is not None and Path(key_path).exists():
        key_mask = load_key_mask(key_path)
        Key_avg, key_sections = compute_section_heights(
            key_mask, cal["y_ground"], cal["pixels_per_cm"], num_sections=num_sections
        )
        abs_err = abs(det_avg - Key_avg)
        pct_err = (abs_err / Key_avg * 100.0) if Key_avg > 0 else 0.0

        print("\n--- Ground-Truth Key Comparison ---")
        for ks, ds in zip(key_sections, det_sections):
            print(f"  Section {ks['section']}: Key={ks['height_cm']} cm | Det={ds['height_cm']} cm")
        print(f"  >> Key Average Height: {Key_avg} cm")
        print(f"  >> Absolute Error:     {abs_err:.2f} cm ({pct_err:.1f}%)")
    if save_overlays:
        overlay_path = image_path.with_name(f"{image_path.stem}_height_debug.jpg")
        save_debug_overlay(image, cal, det_sections, key_sections, overlay_path)
        print(f"\nSaved debug overlay to: {overlay_path}")

    return {
        "avg_height_cm": det_avg,
        "sections": det_sections,
        "key_avg_height_cm": Key_avg,
        "key_sections": key_sections,
        "calibration": cal, 
    }



