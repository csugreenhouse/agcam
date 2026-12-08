import importlib.util
from pathlib import Path
import sys
import numpy as np

# Resolve repo root (agcam/) and add to sys.path
TESTS_DIR = Path(__file__).resolve().parent          # .../agcam/tests
REPO_ROOT = TESTS_DIR.parent                         # .../agcam
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load Average Height/avg_height.py via file path (handles space in folder name)
AVG_HEIGHT_PATH = REPO_ROOT / "Average Height" / "avg_height.py"
spec = importlib.util.spec_from_file_location("avg_height", AVG_HEIGHT_PATH)
avg_height = importlib.util.module_from_spec(spec)
spec.loader.exec_module(avg_height)


def test_synthetic_geometry():
    """
    Unit test verifying compute_section_heights calculates exact cm values
    from known pixel peaks and scale.
    """
    mock_mask = np.zeros((400, 800), dtype=np.uint8)
    y_ground = 350.0
    pixels_per_cm = 10.0

    # Peaks in 4 sections -> expected heights: 20.0, 25.0, 30.0, 15.0 cm (avg = 22.5 cm)
    mock_mask[150, 100] = 255
    mock_mask[100, 300] = 255
    mock_mask[50, 500] = 255
    mock_mask[200, 700] = 255

    avg_cm, sections = avg_height.compute_section_heights(
        mock_mask, y_ground=y_ground, pixels_per_cm=pixels_per_cm, num_sections=4
    )

    assert len(sections) == 4
    assert [s["height_cm"] for s in sections] == [20.0, 25.0, 30.0, 15.0]
    assert avg_cm == 22.5
    print("[PASS] Synthetic geometry unit test passed (avg = 22.5 cm).")


def test_cam4_image():
    """
    Integration test on tests/testimages/CAM4_20261118T214900Z.jpg + _key.jpg.
    """
    test_images_dir = TESTS_DIR / "testimages" / "plant_detect_accuracy_test"
    image_path = test_images_dir / "CAM4_20261118T214900Z.jpg"
    key_path = test_images_dir / "CAM4_20261118T214900Z_key.jpg"

    assert image_path.exists(), f"Missing test image: {image_path}"
    assert key_path.exists(), f"Missing key mask: {key_path}"

    result = avg_height.measure_plant_height(
        image_path=image_path,
        key_path=key_path,
        tag_size_cm=7.0,
        num_sections=4,
        save_overlays=True,
    )

    assert result["calibration"]["pixels_per_cm"] > 0
    assert result["avg_height_cm"] > 0
    assert result["key_avg_height_cm"] > 0

    debug_img = test_images_dir / "CAM4_20261118T214900Z_height_debug.jpg"
    assert debug_img.exists(), "Debug overlay image was not created"
    print(f"[PASS] CAM4 integration test passed. Debug image saved to: {debug_img}")


if __name__ == "__main__":
    test_synthetic_geometry()
    print("-" * 55)
    test_cam4_image()