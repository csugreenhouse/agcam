from pathlib import Path
import os
import pytest
import cv2
import warnings
import sys
import importlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pf = importlib.import_module("plant_finders.legacyHSV_plant_finder")
height_request = importlib.import_module("Average Height.avg_height")
scanner_util = importlib.import_module("utils.reference_tag_util")
graph_util = importlib.import_module("utils.graph_util")
#database_util = importlib.import_module("database.database")

IMG_DIR = Path(__file__).parent.parent / "images"
GRPH_DIR = Path(__file__).parent / "graphs"

#test_connection = database_util.open_connection_to_test_database()
#test_camera_parameters = database_util.get_available_camera_parameters_from_database(test_connection)[0]

def test_1():
    run_test("tests/testimages/plant_detect_accuracy_test/CAM4_20261118T214900Z.jpg", 38) #looks like 28cm
    return
 
def run_test(image_path, expected_height):
    calculated_height = height_request.measure_plant_height(image_path, key_path=None, tag_size_cm=7.0, num_sections=4, save_overlays=False)["avg_height_cm"]
    print(calculated_height)
    if expected_height is not None:
        assert calculated_height == pytest.approx(expected_height, abs=5), f"Calculated average height for plant 1 in image {str(image_path)} is {calculated_height} , but expected {expected_height}"

if __name__ == "__main__":
    test_1()
    print(f"All height tests passed successfully")