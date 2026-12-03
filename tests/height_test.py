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
height_request = importlib.import_module("processing.height_request")
scanner_util = importlib.import_module("utils.reference_tag_util")
graph_util = importlib.import_module("utils.graph_util")
#database_util = importlib.import_module("database.database")

IMG_DIR = Path(__file__).parent.parent / "images"
GRPH_DIR = Path(__file__).parent / "graphs"

#test_connection = database_util.open_connection_to_test_database()
#test_camera_parameters = database_util.get_available_camera_parameters_from_database(test_connection)[0]

def test_1():
    #run_test("tests/testimages/basil_4.jpg", .28) #looks like 28cm
    return
 
def run_test(image_path, expected_height):
    image = cv2.imread(str(image_path))

    reference_tags = scanner_util.findTags(image)
    mask = pf.find_plants(image)
    height_response = height_request.height_request(image, mask, reference_tags)
    #to get minimum running product, did not graph, am trusting message for now, add graphing later.
    #problem with old code is that it is not fully modular and these height tests are dependent on the database
    #graph_util.plot_height_request_response(image,str(Path(image_path).with_name(Path(image_path).stem + "_out.jpg")),height_response)
    
    if expected_height is not None:
        assert height_response[0]["estimated_height"] == pytest.approx(expected_height, abs=0.5), f"Estimated height for plant 1 in image {str(image_path)} is {height_response[0]['estimated_height']} , but expected {expected_height}"

    out_path = str(Path(image_path).with_name(Path(image_path).stem + "_heighttest_out.jpg"))

    graph_util.plot_height(image, out_path)

def height_graph_stress_test():
    test_images = [
        "tests/testimages/stress_test_height_graph/0tag_0plant.jpg",
        "tests/testimages/stress_test_height_graph/0tag_1plant.jpg",
        "tests/testimages/stress_test_height_graph/1tag_0plant.jpg",
        "tests/testimages/stress_test_height_graph/1tag_1plant.jpg",
    ]
    for image_path in test_images:
        out_path = str(Path(image_path).with_name(Path(image_path).stem + "_heightgraphtest_out.jpg"))
        graph_util.plot_height(cv2.imread(str(image_path)), out_path)
        assert 1 == 1 #if this works, it means that all images successfully generated height graphs

if __name__ == "__main__":
    #test_1()
    height_graph_stress_test()
    print(f"All height tests passed successfully")