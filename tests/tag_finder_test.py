# LEGACY CODE WRITTEN BY TYLER CARVER, IMPORTED TO NEW PROJECT

import importlib
from pathlib import Path
import os
import pytest
from pytest import approx
import array
import cv2
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

height_request = importlib.import_module("processing.height_request")
scanner_util = importlib.import_module("utils.reference_tag_util")
graph_util = importlib.import_module("utils.graph_util")

def test_apritag_test01():
    src = "tests/testimages/TEST01.jpg"
    dst = "tests/testimages/TEST01_out.jpg"
    
    image = cv2.imread(str(src))
    tag_info = scanner_util.findTags(image)[0]
    tag_info["data"] == 1
    assert "corners" in tag_info, "findTags() returned no 'corners'"
    corners = tag_info["corners"]
    assert(type(corners)==dict)
    tl = corners["top_left"]
    tr = corners["top_right"]
    br = corners["bottom_right"]
    bl = corners["bottom_left"] 
    #run asserts for github side testing and print success after all run well
    assert tl == approx((267.1820373534919, 244.1751403808336),rel=1e-3,abs=0.5)
    assert tr == approx((393.2828063964598, 250.85649108888924),rel=1e-3,abs=0.5)
    assert br == approx((387.81927490236626, 374.93643188478995),rel=1e-3,abs=0.5)
    assert bl == approx((262.30166625978956, 369.2857971191188),rel=1e-3,abs=0.5)
    print(f"test_apritag_test01 passed successfully") 

    print(f"begin tag plotter")

    graph_util.plot_reference_tag(image,dst, tag_info)

def test_apritag_test02():
    src = "tests/testimages/TEST02.jpg"
    dst = "tests/testimages/TEST02_out.jpg"
    
    image = cv2.imread(str(src))
    tag_info = scanner_util.findTags(image)[0]

    assert "corners" in tag_info, "findTags() returned no 'corners'"
    corners = tag_info["corners"]
    tl = corners["top_left"]
    tr = corners["top_right"]
    br = corners["bottom_right"]
    bl = corners["bottom_left"] 
    
    assert tl == approx((558.5017700195309, 260.1452331542965),rel=1e-3,abs=0.5)   
    assert tr == approx((636.921752929687, 263.3018188476566),rel=1e-3,abs=0.5)
    assert br == approx((632.7066650390628, 341.7890319824224),rel=1e-3,abs=0.5)
    assert bl == approx((554.6207275390632, 338.9519042968744),rel=1e-3,abs=0.5)

    print(f"test_apritag_test02 passed successfully") 

    graph_util.plot_reference_tag(image,dst, tag_info)

def test_apritag_test03():
    src = "tests/testimages/TEST03.jpg"
    dst = "tests/testimages/TEST03_out.jpg"
    
    image = cv2.imread(str(src))
    tag_info = scanner_util.findTags(image)[0]

    assert "corners" in tag_info, "findTags() returned no 'corners'"
    corners = tag_info["corners"]
    tl = corners["top_left"]
    tr = corners["top_right"]
    br = corners["bottom_right"]
    bl = corners["bottom_left"] 
    
    assert tl == approx((442.08078002929653, 258.8964538574215),rel=1e-3,abs=0.5)
    assert tr == approx((497.32519531249955, 260.3209533691411),rel=1e-3,abs=0.5)
    assert br == approx((495.6865844726565, 315.3803405761721),rel=1e-3,abs=0.5)
    assert bl == approx((440.6880798339846, 313.9172973632811), rel=1e-3,abs=0.5)

    print(f"test_apritag_test03 passed successfully") 
    
    graph_util.plot_reference_tag(image,dst, tag_info)

def test_apritag_testNONE():
    src = "tests/testimages/TESTNONE.jpg"
    dst = "tests/testimages/TESTNONE_out.jpg"
    image = cv2.imread(str(src))
    
    tag_info = scanner_util.findTags(image)
    print ("image with no tags successfully scanned.")
    
    assert len(tag_info) == 0

    graph_util.plot_reference_tag(image,dst, tag_info)

    assert 1==1

    print(f"no errors on graph for no tags")

    print(f"test_apritag_testNONE passed successfully")


if __name__ == "__main__":
    #test_apritag_testNONE()
    test_apritag_test01()
    test_apritag_test02()
    test_apritag_test03()
    test_apritag_testNONE()
    print(f"All apriltag detection tests passed successfully")