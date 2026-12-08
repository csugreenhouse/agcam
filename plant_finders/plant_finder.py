from pathlib import Path
import sys
import importlib
import numpy as np
import imutils
import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

openCV_util = importlib.import_module("utils.openCV_util")
scanner_util = importlib.import_module("utils.reference_tag_util")

tests = [
    "tests/testimages/plant_detect_accuracy_test/CAM4_20261118T214900Z.jpg", 
    "tests/testimages/plant_detect_accuracy_test/ID1234_20261016T191513Z.jpg",
    "tests/testimages/plant_detect_accuracy_test/ID1234_20261016T192339Z.jpg",
    "tests/testimages/plant_detect_accuracy_test/ID1234_20261016T200012Z.jpg",
    "tests/testimages/plant_detect_accuracy_test/IMG_3397.jpg",
    "tests/testimages/plant_detect_accuracy_test/IMG_4349.jpg"
    ]
#openCV_util.hsvHelper(tests[3])

control_panel = {
    #print popup windows for each mask
    "troubleshooting": False,

    #Select resize factor
    "scale_factor": .35,

    #Select values for HSV on green.
    "HSV_green_lo": np.array([25, 25, 20]),
    "HSV_green_hi": np.array([90, 255, 255]),

    #Select values for HSV on white flowers.
    "HSV_flower_lo": np.array([0, 86, 109]),
    "HSV_flower_hi": np.array([10, 255, 255]),

    #Select values to be a base for 'sky'
    "HSV_sky_lo": np.array([66, 17, 254]),
    "HSV_sky_hi": np.array([179, 255, 255]),

    #Select values to be a base for 'bench'
    "HSV_bench_lo": np.array([91, 0, 79]),
    "HSV_bench_hi": np.array([179, 185, 255]),

    #select minimum size and maximum aspect ratio for shape control filtering (tinies and splinters)
    "min_aspect_ratio": 1/2, #no thinner than 1 x 2.
    "except_from_aspect_ratio_if_bigger than": 500, #to avoid removing entire rows of plants, if conjoined.
    "minimum_blob_size": 300,

    #constant for close holes:
    "close_holes_k": np.ones((3, 3), np.uint8)
}

if not control_panel["troubleshooting"]:
    control_panel["scale_factor"] = 1

def find_plants(image_file_path, troubleshooting = control_panel["troubleshooting"]):
    #Main method; this contains the fully constructed plant detect pipeline.
    image = cv2.imread(str(image_file_path))
    if image is None:
        raise FileNotFoundError(f"Error: Could not find file{image_file_path}")
    image = cv2.resize(image, None, fx=control_panel["scale_factor"], fy=control_panel["scale_factor"], interpolation=cv2.INTER_LINEAR)
    HSVimage = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    discardMask = np.zeros(image.shape[:2], dtype="uint8") * 255 #this is only for troubleshooting and displays later.

    #begin pipeline.

    try:
        mask = grabGreens(HSVimage, image, troubleshooting)
    except:
        print("Failed to add greens.")

    try:
        whitemask = grabFlowers(HSVimage, image, troubleshooting)
        mask = cv2.bitwise_or(mask, whitemask)
    except:
        print("Failed to add flowers.")

    try:
        tag = grabTag(image, troubleshooting)
        mask = remove_from_mask(mask, tag)
        discardMask = cv2.bitwise_or(discardMask, tag)
    except:
        print("Failed to remove tag(s)")

    """
    try:
        bench = grabBench(image, troubleshooting)
        bench = closeHoles(bench)
        mask = remove_from_mask(mask, bench)
        discardMask = cv2.bitwise_or(discardMask, tag)
    except:
        print("Failed to remove bench.")"""

    try:
        tinies_splinters = grabTinies_Splinters(mask, image, troubleshooting)
        mask = remove_from_mask(mask, tinies_splinters)
        discardMask = cv2.bitwise_or(discardMask, tinies_splinters)
    except:
        print("Failed to remove tinies and splinters")

    try:
        sky = grabSky(HSVimage, image, troubleshooting)
        mask = remove_from_mask(mask, sky)
        discardMask = cv2.bitwise_or(discardMask, sky)
    except:
        print("Failed to remove sky")

    try:
        mask = closeHoles(mask)
    except:
        print("Failed to close mask holes to finish")

    if troubleshooting:
        displayMaskOnImage(discardMask, image, "Final Amalgamation of Discarded Blobs")
        displayMaskOnImage(mask, image, "Final Mask Output")

    if troubleshooting:
        wait_and_destroy_windows()

    return mask

def grabGreens(HSVimage, image, troubleshooting):
    green_mask = grabHSV(HSVimage, control_panel["HSV_green_lo"], control_panel["HSV_green_hi"])
    green_mask = closeHoles(green_mask)
    if troubleshooting:
        displayMaskOnImage(green_mask, image, "grabGreens result (starting point for plantmask)")
    return green_mask

def grabFlowers(HSVimage, image, troubleshooting):
    flower_mask = grabHSV(HSVimage, control_panel["HSV_flower_lo"], control_panel["HSV_flower_hi"])
    flower_mask = closeHoles(flower_mask)
    if troubleshooting:
        displayMaskOnImage(flower_mask, image, "grabFlowers result (second starting point for plantmask)")
    return flower_mask

def grabBench(image, troubleshooting):
    preprocessed = dilateImage(image)
    processedhsv = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2HSV) 
    mask = grabHSV(processedhsv, control_panel["HSV_bench_lo"], control_panel["HSV_bench_hi"])
    if troubleshooting:
        displayMaskOnImage(mask, image, "grabBench result (to be removed from plant mask)")
    return mask

def grabTag(image, troubleshooting):
    #https://stackoverflow.com/questions/64411425/opencv-create-advanced-mask-from-4-points
    #https://www.geeksforgeeks.org/python/draw-a-filled-polygon-using-the-opencv-function-fillpoly/
    #https://stackoverflow.com/a/17999834
    #https://stackoverflow.com/questions/60868386/how-to-convert-a-tuple-into-a-numpy-array
    #https://stackoverflow.com/questions/17241830/opencv-polylines-function-in-python-throws-exception
    tags = scanner_util.findTags(image)
    mask = np.zeros(image.shape[:2], dtype="uint8")
    for tag in tags:
        corners = tag["corners"]
        points = np.array([np.int32(corners["top_left"]), np.int32(corners["top_right"]), np.int32(corners["bottom_right"]), np.int32(corners["bottom_left"])])#need to rewrite this line.
        tagMask = np.zeros(image.shape[:2], dtype="uint8")
        cv2.fillPoly(tagMask, pts=[points], color=(255, 255, 255)) #fill with white to mask the tag.
        mask += tagMask
    if troubleshooting:
        displayMaskOnImage(mask, image, "grabTag result (to be removed from plantmask)")
    return mask

def grabTinies_Splinters(mask, image, troubleshooting):
    contours = cv2.findContours(mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(contours)
    toRemove = np.ones(image.shape[:2], dtype="uint8") * 255 #fill with selected mask
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        aspect_ratio = float(w)/h
        if (aspect_ratio > (1 / control_panel["min_aspect_ratio"]) or aspect_ratio < control_panel["min_aspect_ratio"]) and cv2.contourArea(c) < control_panel["except_from_aspect_ratio_if_bigger than"]:
            cv2.drawContours(toRemove, [c], -1, 0, -1)
        if (cv2.contourArea(c) < control_panel["minimum_blob_size"]):
            cv2.drawContours(toRemove, [c], -1, 0, -1)
    toRemove = cv2.bitwise_not(toRemove) #invert the mask to get proper output
    if troubleshooting:
        displayMaskOnImage(mask, image, "grabTinies_Splinters result (to be removed from plantmask)")
    return toRemove

def grabSky(HSVimage, image, troubleshooting):
    sky_mask = grabHSV(HSVimage, control_panel["HSV_sky_lo"], control_panel["HSV_sky_hi"])
    sky_mask = closeHoles(sky_mask)
    if troubleshooting:
        displayMaskOnImage(sky_mask, image, "grabSky result (to be removed from plantmask)")
    return sky_mask

def grabHSV(HSVimage, HSV_lo, HSV_hi):
    lower = HSV_lo
    upper = HSV_hi
    mask = cv2.inRange(HSVimage, lower, upper)
    return mask

def closeHoles(mask):
    #https://www.geeksforgeeks.org/python/python-opencv-morphological-operations/
    k = control_panel["close_holes_k"]
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return closed

def dilateImage(image):
    kernel = np.ones((6, 6), np.uint8)
    newimg = cv2.dilate(image, kernel)
    return newimg

def remove_from_mask(mask, mask_to_remove):
    mask -= cv2.bitwise_and(mask, mask_to_remove) #remove only things to remove that are already in the mask.
    return mask

def displayMaskOnImage(mask, image, name):
    #https://stackoverflow.com/questions/10469235/opencv-apply-mask-to-a-color-image
    clipped = cv2.bitwise_and(image,image,mask = mask)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contoursonimg = cv2.drawContours(clipped.copy(), contours, -1, (90, 255, 255), 2)
    cv2.imshow(name, contoursonimg)


def wait_and_destroy_windows():
    while 1:
        k = cv2.waitKey(1) & 0xFF  #press esc to get out
        if k == 27:
            break
    cv2.destroyAllWindows()

def optional_testing():
    for test in tests:
        find_plants(test)

if (control_panel["troubleshooting"]):
    optional_testing()