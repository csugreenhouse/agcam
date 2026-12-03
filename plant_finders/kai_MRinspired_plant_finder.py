"""
inspiration sources by link:
https://www.youtube.com/watch?v=USKD3vPD6ZA&t=143s
https://www.geeksforgeeks.org/python/erosion-dilation-images-using-opencv-python/
https://pyimagesearch.com/2015/02/09/removing-contours-image-using-python-opencv/
https://docs.opencv.org/3.4.20/d1/d32/tutorial_py_contour_properties.html
https://github.com/ultralytics/ultralytics/issues/6571
"""

import tracemalloc #tracemalloc troubleshooting from https://safeguard.sh/resources/blog/python-tracemalloc
import cv2
import numpy as np
from pathlib import Path
import imutils
import sys
import importlib

tracemalloc.start(25)
snapshot1= tracemalloc.take_snapshot()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

openCV_util = importlib.import_module("utils.openCV_util")
scanner_util = importlib.import_module("utils.reference_tag_util")

#openCV_util.hsvHelper('tests/testimages/plant_detect_accuracy_test/CAM4_20261118T214900Z.jpg')

#https://www.geeksforgeeks.org/python/find-and-draw-contours-using-opencv-python/
def find_plants(image_file_path, troubleshooting = False):
    img = cv2.imread(image_file_path)
    scale_factor = 1 #downscale huge image. if images passed in are too large, apriltag will have malloc errors.
    res = cv2.resize(img, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_LINEAR)
    reshsv = cv2.cvtColor(res, cv2.COLOR_BGR2HSV)
    #use res and reshsv for all inputs below.

    #Plant Detect pipeline

    #openCV_util.hsvHelper('tests/testimages/plant_detect_accuracy_test/CAM4_20261118T214900Z.jpg', res)

    edges = edgeDetect(res)

    mask = grabGreens(reshsv)
    mask = closeMaskHoles(mask) #for troubleshooting.
    ogmask = mask.copy() 

    print("got through hsv")

    tagCount = len(scanner_util.findTags(res))
    print(tagCount)

    try:
        bench = grabBench(res)
        bench = closeMaskHoles(bench)
        mask = cv2.subtract(mask, cv2.bitwise_and(mask, bench))
        print ("removed bench")
    except:
        print("No bench found, continuing.")
    try:
        print("beginning tagmask")
        tag = tagMask(res)
        print("beginning subtract tagmask")
        mask -= cv2.bitwise_and(mask, tag) #remove selected parts of the tag.
        print("got through tag")
    except:
        print("No tag found in image, continuing")
    try:
        sky = grabBlues(reshsv)
        sky = closeMaskHoles(sky)
        mask = cv2.subtract(mask, cv2.bitwise_and(mask,sky)) #remove selected parts of the sky
    except: 
        print("no sky found, continuing")
    print("got through sky removal")
    try:
        LongThins = removeLongThins(mask, res)
        Tinies = removeTinies(mask, res)
        suspectblobs = cv2.bitwise_or(LongThins, Tinies)
        suspectblobs = closeMaskHoles(suspectblobs)
        mask = cv2.subtract(mask, cv2.bitwise_and(mask,suspectblobs)) #remove selected parts of the sky
    except:
        print("no suspect blobs found, continuing.")

    print("got through suspect removal")

    mask = closeMaskHoles(mask) #reclose any noise introduced from sky and bench removal.

    if troubleshooting:
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contoursonimg = cv2.drawContours(res.copy(), contours, -1, (90, 255, 255), 2)
        while 1:
            #cv2.imshow('preprocessedimg', res_preprocessed) #shows preprocessed image
            cv2.imshow('edges', edges)
            cv2.imshow('initial plant detect', ogmask) #show bw mask of `plant'
            cv2.imshow('removed as bench', bench)
            cv2.imshow('removed as tag', tag) #show tag to remove
            cv2.imshow('removed as sky', sky) #show sky to remove
            cv2.imshow('removed suspect blobs', suspectblobs)
            cv2.imshow('final output', contoursonimg) #shows contours of `plant' on original image
            k = cv2.waitKey(1) & 0xFF  #press esc to get out
            if k == 27:
                break
        cv2.destroyAllWindows()

    return mask

def grabBench(image):
    preprocessed = preprocessImage(image)
    processedhsv = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2HSV) 
    #openCV_util.hsvHelper('tests/testimages/plant_detect_accuracy_test/CAM4_20261118T214900Z.jpg', preprocessed)
    lower = np.array([91, 0, 79])
    upper = np.array([179, 185, 255])

    mask = cv2.inRange(image, lower, upper)

    return mask

#https://stackoverflow.com/questions/64411425/opencv-create-advanced-mask-from-4-points
#https://www.geeksforgeeks.org/python/draw-a-filled-polygon-using-the-opencv-function-fillpoly/
#https://stackoverflow.com/a/17999834
#https://stackoverflow.com/questions/60868386/how-to-convert-a-tuple-into-a-numpy-array
#https://stackoverflow.com/questions/17241830/opencv-polylines-function-in-python-throws-exception
def tagMask(image):
    tags = scanner_util.findTags(image)
    print("a")
    mask = np.zeros(image.shape[:2], dtype="uint8")
    print("b")
    for tag in tags:
        corners = tag["corners"]
        points = np.array([np.int32(corners["top_left"]), np.int32(corners["top_right"]), np.int32(corners["bottom_right"]), np.int32(corners["bottom_left"])])#need to rewrite this line.
        tagMask = np.zeros(image.shape[:2], dtype="uint8")
        cv2.fillPoly(tagMask, pts=[points], color=(255, 255, 255)) #fill with white to mask the tag.
        mask += tagMask
    print("c")
    return mask

#https://www.geeksforgeeks.org/python/python-opencv-canny-function/
def edgeDetect(image):
    edge = cv2.Canny(image, 25, 100)
    #now try to force the edges to make closed paths.
    k = np.ones((3, 3), np.uint8)
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, k)
    return edge #this is a mask with lines on the edges as the selected bits.

def maskFloodToEdge(mask, edgemask):
    #struggling to write this method.
    """
    cv2 mask too small.

    Want to use cv2.flood to create a mask catching the outer regions.

    Want to use the original mask (too small) as a seed

    Use an edge detected version of the original image to be the boundary for how far something can expand.
    """
    cv2.flood()
    return

#https://www.geeksforgeeks.org/python/python-opencv-morphological-operations/
def closeMaskHoles(mask):
    k = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)  
    return closed

def preprocessImage(image):
    kernel = np.ones((6, 6), np.uint8)
    newimg = cv2.dilate(image, kernel)
    return newimg

def removeLongThins(mask, image):
    contours = cv2.findContours(mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(contours)
    toRemove = np.ones(image.shape[:2], dtype="uint8") * 255
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        aspect_ratio = float(w)/h
        #2/1 or 1/2. too long and thin. remove it., but it must also not be a large blob... I was removing the whole row of plants at first.
        if (aspect_ratio > 2.0 or aspect_ratio < 0.5) and cv2.contourArea(c) < 500:
            cv2.drawContours(toRemove, [c], -1, 0, -1)
    toRemove = cv2.bitwise_not(toRemove)
    return toRemove

def removeTinies(mask, image):
    contours = cv2.findContours(mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(contours)
    toRemove = np.ones(image.shape[:2], dtype="uint8") * 255
    for c in contours:
        area = cv2.contourArea(c)
        if area < 225:  # Adjust this threshold as needed
            cv2.drawContours(toRemove, [c], -1, 0, -1)
    toRemove = cv2.bitwise_not(toRemove)
    return toRemove

def grabGreens(image):
    lower = np.array([2, 13, 6])
    upper = np.array([94, 255, 244])

    mask = cv2.inRange(image, lower, upper)

    return mask

def grabBlues(image): #get the sky, and take it out of the final mask.
    lower = np.array([66, 17, 254])
    upper = np.array([179, 255, 255])

    mask = cv2.inRange(image, lower, upper)

    return mask

def grabPinks(image):
    return



"""find_plants('tests/testimages/plant_detect_accuracy_test/CAM4_20261118T214900Z.jpg')
find_plants('tests/testimages/IMG_3387.jpg')
find_plants('tests/testimages/IMG_3397.jpg')
find_plants('tests/testimages/plant_detect_accuracy_test/ID1234_20261016T191513Z.jpg')"""


find_plants('tests/testimages/plant_detect_accuracy_test/CAM4_20261118T214900Z.jpg', troubleshooting=True)
find_plants('tests/testimages/IMG_3387.jpg', troubleshooting=True)
find_plants('tests/testimages/IMG_3397.jpg', troubleshooting=True)
find_plants('tests/testimages/plant_detect_accuracy_test/ID1234_20261016T191513Z.jpg', troubleshooting=True)

snapshot2 = tracemalloc.take_snapshot()
top_stats = snapshot2.compare_to(snapshot1, 'lineno')
for stat in top_stats[:10]:
    print(stat)