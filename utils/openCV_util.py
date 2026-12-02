import cv2
import numpy as np
from collections import deque
import importlib

plant_finder = importlib.import_module("plant_finders.legacyHSV_plant_finder")

def select_white_pixels(image):
    lower = np.array([200, 200, 200])
    upper = np.array([255, 255, 255])

    mask = cv2.inRange(image, lower, upper)

    return mask

def get_contours_from_mask(mask):
    #src: https://stackoverflow.com/questions/36721936/opencv-finding-contours-on-numpy-array
    _, t2 = cv2.threshold(mask,127,255,0)
    contours, hierarchy = cv2.findContours(t2,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    return contours

def compare_two_masks(test_mask, key_mask):
    accuracy = 0.0

    answer_key_mask = cv2.bitwise_not(key_mask)

    if cv2.countNonZero(test_mask) == 0 ^ cv2.countNonZero(answer_key_mask) == 0:
        print("One mask is empty")
        accuracy = 0.0
    
    if cv2.countNonZero(test_mask) == cv2.countNonZero(answer_key_mask) and test_mask.shape == answer_key_mask.shape:
        print("Masks have the exact same area and shape.")
        accuracy = 100.0

    if test_mask.shape != answer_key_mask.shape or cv2.countNonZero(test_mask) != cv2.countNonZero(answer_key_mask):
        errors = cv2.bitwise_xor(test_mask, answer_key_mask)
        accuracy = (cv2.countNonZero(answer_key_mask) - cv2.countNonZero(errors)) / cv2.countNonZero(answer_key_mask) * 100
        print (f"Accuracy: {accuracy:.2f}%")

    else:
        accuracy = 0.0

    return accuracy



#tool to help pick hsv values for plant detection, using sliders for visualization
"""
inspiration sources by link:
https://www.geeksforgeeks.org/python/python-opencv-cv2-imshow-method/
https://opencv.org/resizing-and-rescaling-images-with-opencv/
https://docs.opencv.org/4.0.1/d9/dc8/tutorial_py_trackbar.html
https://opencv.org/color-spaces-in-opencv/
"""
def hsvHelper(img_path, image=None):

    if image is None:
        img = cv2.imread(img_path)
    else:
        img = image

    scale_factor = .25

    cv2.namedWindow('image')
    cv2.createTrackbar('H_min', 'image', 0, 179, lambda x: None)
    cv2.createTrackbar('H_max', 'image', 179, 179, lambda x: None)
    cv2.createTrackbar('S_min', 'image', 0, 255, lambda x: None)
    cv2.createTrackbar('S_max', 'image', 255, 255, lambda x: None)
    cv2.createTrackbar('V_min', 'image', 0, 255, lambda x: None)
    cv2.createTrackbar('V_max', 'image', 255, 255, lambda x: None)

    res = cv2.resize(img, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(res, cv2.COLOR_BGR2HSV)

    while 1:
        lowerBound = np.array([cv2.getTrackbarPos('H_min', 'image'), cv2.getTrackbarPos('S_min', 'image'), cv2.getTrackbarPos('V_min', 'image')])
        upperBound = np.array([cv2.getTrackbarPos('H_max', 'image'), cv2.getTrackbarPos('S_max', 'image'), cv2.getTrackbarPos('V_max', 'image')])

        colormask = cv2.inRange(hsv, lowerBound, upperBound)

        bitwiseand = cv2.bitwise_and(res, res, mask=colormask)

        cv2.imshow('image', bitwiseand) #shows only what is kept
        k = cv2.waitKey(1) & 0xFF  #press esc to get out
        if k == 27:
            break

    cv2.destroyAllWindows()