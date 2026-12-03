import cv2
import numpy as np
import warnings
import sys
sys.path.append('/mnt/db/agcam')
import pupil_apriltags as apriltag
from pupil_apriltags import Detector

#used https://pyimagesearch.com/2020/11/02/apriltag-with-python/ for help in debugging and refactoring legacy code.

detector = Detector(families="tag25h9") #moved this line due to https://github.wpilib.org/allwpilib/docs/release/java/edu/wpi/first/apriltag/AprilTagDetector.html , used ai to find potential fault

def findTags(image):
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) #preprocessing required for apriltag detection.
    grayscale = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8) 
    
    results = detector.detect(grayscale)
    print(f"{len(results)} tags detected.")

    reference_tags = []

    if not len(results) == 0:
        for result in results:
            try:
                #keeping the expected legacy dictornary format for each tag.
                tag_id = int(result.tag_id)
                corners_np = np.asarray(result.corners, dtype=np.float32)
                center_np = np.asarray(result.center, dtype=np.float32)

                corners_sorted = sort_corners(corners_np)
                corners = {
                    "top_left": tuple(corners_sorted[0]),
                    "top_right": tuple(corners_sorted[1]),
                    "bottom_right": tuple(corners_sorted[2]),
                    "bottom_left": tuple(corners_sorted[3]),
                }
                center = tuple(center_np)

                tag = {
                        "data": tag_id,
                        "tag_type": "referencetag",
                        "center": center,
                        "corners": corners,
                    }
                reference_tags.append(tag)    
            except:
                 pass
        if (len(reference_tags)==0):
            print(f"\033[93mWarning: No Valid reference tag has been detected, but a non valid one has been found, processing with no tags\033[00m")
            reference_tags = [] #set to empty list so that processing may continue.
            results = []

    else:
        print(f"\033[93mWarning: No reference tags have been found\033[00m")

    return reference_tags


#keeping from legacy code. this is used for height calculations
def sort_corners(corners):
    # Sort corners in the order: top_left, top_right, bottom_right, bottom_left
    corners = np.array(corners)
    s = corners.sum(axis=1)
    diff = np.diff(corners, axis=1)

    top_left = corners[np.argmin(s)]
    bottom_right = corners[np.argmax(s)]
    top_right = corners[np.argmin(diff)]
    bottom_left = corners[np.argmax(diff)]

    return [top_left, top_right, bottom_right, bottom_left]