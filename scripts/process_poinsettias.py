#import tracemalloc

from datetime import datetime
import time

import sys
import cv2
import numpy as np

import importlib

sys.path.append("/mnt/db/agcam")

processor = importlib.import_module("processing.processor")

def process_poinsettias():
    print("Poinsettia Data Processing Activated")
    processor.nondestructive_process("/mnt/image/goodphotocopies_pointsettias", .5)
    print("Poinsettia Data Processing Complete")

process_poinsettias()