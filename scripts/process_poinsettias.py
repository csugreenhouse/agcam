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
    #processor.nondestructive_process("/mnt/image/goodphotocopies_pointsettias", .25)
    processor.process_files("/mnt/image/goodphotocopies_pointsettias", "/mnt/image/goodphotocopies_pointsettias/processed_results", archived_folder_path=None, move_originals = False, bulk_delay_s=.25, add_to_database=True)
    print("Poinsettia Data Processing Complete")

process_poinsettias()