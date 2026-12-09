import os
import cv2
import numpy as np
import sys

from pathlib import Path
import time
import importlib

import sys

sys.path.append("/mnt/db/agcam")

gu = importlib.import_module("utils.graph_util")
scanner_util = importlib.import_module("utils.reference_tag_util")
db = importlib.import_module("utils.database_util")
pf = importlib.import_module("plant_finders.plant_finder")
height_finder = importlib.import_module("Average Height.avg_height")

def process_files(folder_path, out_folder_path, archived_folder_path=None, move_originals = False, bulk_delay_s=1, add_to_database=True):
    try:
        print(f"Starting processing: {folder_path}")
        Path(out_folder_path).mkdir(parents=True, exist_ok=True)
        if add_to_database:
            conn = db.open_connection_to_database()
            time.sleep(bulk_delay_s)
        for folder in os.listdir(folder_path):
            folder_full_path = os.path.join(folder_path, folder)
            if os.path.isdir(folder_full_path):
                for file_name in os.listdir(folder_full_path):
                    if file_name.endswith(".jpg") or file_name.endswith(".png"):
                        file_path = os.path.join(folder_full_path, file_name)
                        cam_name=str(folder)

                        Path(out_folder_path + "/" + cam_name).mkdir(parents=True, exist_ok=True)
                    
                        if archived_folder_path is not None:
                            Path(archived_folder_path).mkdir(parents=True, exist_ok=True)
                    
                        image_name = file_path.rsplit("/",1)[-1]
                        out_path = os.path.join(out_folder_path, cam_name, image_name)
                        
                        time.sleep(bulk_delay_s)

                        #step 2: get height value. then make visuals.

                        tags = scanner_util.findTags(cv2.imread(str(file_path)))
                        if len(tags) != 0:
                            tag_num = int(tags[0]['data'])
                            height_est = height_finder.measure_plant_height(file_path, save_overlays=False)["avg_height_cm"]
                        else:
                            height_est = None
                        image = cv2.imread(str(file_path))
                        mask = pf.find_plants(file_path)
                        gu.saveOpenCVVisual(out_path, image, mask, height_est)
                        
                        time.sleep(bulk_delay_s*2) #extra delay for graphing
                    
                        cam_number = int(cam_name[0])

                        time.sleep(bulk_delay_s*2) #extra delay for graphing

                        # step 3:

                        # step 3: log the estimated height to the database if available
                        #GET int timestamp from file path, of the form .../ID1234_20260817T160013Z.jpg
                        section = file_path.rsplit("_",1)[-1].split("Z")[0] #outputs 20260817T160013
                        timestamp = f"{section[0:4]}-{section[4:6]}-{section[6:8]} {section[9:11]}:{section[11:13]}:{section[13:]}"
                        
                        #return from response is : return (reference_tag_number, float(estimated_height), out_path)
                        if add_to_database and height_est is not None:
                            db.log_height(conn, cam_number, timestamp, tag_num, height_est, out_path)
                    
                        time.sleep(bulk_delay_s)
                        
                        if move_originals:
                            if archived_folder_path is not None:
                                archived_file_path = os.path.join(archived_folder_path, image_name)
                                os.rename(file_path, archived_file_path)
                    
                        print("\033[32m" + f"Processed and saved height visuals to {out_path}" + "\033[0m")
                    
            time.sleep(bulk_delay_s)
    except Exception as e:
        print(e)
        print(f"\033[91mError\033[0m")

def nondestructive_process(folder_path, bulk_delay_s=1):
    try:
        print(f"Starting nondestructive (no deletes, no archiving, no database entries) processing for folder: {folder_path}")
        for folder in os.listdir(folder_path):
            folder_full_path = os.path.join(folder_path, folder)
            if os.path.isdir(folder_full_path):
                for file_name in os.listdir(folder_full_path):
                    if file_name.endswith(".jpg") or file_name.endswith(".png"):
                        file_path = os.path.join(folder_full_path, file_name)

                        print (f"Processing height visuals for file: {file_path}")
                        processed_folder_path = f"{folder_full_path}/nd_processed/"
                        Path(processed_folder_path).mkdir(parents=True, exist_ok=True)

                        image_name = file_path.rsplit("/",1)[-1]
                        out_path = processed_folder_path + image_name

                        time.sleep(bulk_delay_s)

                        #step 2: process & check for successful processing

                        image = cv2.imread(str(file_path))
                        mask = pf.find_plants(file_path)
                        gu.saveOpenCVVisual(out_path, image, mask)

                        time.sleep(bulk_delay_s*2) #extra delay for graphing

                        print("\033[32m" + f"Processed and saved height visuals to {out_path}" + "\033[0m")

            time.sleep(bulk_delay_s)
    except Exception as e:
        print(e)
        print(f"\033[91mError\033[0m")