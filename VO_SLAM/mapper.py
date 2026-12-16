from VO_SLAM import loader
from VO_SLAM import image_processing
from VO_SLAM import DATA_DIR, PACKAGE_DIR, SETTINGS_FILE

import numpy as np
import cv2

class Mapper:
    def __init__(self):
        self.pose_initial = np.eye(4)
        self.pose_history = [self.pose_initial]

    def update_and_log_pose(self, R, t):
        #find the transformation based on R and t from the inter frame change
        pose_transform = np.eye(4)
        pose_transform[0:3, 0:3] = R
        pose_transform[0:3, 3] = t.ravel()
        #append new pose
        new_pose = pose_transform @ self.pose_history[-1]
        pose_transform = np.linalg.inv(pose_transform)
        self.pose_history.append(new_pose)