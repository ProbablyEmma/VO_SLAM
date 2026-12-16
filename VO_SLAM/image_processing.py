from VO_SLAM import loader
from VO_SLAM import DATA_DIR, PACKAGE_DIR, SETTINGS_FILE

import numpy as np
import cv2




class ImageDescriptor:
    def __init__(self):
        self.descriptor = cv2.ORB_create()
        # camera matrix
        self.K = np.array([
            [721.5377, 0, 609.5593],
            [0, 0721.5377, 172.8540],
            [0, 0, 1]
        ], dtype=np.float64)

    def keypoints_find(self, img):
        # find the keypoints with ORB
        kp, des = self.descriptor.detectAndCompute(img, None)
        return kp, des

    def keypoints_draw(self, img, kp, des):
        # draw only keypoints location,not size and orientation
        img2 = cv2.drawKeypoints(img,kp,None,color=(0,255,0), flags=0)
        cv2.imshow("Keypoints", img2)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def find_keypoint_matches(self, des1, des2):
        #find correspondance between two sets of features
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING) #brute force matching algorithm
        matches = matcher.knnMatch(des1, des2, k=2)
        #use the Lowes test to find valid matches
        valid_matches = [
            m for m, n in matches
            if m.distance < 0.85 * n.distance
        ]
        return valid_matches

    def find_pose_change(self, matches, kp1, kp2):
        #find pixel coordinates for the keypoints that match
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

        # compute essential matrix. we'll use the RANSAC alg to make the performance a bit better
        E, E_mask = cv2.findEssentialMat(pts1,pts2,self.K,method=cv2.RANSAC)

        # find inliers post-RANSAC (~ make sure the previous matches are A-OK)
        inlier1 = pts1[E_mask.ravel() == 1]
        inlier2 = pts2[E_mask.ravel() == 1]
        # compute rotation and translation now
        retval, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, self.K,mask=E_mask.copy())
        return retval, R, t, pose_mask

