from VO_SLAM import loader
from VO_SLAM import DATA_DIR, PACKAGE_DIR, SETTINGS_FILE

import numpy as np
import cv2




class ImageDescriptor:
    def __init__(self):
        self.orb = cv2.ORB_create()

    def keypoints_find(self, img):
        # find the keypoints with ORB
        kp, des = self.orb.detectAndCompute(img, None)
        return kp, des

    def keypoints_draw(self, img, kp, des):
        # draw only keypoints location,not size and orientation
        img2 = cv2.drawKeypoints(img,kp,None,color=(0,255,0), flags=0)
        cv2.imshow("Keypoints", img2)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    ld = loader.Loader(config, DATA_DIR)
    ld.sample_draw_image(55)

if __name__ == "__main__":
    main()

