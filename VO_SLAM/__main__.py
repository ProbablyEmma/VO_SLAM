from VO_SLAM import loader, image_processing, mapper
from VO_SLAM import DATA_DIR, PACKAGE_DIR, SETTINGS_FILE

import yaml


class VisualOdometry:
    def __init__(self, DATA_DIR, PACKAGE_DIR, SETTINGS_FILE):
        # commonly needed data, logged here
        self.config = None
        self.DATA_DIR = DATA_DIR
        self.PACKAGE_DIR = PACKAGE_DIR
        self.SETTINGS_FILE = SETTINGS_FILE

        # modules
        self.loader = None
        self.mapper = None
        self.prep = None
        self.init_flag = None

        #information about the data file
        self.recording_length_frames = 0
        self.current_frame_idx = 0

        # init the module now
        self.__init_module__()


    def run(self):
        # first fetch
        if self.init_flag is None:
            raise Exception("Initialization failed")
        for idx in range(self.recording_length_frames - 1):
            # get two adjacent images
            img1 = self.loader.load_image_idx(idx)
            img2 = self.loader.load_image_idx(idx + 1)
            # get keypoints for both
            kp1, des1 = self.prep.keypoints_find(img1)
            kp2, des2 = self.prep.keypoints_find(img2)
            # match keypoints
            matches = self.prep.find_keypoint_matches(des1, des2)
            retval, R, t, mask = self.prep.find_pose_change(matches, kp1, kp2)
            print(idx)

    def __init_module__(self):
        # fetch config
        with open(self.SETTINGS_FILE, "r") as settings:
            self.config = yaml.safe_load(settings)
        #init the required modules
        self.loader = loader.Loader(self.config, self.DATA_DIR)
        self.mapper = mapper.Mapper()
        self.prep = image_processing.ImageDescriptor()
        self.init_flag = True
        # get recording info
        self.recording_length_frames = self.loader.recording_length





def main():
    runner = VisualOdometry(DATA_DIR, PACKAGE_DIR, SETTINGS_FILE)
    runner.run()


if __name__ == "__main__":
    main()