from VO_SLAM import DATA_DIR, PACKAGE_DIR, SETTINGS_FILE
from VO_SLAM import image_processing

import cv2
import yaml
from pathlib import Path

# SETTINGS #
with open(SETTINGS_FILE, "r") as settings:
    config = yaml.safe_load(settings)

class Loader:
    def __init__(self, config_data, data_base_directory):
        self.data_path = None
        self.available_files = []
        self.config_data = config_data
        self.data_base_directory = data_base_directory
        self.recording_length = 0

        # setup
        self._get_base_data_dir_()
        self._list_files_in_dataset_dir()
        self._get_recording_length_()


    # BASE SETUP METHODS #
    def _get_base_data_dir_(self):
        # Obtain the base directory for the images
        dataset_conf = self.config_data.get("dataset")
        folder_name = dataset_conf.get("directory")
        self.data_path = self.data_base_directory / folder_name
        if not(self.data_path.exists()):
            raise FileNotFoundError(f"Config Error: listed dataset in {self.data_path} not found, check settings.yaml file")

    def _list_files_in_dataset_dir(self):
        if not(self.data_path is None):
            image_iter = self.data_path.glob("*.png")
            self.available_files = list(image_iter)

    def sample_draw_image(self, image_index = 0):
        if len(self.available_files) == 0:
            raise Exception("Cannot sample random image from empty list!")
        if (image_index >= len(self.available_files)):
            raise Exception(f"Index out of range! Dataset only contains {len(self.available_files)} images")
        else:
            img = cv2.imread(self.available_files[image_index])
            cv2.imshow("Image", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    def load_image_idx(self, image_index):
        if len(self.available_files) == 0:
            raise Exception("Cannot sample random image from empty list!")
        if (image_index >= len(self.available_files)):
            raise Exception(f"Index out of range! Dataset only contains {len(self.available_files)} images")
        else:
            img = cv2.imread(self.available_files[image_index])
        return img

    def _get_recording_length_(self):
        self.recording_length = len(self.available_files)



def main():
    ld = Loader(config, DATA_DIR)
    prep = image_processing.ImageDescriptor()

    img = ld.load_image_idx(55)
    kp, des = prep.keypoints_find(img)
    img2 = prep.keypoints_draw(img, kp, des)

    cv2.imshow("Image", img2)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()