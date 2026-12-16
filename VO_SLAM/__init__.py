###
# DEFINE BASIC DIRECTORIES AND COMMON RESSOURCES HERE #
###

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
SETTINGS_FILE = PACKAGE_DIR / "settings.yaml"