import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import get_file

np.random.seed(123)

class Detector:
    def __init__(self):
        self.classesList = []
        self.colorList = None
        self.modelName = None
        self.cacheDir = "./pretrained_models"

    def readClasses(self, classesFilePath):
        with open(classesFilePath, 'r') as f:
            self.classesList = f.read().splitlines()

        self.colorList = np.random.uniform(low=0, high=255, size=(len(self.classesList), 3))
        print("Loaded classes:", len(self.classesList), "| Colors:", len(self.colorList))

    def downloadModel(self, modelURL):
        file_name = os.path.basename(modelURL)
        self.modelName = file_name[:file_name.index('.')]  # e.g., ssd_mobilenet_v2_...
        os.makedirs(self.cacheDir, exist_ok=True)

        file_path = get_file(
            fname=file_name,
            origin=modelURL,
            cache_dir=self.cacheDir,
            cache_subdir="checkpoints",
            extract=True
        )
        self.modelName = file_name.split(".tar")[0]
        self.modelDir = os.path.join(self.cacheDir, "checkpoints", self.modelName)
        print("Downloaded archive:", file_path)
        print("Expected extract dir:", self.modelDir)
        print("Exists?", os.path.isdir(self.modelDir))