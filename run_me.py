import os
from detector import Detector

# Mirror URL on Google Cloud Storage (same file)
modelURL = "https://storage.googleapis.com/download.tensorflow.org/models/object_detection/tf2/20200711/ssd_mobilenet_v2_320x320_coco17_tpu-8.tar.gz"


classFile = os.path.join(os.path.dirname(__file__), "coco.names")

if __name__ == "__main__":
    d = Detector()
    d.readClasses(classFile)
    d.downloadModel(modelURL)