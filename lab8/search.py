import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.neighbors import NearestNeighbors


# Шаг 2. Дескрипторы ключевых точек
def read_image(file):
    with Image.open(file) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def get_descriptors(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create()
    _, descriptors = sift.detectAndCompute(gray, None)
    return descriptors
