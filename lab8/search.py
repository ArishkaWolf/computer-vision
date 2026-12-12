import json
import pickle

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
    if descriptors is None or len(descriptors) == 0:
        return None
    return descriptors


# Шаг 4. Мешок визуальных слов
def encode_image(image, model):
    descriptors = get_descriptors(image)
    if descriptors is None:
        return None

    words = model.predict(descriptors)
    histogram = np.bincount(words, minlength=model.n_clusters).astype(np.float32)
    return histogram / np.linalg.norm(histogram)


# Шаг 6. Загрузка базы и поиск ближайших соседей
def load_index():
    with open("kmeans.pkl", "rb") as file:
        model = pickle.load(file)
    database = pd.read_csv("database.csv")
    vectors = np.array(database["vector"].apply(json.loads).tolist(), dtype=np.float32)
    neighbors = NearestNeighbors(metric="cosine")
    neighbors.fit(vectors)
    return model, database, neighbors


def find_similar(image, k, model, database, neighbors):
    if not 1 <= k <= len(database):
        raise ValueError(f"Выберите K от 1 до {len(database)}.")
    vector = encode_image(image, model)
    if vector is None:
        raise ValueError("SIFT не нашёл ключевых точек. Выберите более детальное фото.")

    distances, indices = neighbors.kneighbors([vector], n_neighbors=k)
    paths = database.iloc[indices[0]]["path"]
    return [(read_image(path), path, float(distance))
            for path, distance in zip(paths, distances[0])]
