import json
import pickle
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from search import encode_image, get_descriptors, read_image


# Шаг 1. Загрузка изображений
def load_images(archive, folder, count):
    folder = Path("data") / folder
    folder.mkdir(parents=True, exist_ok=True)
    if len(list(folder.glob("*.jpg"))) < count:
        path = Path("data") / archive
        if not path.exists():
            url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
            urlretrieve(url + archive, path.with_suffix(".part"))
            path.with_suffix(".part").replace(path)

        with ZipFile(path) as dataset:
            names = sorted(name for name in dataset.namelist() if name.endswith(".jpg"))
            for name in names[:count]:
                (folder / Path(name).name).write_bytes(dataset.read(name))

    paths = sorted(folder.glob("*.jpg"))[:count]
    if len(paths) != count:
        raise ValueError(f"Недостаточно изображений в {folder}")
    return paths


# Шаг 2. Объединение дескрипторов
def collect_descriptors(paths):
    parts = []
    for path in paths:
        descriptors = get_descriptors(read_image(path))
        if descriptors is not None:
            parts.append(descriptors)

    data = np.vstack(parts)
    print("Всего дескрипторов:", len(data))
    if len(data) > 200_000:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(data), 200_000, replace=False)
        data = data[indices]
    return data


# Шаг 3. Обучение и сохранение модели
def train_model(data):
    model = KMeans(n_clusters=512, n_init=1, random_state=42)
    model.fit(data)
    with open("kmeans.pkl", "wb") as file:
        pickle.dump(model, file)
    return model


# Шаг 5. Индексация базы изображений
def build_database(paths, model):
    rows = []
    for i, path in enumerate(paths, start=1):
        vector = encode_image(read_image(path), model)
        if vector is not None:
            rows.append([i, path.as_posix(), json.dumps(vector.tolist())])
        if i % 200 == 0:
            print(f"Обработано {i} из {len(paths)}")

    database = pd.DataFrame(rows, columns=["id", "path", "vector"])
    database.to_csv("database.csv", index=False)
    return database


if __name__ == "__main__":
    train_paths = load_images("coco128.zip", "coco128", 128)
    voc_paths = load_images("VOCtrainval_11-May-2012.zip", "voc2012", 1201)
    query_path = Path("data/voc2012/2007_006899.jpg")
    base_paths = [path for path in voc_paths if path != query_path]
    descriptors = collect_descriptors(train_paths)
    model = train_model(descriptors)
    database = build_database(base_paths, model)
    print("Изображений в базе:", len(database))
