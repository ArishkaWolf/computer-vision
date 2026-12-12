from pathlib import Path

import streamlit as st
from PIL import Image

from search import find_similar, load_index, read_image


# Шаг 7. Интерфейс поиска
st.set_page_config(page_title="Поиск похожих изображений", layout="wide")
st.title("Поиск похожих изображений")


@st.cache_resource(max_entries=1)
def get_index(database_version):
    return load_index()


if not Path("kmeans.pkl").exists() or not Path("database.csv").exists():
    st.info("Сначала выполните шаги 1–5 в блокноте или запустите python prepare.py.")
    st.stop()

# После повторной индексации загрузим новую таблицу и соответствующую модель.
model, database, neighbors = get_index(Path("database.csv").stat().st_mtime_ns)
st.caption(f"Pascal VOC 2012 · {len(database)} изображений · {model.n_clusters} визуальных слов")

query, results = st.columns([1, 2], gap="large")

with query:
    st.subheader("Запрос")
    uploaded_file = st.file_uploader(
        "Загрузите изображение", type=["png", "jpg", "jpeg", "webp", "tiff"]
    )
    k = st.number_input("Количество результатов (K)", 1, len(database), 6)

    try:
        if uploaded_file is None:
            image = read_image("data/voc2012/2007_006899.jpg")
            st.caption("Пример из Pascal VOC. Этот снимок не входит в базу поиска.")
        else:
            image = read_image(uploaded_file)
    except (OSError, Image.DecompressionBombError):
        st.error("Не удалось открыть изображение. Выберите другой файл.")
        st.stop()
    st.image(image, width=420)

with results:
    st.subheader("Похожие изображения")
    st.caption("Чем меньше косинусное расстояние, тем ближе изображение к запросу.")
    try:
        matches = find_similar(image, k, model, database, neighbors)
    except ValueError as error:
        st.warning(str(error))
        st.stop()

    for i, (photo, path, distance) in enumerate(matches):
        if i % 3 == 0:
            columns = st.columns(3)
        with columns[i % 3]:
            photo.thumbnail((360, 260))
            st.image(photo)
            st.caption(f"{i + 1}. {Path(path).name} · {distance:.4f}")
