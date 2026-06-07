"""
=============================================================
  ШАГ 2: Предобработка текстов
  - Очистка от лишних символов
  - Удаление стоп-слов (не несущих эмоциональной окраски)
  - Лемматизация
  - Удаление нейтральных отзывов
  - Балансировка классов
=============================================================
Запуск: python 2_preprocess.py
"""

import os
import re
import sys
import time
import pickle

import pandas as pd
import numpy as np
from tqdm import tqdm

print("=" * 60)
print("  ПРЕДОБРАБОТКА ТЕКСТОВ")
print("=" * 60)

# ── Установка зависимостей ───────────────────────────────────
print("\n[0/6] Проверка зависимостей...")
deps = {"pymorphy3": "pymorphy3", "nltk": "nltk", "sklearn": "scikit-learn"}
for mod, pkg in deps.items():
    try:
        __import__(mod)
        print(f"  ✓ {mod}")
    except ImportError:
        print(f"  → Установка {pkg}...")
        os.system(f"{sys.executable} -m pip install {pkg} -q")

import nltk
import pymorphy3 as pymorphy2  # pymorphy3 — совместимый форк для Python 3.11+
from sklearn.model_selection import train_test_split

# Скачиваем ресурсы NLTK
print("\n  Загрузка NLTK ресурсов...")
for res in ["stopwords", "punkt"]:
    try:
        nltk.data.find(f"corpora/{res}" if res == "stopwords" else f"tokenizers/{res}")
        print(f"  ✓ {res} уже скачан")
    except LookupError:
        nltk.download(res, quiet=True)
        print(f"  ✓ {res} скачан")

from nltk.corpus import stopwords

# ── 1. Загружаем датасет ─────────────────────────────────────
print("\n[1/6] Загрузка датасета...")
if not os.path.exists("dataset_path.txt"):
    print("  ✗ Файл dataset_path.txt не найден! Запустите 1_download_dataset.py")
    sys.exit(1)

with open("dataset_path.txt") as f:
    dataset_path = f.read().strip()

# Ищем CSV
csv_path = None
for root, dirs, files in os.walk(dataset_path):
    for fname in files:
        if fname.endswith(".csv"):
            csv_path = os.path.join(root, fname)
            break

if not csv_path:
    print("  ✗ CSV не найден!")
    sys.exit(1)

df = pd.read_csv(csv_path)
print(f"  ✓ Загружено {len(df):,} строк из {csv_path}")
print(f"  Колонки: {list(df.columns)}")

# ── Нормализуем колонки ──────────────────────────────────────
# Приводим к единому виду: text + label
text_col = None
label_col = None
for c in df.columns:
    cl = c.lower()
    if cl in ["text", "review", "comment", "отзыв", "текст", "body"]:
        text_col = c
    if cl in ["label", "sentiment", "tone", "тональность", "class", "target", "polarity"]:
        label_col = c

if text_col is None:
    text_col = df.columns[0]
    print(f"  ⚠ Колонка текста не определена автоматически, используем: {text_col}")
if label_col is None:
    label_col = df.columns[1]
    print(f"  ⚠ Колонка меток не определена автоматически, используем: {label_col}")

df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
df = df.dropna(subset=["text", "label"])
df["text"] = df["text"].astype(str)

print(f"\n  Распределение меток ДО фильтрации:")
for val, cnt in df["label"].value_counts().items():
    print(f"    {val!r}: {cnt:,}")

# ── 2. Убираем нейтральный класс ─────────────────────────────
print("\n[2/6] Удаление нейтральных отзывов...")

# Определяем метки позитива/негатива
label_vals = df["label"].unique().tolist()
print(f"  Уникальные метки: {label_vals}")

# Маппинг для Russian Sentiment Dataset:
#   0 = Neutral  → удаляем
#   1 = Positive → оставляем
#   2 = Negative → оставляем
NEUTRAL_MARKERS  = ["neutral", "нейтральный", "нейтральная", "нейтрально", "neut"]
POSITIVE_MARKERS = ["positive", "позитив", "позитивный", "pos", "good"]
NEGATIVE_MARKERS = ["negative", "негатив", "негативный", "neg", "bad"]

def normalize_label(val):
    sv = str(val).lower().strip()
    # Числовой маппинг: 0=neutral, 1=positive, 2=negative
    try:
        n = int(float(sv))
        if n == 0: return "neutral"
        if n == 1: return "positive"
        if n == 2: return "negative"
    except:
        pass
    if sv in [str(m).lower() for m in NEUTRAL_MARKERS]:
        return "neutral"
    if sv in [str(m).lower() for m in POSITIVE_MARKERS]:
        return "positive"
    if sv in [str(m).lower() for m in NEGATIVE_MARKERS]:
        return "negative"
    return sv  # оставляем как есть

df["label_norm"] = df["label"].apply(normalize_label)
print(f"\n  Нормализованные метки:")
for val, cnt in df["label_norm"].value_counts().items():
    pct = cnt / len(df) * 100
    print(f"    {val}: {cnt:,}  ({pct:.1f}%)")

# Фильтруем нейтральные
neutral_count = (df["label_norm"] == "neutral").sum()
df = df[df["label_norm"] != "neutral"].copy()
df["label"] = df["label_norm"]
df.drop(columns=["label_norm"], inplace=True)

print(f"\n  ✓ Удалено нейтральных: {neutral_count:,}")
print(f"  ✓ Осталось для анализа: {len(df):,}")
print(f"  Распределение после фильтрации:")
for val, cnt in df["label"].value_counts().items():
    print(f"    {val}: {cnt:,}")

# ── 3. Очистка текстов ───────────────────────────────────────
print("\n[3/6] Очистка текстов...")

# Эмоционально значимые символы — сохраняем восклицательный и вопросительный знаки
# как маркеры эмоций, остальное чистим

def clean_text(text: str) -> str:
    # Приводим к нижнему регистру
    text = text.lower()
    # Убираем URL
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Убираем HTML-теги
    text = re.sub(r"<[^>]+>", " ", text)
    # Убираем email
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    # Заменяем повторяющиеся знаки восклицания/вопроса на маркеры
    text = re.sub(r"!{2,}", " сильноположительно ", text)
    text = re.sub(r"\?{2,}", " вопросительно ", text)
    # Убираем цифры (не несут эмоциональной окраски в большинстве случаев)
    text = re.sub(r"\d+", " ", text)
    # Убираем спецсимволы, оставляем только кириллицу, латиницу и пробел
    text = re.sub(r"[^а-яёa-z\s]", " ", text)
    # Убираем одиночные буквы (кроме значимых)
    text = re.sub(r"\b[а-яёa-z]\b", " ", text)
    # Сжимаем пробелы
    text = re.sub(r"\s+", " ", text).strip()
    return text

tqdm.pandas(desc="  Очистка")
df["text_clean"] = df["text"].progress_apply(clean_text)
empty_after = (df["text_clean"].str.strip() == "").sum()
df = df[df["text_clean"].str.strip() != ""].copy()
print(f"  ✓ Удалено пустых после очистки: {empty_after}")

# ── 4. Лемматизация и удаление стоп-слов ────────────────────
print("\n[4/6] Лемматизация и удаление стоп-слов...")
print("  (Это займёт время — идёт морфологический анализ...)")

morph = pymorphy2.MorphAnalyzer()

# Расширенный список стоп-слов (NLTK + кастомные нейтральные)
STOP_WORDS = set(stopwords.words("russian"))
# Дополняем нейтральными служебными словами
EXTRA_STOPS = {
    "это", "так", "вот", "быть", "весь", "свой", "который", "мочь",
    "человек", "год", "время", "день", "рука", "говорить", "знать",
    "стать", "видеть", "же", "ещё", "уже", "сказать", "тоже",
    "её", "ему", "они", "мы", "вы", "он", "она", "то", "при",
    "из", "за", "от", "до", "по", "на", "в", "с", "к", "у",
    "о", "и", "а", "но", "или", "не", "ни", "бы", "ли",
    "хотя", "если", "когда", "потому", "чтобы", "как", "что",
    "где", "там", "здесь", "сюда", "туда", "всё", "всегда",
}
ALL_STOPS = STOP_WORDS | EXTRA_STOPS

def lemmatize_text(text: str) -> str:
    tokens = text.split()
    lemmas = []
    for token in tokens:
        if token in ALL_STOPS:
            continue
        parsed = morph.parse(token)
        if parsed:
            lemma = parsed[0].normal_form
            if lemma not in ALL_STOPS and len(lemma) > 2:
                lemmas.append(lemma)
    return " ".join(lemmas)

tqdm.pandas(desc="  Лемматизация")
df["text_lemma"] = df["text_clean"].progress_apply(lemmatize_text)

# Убираем слишком короткие тексты (после лемматизации)
df["token_count"] = df["text_lemma"].apply(lambda x: len(x.split()))
short_count = (df["token_count"] < 2).sum()
df = df[df["token_count"] >= 2].copy()
print(f"  ✓ Удалено слишком коротких текстов: {short_count}")
print(f"  ✓ Средняя длина текста: {df['token_count'].mean():.1f} токенов")

# ── 5. Балансировка классов ──────────────────────────────────
print("\n[5/6] Балансировка классов...")
class_counts = df["label"].value_counts()
min_count = class_counts.min()
print(f"  Размеры классов до балансировки:")
for cls, cnt in class_counts.items():
    print(f"    {cls}: {cnt:,}")

# Если дисбаланс > 2:1 — делаем undersampling мажоритарного класса
max_count = class_counts.max()
if max_count / min_count > 2:
    print(f"  ⚠ Дисбаланс {max_count/min_count:.1f}:1, применяем undersampling...")
    balanced_dfs = []
    target_size = min(min_count * 2, max_count)  # не режем слишком сильно
    for cls in df["label"].unique():
        cls_df = df[df["label"] == cls]
        if len(cls_df) > target_size:
            cls_df = cls_df.sample(target_size, random_state=42)
        balanced_dfs.append(cls_df)
    df = pd.concat(balanced_dfs).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  ✓ После балансировки:")
    for cls, cnt in df["label"].value_counts().items():
        print(f"    {cls}: {cnt:,}")
else:
    print("  ✓ Дисбаланс приемлемый, балансировка не нужна")

# Кодируем метки
label_map = {"positive": 1, "negative": 0}
df["label_id"] = df["label"].map(label_map)
unmapped = df["label_id"].isna().sum()
if unmapped > 0:
    print(f"  ⚠ {unmapped} строк с неизвестными метками удалено")
    df = df.dropna(subset=["label_id"])
df["label_id"] = df["label_id"].astype(int)

# ── 6. Train/Val/Test split ──────────────────────────────────
print("\n[6/6] Разделение на train/val/test...")
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42,
                                      stratify=df["label_id"])
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42,
                                    stratify=temp_df["label_id"])

print(f"  Train:  {len(train_df):,} ({len(train_df)/len(df)*100:.0f}%)")
print(f"  Val:    {len(val_df):,}  ({len(val_df)/len(df)*100:.0f}%)")
print(f"  Test:   {len(test_df):,}  ({len(test_df)/len(df)*100:.0f}%)")

# Сохраняем
os.makedirs("data", exist_ok=True)
train_df.to_csv("data/train.csv", index=False)
val_df.to_csv("data/val.csv", index=False)
test_df.to_csv("data/test.csv", index=False)
df.to_csv("data/full_processed.csv", index=False)

# Сохраняем маппинг меток
with open("data/label_map.pkl", "wb") as f:
    pickle.dump(label_map, f)

print(f"\n  ✓ Данные сохранены в папку data/")

# Примеры
print("\n── Примеры обработанных текстов ───────────────────────")
for _, row in df.sample(4, random_state=1).iterrows():
    print(f"\n  [{row['label']}]")
    print(f"  Исходный:    {row['text'][:100]}...")
    print(f"  Обработанный: {row['text_lemma'][:100]}...")

print("\n" + "=" * 60)
print("  ГОТОВО! Следующий шаг: python 3_train_models.py")
print("=" * 60)
