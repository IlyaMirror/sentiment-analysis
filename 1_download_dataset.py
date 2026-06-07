"""
=============================================================
  ШАГ 1: Загрузка датасета Russian Sentiment Dataset с Kaggle
=============================================================
Запуск: python 1_download_dataset.py
"""

import os
import sys
import time

print("=" * 60)
print("  ЗАГРУЗКА RUSSIAN SENTIMENT DATASET")
print("=" * 60)

# ── 1. Проверяем kagglehub ───────────────────────────────────
print("\n[1/3] Проверка зависимостей...")
try:
    import kagglehub
    print("  ✓ kagglehub найден")
except ImportError:
    print("  ✗ kagglehub не установлен. Установка...")
    os.system(f"{sys.executable} -m pip install kagglehub -q")
    import kagglehub
    print("  ✓ kagglehub установлен")

try:
    import pandas as pd
    print("  ✓ pandas найден")
except ImportError:
    os.system(f"{sys.executable} -m pip install pandas -q")
    import pandas as pd

# ── 2. Скачиваем датасет ────────────────────────────────────
print("\n[2/3] Загрузка датасета с Kaggle...")
print("  → Подключение к Kaggle API...")
start = time.time()

path = kagglehub.dataset_download("mar1mba/russian-sentiment-dataset")
elapsed = time.time() - start

print(f"  ✓ Датасет загружен за {elapsed:.1f} сек.")
print(f"  ✓ Путь к файлам: {path}")

# ── 3. Сканируем и сохраняем путь ───────────────────────────
print("\n[3/3] Сканирование содержимого...")
files = []
for root, dirs, fnames in os.walk(path):
    for f in fnames:
        full = os.path.join(root, f)
        size = os.path.getsize(full) / 1024
        files.append((f, full, size))
        print(f"  📄 {f:40s}  {size:8.1f} KB")

# Ищем CSV-файл
csv_files = [f for f in files if f[0].endswith(".csv")]
if not csv_files:
    print("\n  ✗ CSV-файлы не найдены! Проверьте датасет вручную.")
    sys.exit(1)

# Показываем превью данных
print("\n── Превью данных ──────────────────────────────────────")
for name, full_path, size in csv_files:
    print(f"\n  Файл: {name}")
    try:
        df = pd.read_csv(full_path)
        print(f"  Строк: {len(df):,}  |  Колонок: {len(df.columns)}")
        print(f"  Колонки: {list(df.columns)}")
        if "label" in df.columns or "sentiment" in df.columns:
            label_col = "label" if "label" in df.columns else "sentiment"
            print(f"  Распределение меток ({label_col}):")
            for val, cnt in df[label_col].value_counts().items():
                print(f"    {val}: {cnt:,} записей")
        print(f"\n  Первые 3 строки:")
        print(df.head(3).to_string(index=False))
    except Exception as e:
        print(f"  Ошибка чтения: {e}")

# Сохраняем путь для следующих скриптов
with open("dataset_path.txt", "w") as f:
    f.write(path)
print(f"\n  ✓ Путь сохранён в dataset_path.txt")

print("\n" + "=" * 60)
print("  ГОТОВО! Следующий шаг: python 2_preprocess.py")
print("=" * 60)
