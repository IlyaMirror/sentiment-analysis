# sentiment-analysis
# 🎯 Анализатор тональности русскоязычных текстов

> Сравнительный анализ методов классификации тональности для коротких текстов (отзывы, твиты) на русском языке

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-orange)
![CUDA](https://img.shields.io/badge/CUDA-12.8-green)
![Accuracy](https://img.shields.io/badge/Accuracy-~90%25-brightgreen)

---

## 📌 О проекте

Система автоматической классификации тональности русскоязычных текстов с четырьмя обученными моделями и веб-интерфейсом. Разработана с практической ориентацией на задачи **digital-агентства**: мониторинг репутации, анализ отзывов клиентов, оценка эффективности контента.

❗❗❗ДЛЯ РАБОТЫ ПРОЕКТА НЕОБХОДИМО СКАЧАТЬ ПАПКИ DATA И MODELS: https://drive.google.com/drive/folders/18FoW8_aAPP661GpxlhxFJAeB3d4pkVHM?usp=sharing❗❗❗

---

## 🤖 Модели

| Модель | Accuracy | F1 | Описание |
|--------|----------|----|----------|
| TF-IDF + LinearSVC | **89.9%** | 0.898 | Лучшая по точности, работает мгновенно |
| TF-IDF + Logistic Regression | 89.7% | 0.896 | Быстрый baseline с вероятностями |
| TF-IDF + Gradient Boosting | 82.9% | 0.819 | Ансамблевый метод |
| **RuBERT** (fine-tune) | 89.2% | 0.891 | Лучший ROC-AUC, понимает контекст |

---

## 📊 Датасет

**Russian Sentiment Dataset** (Kaggle) — 290 458 отзывов с маркетплейсов на русском языке.

- `0` — нейтральный (~96k, удаляются при обучении)
- `1` — позитивный (~96k)
- `2` — негативный (~96k)

После фильтрации нейтральных: **193 000 записей**, идеальный баланс классов.

---

## 🚀 Быстрый старт

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. PyTorch с поддержкой CUDA (RTX 40/50 серия)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Запустить по порядку
python 1_download_dataset.py
python 2_preprocess.py
python 3_train_models.py
python 4_evaluate.py

# 4. Интерактивный анализ текста
python 5_predict.py

# 5. Веб-интерфейс с парсером Яндекс.Карт
pip install streamlit selenium webdriver-manager
streamlit run 6_parser_analyzer.py
```

---

## 📁 Структура проекта

```
├── 1_download_dataset.py     # Загрузка датасета через Kaggle API
├── 2_preprocess.py           # Очистка, лемматизация, фильтрация нейтральных
├── 3_train_models.py         # Обучение 4 моделей с антиоверфит-мерами
├── 4_evaluate.py             # Метрики, графики, анализ ошибок
├── 5_predict.py              # Интерактивный анализ текста
├── 6_parser_analyzer.py      # Streamlit UI + парсер Яндекс.Карт
├── requirements.txt
├── data/                     # Предобработанные датасеты
├── models/                   # Обученные модели
│   ├── bert_best/            # RuBERT (~700MB)
│   ├── lr_model.pkl
│   ├── svm_model.pkl
│   ├── gb_model.pkl
│   └── tfidf.pkl
└── results/                  # Метрики и графики
    └── plots/comparison.png
```

---

## 🛡️ Меры против переобучения

- **Dropout 0.2** на hidden и attention слоях RuBERT
- **Weight decay 0.01** в оптимизаторе AdamW
- **Early stopping** (patience = 3 эпохи)
- **Gradient clipping** (max_norm = 1.0)
- **Warmup scheduler** (первые 10% шагов)
- **Cross-validation 5-fold** для ML-моделей
- **Subsampling 0.8** в Gradient Boosting
- **Undersampling** при дисбалансе классов > 2:1

---

## 🖥️ Требования

| Компонент | Минимум | Рекомендуется |
|-----------|---------|---------------|
| GPU VRAM | 6 GB | 16 GB (RTX 5060 Ti) |
| RAM | 16 GB | 32 GB |
| Диск | 10 GB | 20 GB |
| Python | 3.10+ | 3.11 |
| CUDA | 11.7+ | 12.8 |

---

## 💼 Применение в digital-агентстве

| Сценарий | Инструмент |
|----------|-----------|
| Мониторинг репутации | `5_predict.py` → режим «пакет» |
| Анализ отзывов клиента | `6_parser_analyzer.py` → вставить URL Яндекс.Карт |
| Оценка контента | `5_predict.py` → ввести текст поста |
| Конкурентный анализ | `6_parser_analyzer.py` → URL конкурента |

---

## 📈 Результаты

Все модели **превысили целевой показатель 80-85%**. Пример консенсус-анализа:

```
  Logistic Regression:  ✅ ПОЗИТИВ  (уверенность 94%)
  LinearSVC:            ✅ ПОЗИТИВ  (уверенность 91%)
  Gradient Boosting:    ✅ ПОЗИТИВ  (уверенность 88%)
  RuBERT:               ✅ ПОЗИТИВ  (уверенность 97%)

  ИТОГ (голосование 4 моделей): ✅ ПОЗИТИВ  (100% согласны)
```

---

## 🔧 Технологии

`Python 3.11` · `PyTorch 2.11` · `Hugging Face Transformers` · `scikit-learn` · `pymorphy3` · `NLTK` · `Streamlit` · `Selenium` · `pandas` · `matplotlib`

---

## 📄 Лицензия

MIT
