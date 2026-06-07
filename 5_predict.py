"""
=============================================================
  ШАГ 5: Интерактивная классификация тональности
  - Анализ пользовательского текста всеми моделями
  - Вывод уверенности предсказания
  - Режим пакетного анализа из файла/списка
  - Digital-агентство: готовый инструмент для SMM
=============================================================
Запуск: python 5_predict.py
"""

import os
import sys
import re
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import joblib
import torch
import torch.nn.functional as F

print("=" * 60)
print("  АНАЛИЗАТОР ТОНАЛЬНОСТИ ТЕКСТА")
print("  (Digital-агентство: SMM, мониторинг, отзывы)")
print("=" * 60)

# ── Загрузка NLTK / pymorphy2 ────────────────────────────────
import nltk
import pymorphy3 as pymorphy2  # pymorphy3 — совместимый форк для Python 3.11+
from nltk.corpus import stopwords

for res in ["stopwords", "punkt"]:
    try:
        nltk.data.find(f"corpora/{res}" if res == "stopwords" else f"tokenizers/{res}")
    except LookupError:
        nltk.download(res, quiet=True)

morph      = pymorphy2.MorphAnalyzer()
STOP_WORDS = set(stopwords.words("russian"))
EXTRA_STOPS = {
    "это", "так", "вот", "быть", "весь", "свой", "который", "мочь",
    "человек", "год", "время", "день", "рука", "говорить", "знать",
    "стать", "видеть", "же", "ещё", "уже", "сказать", "тоже",
    "её", "ему", "они", "мы", "вы", "он", "она", "то",
}
ALL_STOPS = STOP_WORDS | EXTRA_STOPS

# ── Preprocessing ─────────────────────────────────────────────
def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"!{2,}", " сильноположительно ", text)
    text = re.sub(r"\?{2,}", " вопросительно ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^а-яёa-z\s]", " ", text)
    text = re.sub(r"\b[а-яёa-z]\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    lemmas = []
    for tok in tokens:
        if tok in ALL_STOPS: continue
        parsed = morph.parse(tok)
        if parsed:
            lemma = parsed[0].normal_form
            if lemma not in ALL_STOPS and len(lemma) > 2:
                lemmas.append(lemma)
    return " ".join(lemmas)

# ── Загрузка моделей ─────────────────────────────────────────
print("\n  Загрузка моделей...")
models_loaded = {}

try:
    tfidf     = joblib.load("models/tfidf.pkl")
    lr_model  = joblib.load("models/lr_model.pkl")
    svm_model = joblib.load("models/svm_model.pkl")
    gb_model  = joblib.load("models/gb_model.pkl")
    selector  = joblib.load("models/gb_selector.pkl")
    models_loaded["TF-IDF + LR"]  = "ok"
    models_loaded["TF-IDF + SVM"] = "ok"
    models_loaded["TF-IDF + GB"]  = "ok"
    print("  ✓ ML-модели (LR, SVM, GB)")
except Exception as e:
    print(f"  ⚠ ML-модели не загружены: {e}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert_loaded = False
if os.path.exists("models/bert_best"):
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tokenizer  = AutoTokenizer.from_pretrained("models/bert_best")
        bert_model = AutoModelForSequenceClassification.from_pretrained("models/bert_best").to(device)
        bert_model.eval()
        bert_loaded = True
        models_loaded["RuBERT"] = "ok"
        print(f"  ✓ RuBERT ({device})")
    except Exception as e:
        print(f"  ⚠ RuBERT не загружен: {e}")
else:
    print("  ⚠ RuBERT модель не найдена (папка models/bert_best)")

print(f"\n  Загружено моделей: {len(models_loaded)}")

# ── Функция анализа ──────────────────────────────────────────
ID2LABEL = {1: "ПОЗИТИВ ✅", 0: "НЕГАТИВ ❌"}

def analyze(text: str, verbose: bool = True) -> dict:
    """Анализирует текст всеми доступными моделями."""
    processed = preprocess(text)

    if verbose:
        print(f"\n  Текст: {text[:120]}")
        print(f"  Обработан: {processed[:100]}")
        print()

    votes = []
    report = {}

    # ML-модели
    if "TF-IDF + LR" in models_loaded:
        vec = tfidf.transform([processed])

        # LR
        lr_pred  = lr_model.predict(vec)[0]
        lr_proba = lr_model.predict_proba(vec)[0][lr_pred]
        report["LR"]  = {"label": lr_pred, "confidence": lr_proba}
        votes.append(lr_pred)
        if verbose:
            print(f"  Logistic Regression:  {ID2LABEL[lr_pred]}  (уверенность {lr_proba:.1%})")

        # SVM
        svm_pred = svm_model.predict(vec)[0]
        svm_df   = svm_model.decision_function(vec)[0]
        svm_conf = abs(svm_df) / (abs(svm_df) + 1)  # нормализация
        report["SVM"] = {"label": svm_pred, "confidence": float(svm_conf)}
        votes.append(svm_pred)
        if verbose:
            print(f"  LinearSVC:            {ID2LABEL[svm_pred]}  (уверенность {svm_conf:.1%})")

        # GB
        vec_sel  = selector.transform(vec)
        gb_pred  = gb_model.predict(vec_sel)[0]
        gb_proba = gb_model.predict_proba(vec_sel)[0][gb_pred]
        report["GB"]  = {"label": gb_pred, "confidence": float(gb_proba)}
        votes.append(gb_pred)
        if verbose:
            print(f"  Gradient Boosting:    {ID2LABEL[gb_pred]}  (уверенность {gb_proba:.1%})")

    # BERT
    if bert_loaded:
        enc = tokenizer(
            processed, max_length=128, padding="max_length",
            truncation=True, return_tensors="pt"
        )
        with torch.no_grad():
            outputs = bert_model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device)
            )
        probs     = F.softmax(outputs.logits, dim=-1)[0]
        bert_pred = probs.argmax().item()
        bert_conf = probs[bert_pred].item()
        report["BERT"] = {"label": bert_pred, "confidence": bert_conf}
        votes.append(bert_pred)
        if verbose:
            print(f"  RuBERT:               {ID2LABEL[bert_pred]}  (уверенность {bert_conf:.1%})")

    # Голосование
    if votes:
        final = 1 if sum(votes) > len(votes) / 2 else 0
        confidence = sum(1 for v in votes if v == final) / len(votes)
        report["final"] = {"label": final, "confidence": confidence}

        if verbose:
            print(f"\n  ─────────────────────────────────────────")
            print(f"  ИТОГ (голосование {len(votes)} моделей):")
            print(f"  {ID2LABEL[final]}  ({confidence:.0%} моделей согласны)")
            if final == 1:
                print(f"  → Рекомендация: позитивная реакция аудитории")
            else:
                print(f"  → Рекомендация: необходима реакция / работа с негативом")

    return report

# ── ПРИМЕРЫ ──────────────────────────────────────────────────
print("\n" + "─" * 60)
print("  ДЕМОНСТРАЦИЯ РАБОТЫ (примеры для digital-агентства)")
print("─" * 60)

examples = [
    "Отличный сервис! Всё понравилось, обязательно вернусь снова",
    "Ужасное качество, деньги на ветер, никому не советую",
    "Реклама была интересной, кликнул и не пожалел о покупке",
    "Почему у конкурентов всё лучше? Разочарован полностью",
    "Работаю с этим агентством год — результат говорит сам за себя",
]

for ex in examples:
    print("\n" + "─" * 50)
    analyze(ex)

# ── ИНТЕРАКТИВНЫЙ РЕЖИМ ──────────────────────────────────────
print("\n" + "=" * 60)
print("  ИНТЕРАКТИВНЫЙ РЕЖИМ")
print("  Введите текст для анализа (или команды):")
print("  'пакет' — анализ нескольких текстов")
print("  'файл'  — загрузить тексты из файла")
print("  'выход' — завершить")
print("=" * 60)

while True:
    try:
        user_input = input("\n  ➤ Введите текст: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n  До свидания!")
        break

    if not user_input:
        continue

    if user_input.lower() in ["выход", "exit", "quit", "q"]:
        print("  До свидания!")
        break

    elif user_input.lower() == "пакет":
        print("  Введите тексты по одному (пустая строка — завершить):")
        batch_texts = []
        while True:
            try:
                t = input(f"  [{len(batch_texts)+1}] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not t:
                break
            batch_texts.append(t)

        if batch_texts:
            print(f"\n  Анализ {len(batch_texts)} текстов...")
            pos_count = 0
            neg_count = 0
            for i, t in enumerate(batch_texts, 1):
                r = analyze(t, verbose=False)
                if r.get("final"):
                    label = r["final"]["label"]
                    conf  = r["final"]["confidence"]
                    lbl_str = ID2LABEL[label]
                    if label == 1: pos_count += 1
                    else:          neg_count += 1
                    print(f"  [{i:2d}] {lbl_str}  ({conf:.0%})  {t[:70]}...")

            total = pos_count + neg_count
            print(f"\n  📊 ОТЧЁТ ПО ПАКЕТУ:")
            print(f"  Позитив: {pos_count} ({pos_count/total:.1%})")
            print(f"  Негатив: {neg_count} ({neg_count/total:.1%})")
            print(f"  → Индекс позитивности: {pos_count/total:.1%}")

    elif user_input.lower() == "файл":
        filepath = input("  Путь к файлу (txt, один текст на строку): ").strip()
        if os.path.exists(filepath):
            with open(filepath, encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
            print(f"  Загружено {len(lines)} строк")
            pos_count = neg_count = 0
            for i, line in enumerate(lines, 1):
                r = analyze(line, verbose=False)
                if r.get("final"):
                    label = r["final"]["label"]
                    conf  = r["final"]["confidence"]
                    if label == 1: pos_count += 1
                    else:          neg_count += 1
                    print(f"  [{i:3d}] {ID2LABEL[label]} ({conf:.0%}) {line[:60]}...")
            total = pos_count + neg_count
            if total > 0:
                print(f"\n  📊 Позитив: {pos_count/total:.1%}  |  Негатив: {neg_count/total:.1%}")
        else:
            print(f"  ✗ Файл не найден: {filepath}")

    else:
        analyze(user_input)
