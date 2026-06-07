"""
=============================================================
  ШАГ 3: Обучение моделей классификации тональности
  Модели:
    1. TF-IDF + Logistic Regression  (baseline)
    2. TF-IDF + SVM                  (классика)
    3. TF-IDF + Gradient Boosting    (ансамбль)
    4. RuBERT fine-tune              (трансформер, основная модель)
  
  Антиоверфиттинговые меры:
    - Early stopping (BERT)
    - Dropout + weight decay (BERT)
    - Cross-validation (ML-модели)
    - Регуляризация C/alpha
    - Gradient clipping (BERT)
=============================================================
Запуск: python 3_train_models.py
"""

import os
import sys
import time
import pickle
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

print("=" * 60)
print("  ОБУЧЕНИЕ МОДЕЛЕЙ ТОНАЛЬНОСТИ")
print("=" * 60)

# ── Проверка зависимостей ────────────────────────────────────
print("\n[0/5] Проверка зависимостей...")
for pkg in ["sklearn", "torch", "transformers"]:
    try:
        __import__(pkg)
        print(f"  ✓ {pkg}")
    except ImportError:
        install = {"sklearn": "scikit-learn", "torch": "torch", "transformers": "transformers"}
        os.system(f"{sys.executable} -m pip install {install[pkg]} -q")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, f1_score
import joblib

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

# ── GPU ──────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"\n  🖥 GPU: {gpu_name}  ({vram:.1f} GB VRAM)")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
else:
    print(f"\n  ⚠ GPU не найден, используем CPU")

# ── 1. Загрузка данных ──────────────────────────────────────
print("\n[1/5] Загрузка предобработанных данных...")
for f in ["data/train.csv", "data/val.csv", "data/test.csv"]:
    if not os.path.exists(f):
        print(f"  ✗ {f} не найден! Запустите 2_preprocess.py")
        sys.exit(1)

train_df = pd.read_csv("data/train.csv")
val_df   = pd.read_csv("data/val.csv")
test_df  = pd.read_csv("data/test.csv")

print(f"  ✓ Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

X_train = train_df["text_lemma"].fillna("").tolist()
y_train = train_df["label_id"].tolist()
X_val   = val_df["text_lemma"].fillna("").tolist()
y_val   = val_df["label_id"].tolist()
X_test  = test_df["text_lemma"].fillna("").tolist()
y_test  = test_df["label_id"].tolist()

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

results = {}  # Сохраняем результаты всех моделей

# ─────────────────────────────────────────────────────────────
# 2. BASELINE ML-МОДЕЛИ (TF-IDF)
# ─────────────────────────────────────────────────────────────
print("\n[2/5] Обучение ML-моделей (TF-IDF)...")

# TF-IDF конфигурация
tfidf = TfidfVectorizer(
    ngram_range=(1, 3),
    max_features=100_000,
    sublinear_tf=True,
    min_df=2,
    max_df=0.95,
    analyzer="word",
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf   = tfidf.transform(X_val)
X_test_tfidf  = tfidf.transform(X_test)
print(f"  ✓ TF-IDF матрица: {X_train_tfidf.shape}")

# ── 2a. Logistic Regression ──────────────────────────────────
print("\n  ── Logistic Regression ──")
lr_model = LogisticRegression(
    C=1.0,              # регуляризация (антиоверфит)
    max_iter=1000,
    solver="lbfgs",
    random_state=42,
    n_jobs=1,           # Windows: избегаем multiprocessing
)
t0 = time.time()
lr_model.fit(X_train_tfidf, y_train)
train_time = time.time() - t0

# Cross-validation для проверки на оверфит
cv_scores = cross_val_score(lr_model, X_train_tfidf, y_train, cv=5, scoring="accuracy", n_jobs=1)
print(f"  CV accuracy (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

val_pred = lr_model.predict(X_val_tfidf)
val_acc  = accuracy_score(y_val, val_pred)
val_f1   = f1_score(y_val, val_pred)
print(f"  Val Accuracy: {val_acc:.4f}  |  F1: {val_f1:.4f}  |  Время: {train_time:.1f}s")

# Проверка оверфита: train vs val
train_acc_lr = accuracy_score(y_train, lr_model.predict(X_train_tfidf))
overfit_gap = train_acc_lr - val_acc
print(f"  Train Acc: {train_acc_lr:.4f}  |  Gap (train-val): {overfit_gap:.4f}", end="")
print(f"  {'⚠ ОВЕРФИТ' if overfit_gap > 0.1 else '  ✓ нормально'}")

joblib.dump(lr_model, "models/lr_model.pkl")
joblib.dump(tfidf,    "models/tfidf.pkl")
results["LogisticRegression"] = {"val_acc": val_acc, "val_f1": val_f1, "train_time": train_time}

# ── 2b. SVM ─────────────────────────────────────────────────
print("\n  ── LinearSVC ──")
svm_model = LinearSVC(
    C=0.5,              # регуляризация
    max_iter=2000,
    random_state=42,
    dual="auto",
)
t0 = time.time()
svm_model.fit(X_train_tfidf, y_train)
train_time = time.time() - t0

cv_scores = cross_val_score(svm_model, X_train_tfidf, y_train, cv=5, scoring="accuracy", n_jobs=1)
print(f"  CV accuracy (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

val_pred = svm_model.predict(X_val_tfidf)
val_acc  = accuracy_score(y_val, val_pred)
val_f1   = f1_score(y_val, val_pred)
print(f"  Val Accuracy: {val_acc:.4f}  |  F1: {val_f1:.4f}  |  Время: {train_time:.1f}s")

joblib.dump(svm_model, "models/svm_model.pkl")
results["LinearSVC"] = {"val_acc": val_acc, "val_f1": val_f1, "train_time": train_time}

# ── 2c. Gradient Boosting (облегчённая версия для скорости) ──
print("\n  ── Gradient Boosting (subsampled) ──")
gb_model = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,      # антиоверфит
    min_samples_leaf=5,
    random_state=42,
)
# GB на разреженных матрицах медленный — используем только топ признаки
from sklearn.feature_selection import SelectPercentile, chi2
selector = SelectPercentile(chi2, percentile=30)
X_tr_sel = selector.fit_transform(X_train_tfidf, y_train)
X_va_sel = selector.transform(X_val_tfidf)
X_te_sel = selector.transform(X_test_tfidf)

t0 = time.time()
gb_model.fit(X_tr_sel, y_train)
train_time = time.time() - t0

val_pred = gb_model.predict(X_va_sel)
val_acc  = accuracy_score(y_val, val_pred)
val_f1   = f1_score(y_val, val_pred)
print(f"  Val Accuracy: {val_acc:.4f}  |  F1: {val_f1:.4f}  |  Время: {train_time:.1f}s")

joblib.dump(gb_model, "models/gb_model.pkl")
joblib.dump(selector, "models/gb_selector.pkl")
results["GradientBoosting"] = {"val_acc": val_acc, "val_f1": val_f1, "train_time": train_time}

# ─────────────────────────────────────────────────────────────
# 3. RuBERT Fine-tuning
# ─────────────────────────────────────────────────────────────
print("\n[3/5] RuBERT Fine-tuning...")

MODEL_NAME = "blanchefort/rubert-base-cased-sentiment"
# Используем предобученную для русской тональности — это даёт быстрый старт
# и позволяет быстрее достичь 80-85%
print(f"  → Загрузка токенизатора и модели: {MODEL_NAME}")
print(f"    (первый запуск скачивает ~700MB, подождите...)")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    bert_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        hidden_dropout_prob=0.2,        # dropout — антиоверфит
        attention_probs_dropout_prob=0.2,
        ignore_mismatched_sizes=True
    )
    print(f"  ✓ Модель загружена ({sum(p.numel() for p in bert_model.parameters())/1e6:.0f}M параметров)")
except Exception as e:
    print(f"  ⚠ Ошибка загрузки {MODEL_NAME}: {e}")
    print(f"  → Fallback на DeepPavlov/rubert-base-cased")
    MODEL_NAME = "DeepPavlov/rubert-base-cased"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    bert_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2,
        hidden_dropout_prob=0.2,
        attention_probs_dropout_prob=0.2,
    )

bert_model = bert_model.to(device)

# ── Dataset class ─────────────────────────────────────────────
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }

# Датасеты используем лемматизированные тексты для BERT
X_train_raw = train_df["text_lemma"].fillna("").tolist()
X_val_raw   = val_df["text_lemma"].fillna("").tolist()

MAX_LEN  = 128
BATCH    = 32   # RTX 5060 Ti 16GB справится
EPOCHS   = 10   # с early stopping реально будет 3-6 эпох
LR       = 2e-5
WARMUP   = 0.1
PATIENCE = 3    # early stopping

train_dataset = SentimentDataset(X_train_raw, y_train, tokenizer, MAX_LEN)
val_dataset   = SentimentDataset(X_val_raw,   y_val,   tokenizer, MAX_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH, shuffle=True,  num_workers=0, pin_memory=False)  # Windows: num_workers=0
val_loader   = DataLoader(val_dataset,   batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=False)  # Windows: num_workers=0

total_steps  = len(train_loader) * EPOCHS
warmup_steps = int(total_steps * WARMUP)

optimizer = AdamW(
    bert_model.parameters(),
    lr=LR,
    weight_decay=0.01,      # L2-регуляризация — антиоверфит
    eps=1e-8,
)
scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
scaler    = GradScaler()    # AMP для RTX

print(f"\n  Гиперпараметры:")
print(f"    Batch size:   {BATCH}")
print(f"    Max epochs:   {EPOCHS} (с early stopping)")
print(f"    Learning rate: {LR}")
print(f"    Weight decay:  0.01 (антиоверфит)")
print(f"    Dropout:       0.2  (антиоверфит)")
print(f"    Patience:      {PATIENCE} эпохи")
print(f"    Warmup steps:  {warmup_steps}")
print(f"    Total steps:   {total_steps}")

# ── Цикл обучения ────────────────────────────────────────────
print(f"\n[4/5] Запуск обучения RuBERT...")
print("-" * 60)

best_val_acc = 0.0
best_val_f1  = 0.0
no_improve   = 0
history      = []

for epoch in range(1, EPOCHS + 1):
    print(f"\n  Эпоха {epoch}/{EPOCHS}")

    # ── Train ──
    bert_model.train()
    total_loss = 0
    correct    = 0
    total      = 0
    t0 = time.time()

    pbar = tqdm(train_loader, desc=f"    Train", ncols=80, leave=False)
    for step, batch in enumerate(pbar):
        input_ids  = batch["input_ids"].to(device)
        attn_mask  = batch["attention_mask"].to(device)
        labels_b   = batch["label"].to(device)

        optimizer.zero_grad()
        with autocast():
            outputs = bert_model(input_ids=input_ids, attention_mask=attn_mask, labels=labels_b)
            loss    = outputs.loss
            logits  = outputs.logits

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(bert_model.parameters(), max_norm=1.0)  # grad clipping
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        preds       = logits.argmax(dim=-1)
        correct    += (preds == labels_b).sum().item()
        total      += len(labels_b)

        if step % 50 == 0:
            pbar.set_postfix(loss=f"{total_loss/(step+1):.4f}", acc=f"{correct/total:.4f}")

    train_loss = total_loss / len(train_loader)
    train_acc  = correct / total
    train_time_ep = time.time() - t0

    # ── Val ──
    bert_model.eval()
    val_preds_all = []
    val_loss_total = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"    Val  ", ncols=80, leave=False):
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            labels_b  = batch["label"].to(device)

            with autocast():
                outputs = bert_model(input_ids=input_ids, attention_mask=attn_mask, labels=labels_b)

            val_loss_total += outputs.loss.item()
            preds = outputs.logits.argmax(dim=-1)
            val_preds_all.extend(preds.cpu().numpy())

    val_acc_ep = accuracy_score(y_val, val_preds_all)
    val_f1_ep  = f1_score(y_val, val_preds_all)
    val_loss   = val_loss_total / len(val_loader)

    # Логируем
    print(f"    Train Loss: {train_loss:.4f}  |  Train Acc: {train_acc:.4f}")
    print(f"    Val   Loss: {val_loss:.4f}  |  Val   Acc: {val_acc_ep:.4f}  |  F1: {val_f1_ep:.4f}  |  {train_time_ep:.0f}s")

    overfit = train_acc - val_acc_ep
    if overfit > 0.1:
        print(f"    ⚠ Признаки оверфита: gap = {overfit:.4f}")
    else:
        print(f"    ✓ Оверфит под контролем: gap = {overfit:.4f}")

    history.append({
        "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
        "val_loss": val_loss, "val_acc": val_acc_ep, "val_f1": val_f1_ep
    })

    # ── Early stopping ──────────────────────────────────────
    if val_acc_ep > best_val_acc:
        best_val_acc = val_acc_ep
        best_val_f1  = val_f1_ep
        no_improve   = 0
        bert_model.save_pretrained("models/bert_best")
        tokenizer.save_pretrained("models/bert_best")
        print(f"    ✓ Лучшая модель сохранена! Acc={best_val_acc:.4f}")
    else:
        no_improve += 1
        print(f"    → Нет улучшения {no_improve}/{PATIENCE}")
        if no_improve >= PATIENCE:
            print(f"\n  ⏹ Early stopping! Лучшая Val Acc: {best_val_acc:.4f}")
            break

results["RuBERT"] = {"val_acc": best_val_acc, "val_f1": best_val_f1,
                     "epochs_done": epoch}

# Сохраняем историю
with open("results/bert_history.json", "w", encoding="utf-8") as f:
    json.dump(history, f, ensure_ascii=False, indent=2)

# ─────────────────────────────────────────────────────────────
# 5. Итоговая таблица
# ─────────────────────────────────────────────────────────────
print("\n[5/5] Итоги обучения:")
print("=" * 60)
print(f"  {'Модель':<25} {'Val Acc':>10} {'Val F1':>10}")
print("-" * 50)
for name, res in results.items():
    mark = " 🏆" if res["val_acc"] == max(r["val_acc"] for r in results.values()) else ""
    print(f"  {name:<25} {res['val_acc']:>10.4f} {res['val_f1']:>10.4f}{mark}")
print("=" * 60)

# Проверяем цель 80-85%
best_model = max(results, key=lambda k: results[k]["val_acc"])
best_acc   = results[best_model]["val_acc"]
if best_acc >= 0.80:
    print(f"\n  ✅ Цель достигнута! Лучшая модель: {best_model} ({best_acc:.1%})")
else:
    print(f"\n  ⚠ Цель 80% не достигнута. Лучшее: {best_acc:.1%}")

with open("results/all_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 60)
print("  ГОТОВО! Следующий шаг: python 4_evaluate.py")
print("=" * 60)
