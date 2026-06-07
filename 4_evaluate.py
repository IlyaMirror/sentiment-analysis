"""
=============================================================
  ШАГ 4: Финальная оценка моделей на тестовой выборке
  - Accuracy, F1, ROC-AUC, PR-кривые
  - Матрицы ошибок
  - Сравнительные графики
  - Анализ ошибочных предсказаний
=============================================================
Запуск: python 4_evaluate.py
"""

import os
import sys
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 60)
print("  ФИНАЛЬНАЯ ОЦЕНКА МОДЕЛЕЙ")
print("=" * 60)

# ── Зависимости ──────────────────────────────────────────────
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)
import joblib
import torch
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast
from transformers import AutoTokenizer, AutoModelForSequenceClassification

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n  Устройство: {device}")

# ── Загрузка данных ──────────────────────────────────────────
print("\n[1/4] Загрузка тестовых данных...")
test_df  = pd.read_csv("data/test.csv")
train_df = pd.read_csv("data/train.csv")

X_test  = test_df["text_lemma"].fillna("").tolist()
y_test  = test_df["label_id"].tolist()
X_train = train_df["text_lemma"].fillna("").tolist()
y_train = train_df["label_id"].tolist()

print(f"  ✓ Test size: {len(test_df):,}")

# ── TF-IDF transform ─────────────────────────────────────────
tfidf    = joblib.load("models/tfidf.pkl")
selector = joblib.load("models/gb_selector.pkl")
X_test_tfidf = tfidf.transform(X_test)
X_te_sel     = selector.transform(X_test_tfidf)

# ── BERT Dataset ─────────────────────────────────────────────
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx], max_length=self.max_len,
            padding="max_length", truncation=True, return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }

# ── Функции предсказания ─────────────────────────────────────
def predict_sklearn(model, X):
    return model.predict(X), None  # preds, proba

def predict_sklearn_proba(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        df = model.decision_function(X)
        # Нормализуем в [0,1]
        proba = (df - df.min()) / (df.max() - df.min() + 1e-9)
    else:
        proba = None
    return proba

def predict_bert(model, tokenizer, texts, labels):
    dataset = SentimentDataset(texts, labels, tokenizer)
    loader  = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=False)  # Windows
    preds_all = []
    proba_all = []
    model.eval()
    import torch.nn.functional as F
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            with autocast():
                outputs = model(input_ids=input_ids, attention_mask=attn_mask)
            logits = outputs.logits
            proba  = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            preds  = logits.argmax(dim=-1).cpu().numpy()
            preds_all.extend(preds)
            proba_all.extend(proba)
    return np.array(preds_all), np.array(proba_all)

# ── Загрузка моделей и предсказания ─────────────────────────
print("\n[2/4] Предсказания всех моделей...")
all_results = {}

# Logistic Regression
print("  → Logistic Regression...")
lr_model  = joblib.load("models/lr_model.pkl")
lr_preds  = lr_model.predict(X_test_tfidf)
lr_proba  = predict_sklearn_proba(lr_model, X_test_tfidf)
all_results["LogisticRegression"] = {"preds": lr_preds, "proba": lr_proba}

# SVM
print("  → LinearSVC...")
svm_model = joblib.load("models/svm_model.pkl")
svm_preds = svm_model.predict(X_test_tfidf)
svm_proba = predict_sklearn_proba(svm_model, X_test_tfidf)
all_results["LinearSVC"] = {"preds": svm_preds, "proba": svm_proba}

# GradientBoosting
print("  → Gradient Boosting...")
gb_model  = joblib.load("models/gb_model.pkl")
gb_preds  = gb_model.predict(X_te_sel)
gb_proba  = gb_model.predict_proba(X_te_sel)[:, 1]
all_results["GradientBoosting"] = {"preds": gb_preds, "proba": gb_proba}

# RuBERT
print("  → RuBERT (идёт inference на GPU)...")
if os.path.exists("models/bert_best"):
    tokenizer  = AutoTokenizer.from_pretrained("models/bert_best")
    bert_model = AutoModelForSequenceClassification.from_pretrained("models/bert_best").to(device)
    bert_preds, bert_proba = predict_bert(bert_model, tokenizer, X_test, y_test)
    all_results["RuBERT"] = {"preds": bert_preds, "proba": bert_proba}
    print(f"  ✓ RuBERT inference завершён")
else:
    print("  ⚠ Модель RuBERT не найдена, пропускаем")

# ── Метрики ──────────────────────────────────────────────────
print("\n[3/4] Вычисление метрик...")
print("=" * 60)

label_names = ["negative", "positive"]
metrics_table = []

for model_name, res in all_results.items():
    preds = res["preds"]
    proba = res["proba"]

    acc    = accuracy_score(y_test, preds)
    f1     = f1_score(y_test, preds)
    auc    = roc_auc_score(y_test, proba) if proba is not None else None
    ap     = average_precision_score(y_test, proba) if proba is not None else None

    print(f"\n  ── {model_name} ──")
    print(f"  Accuracy:  {acc:.4f}  ({acc:.1%})")
    print(f"  F1-score:  {f1:.4f}")
    print(f"  ROC-AUC:   {auc:.4f}" if auc else "  ROC-AUC:   N/A")
    print(f"  Avg Prec:  {ap:.4f}"  if ap  else "  Avg Prec:  N/A")
    print()
    print(classification_report(y_test, preds, target_names=label_names))

    metrics_table.append({
        "Model": model_name,
        "Accuracy": acc,
        "F1": f1,
        "ROC-AUC": auc if auc else 0,
        "Avg Precision": ap if ap else 0,
    })

    res["acc"] = acc
    res["f1"]  = f1
    res["auc"] = auc

# ── Сохраняем метрики ────────────────────────────────────────
metrics_df = pd.DataFrame(metrics_table).sort_values("Accuracy", ascending=False)
metrics_df.to_csv("results/test_metrics.csv", index=False)

print("\n  ИТОГОВАЯ ТАБЛИЦА:")
print("  " + metrics_df.to_string(index=False))

# ── Графики ──────────────────────────────────────────────────
print("\n[4/4] Построение графиков...")
os.makedirs("results/plots", exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Сравнительный анализ методов классификации тональности\n(Russian Sentiment Dataset)", fontsize=14)

# 1. Сравнение Accuracy / F1
ax = axes[0, 0]
x  = np.arange(len(metrics_table))
w  = 0.35
names_short = [m["Model"].replace("LogisticRegression", "LR").replace("GradientBoosting", "GB") for m in metrics_table]
ax.bar(x - w/2, [m["Accuracy"] for m in metrics_table], w, label="Accuracy", color="#2196F3")
ax.bar(x + w/2, [m["F1"]       for m in metrics_table], w, label="F1-score", color="#4CAF50")
ax.axhline(0.80, color="red", linestyle="--", alpha=0.7, label="Цель 80%")
ax.set_xticks(x); ax.set_xticklabels(names_short, rotation=15)
ax.set_ylim(0, 1.05)
ax.set_title("Accuracy и F1 на тестовой выборке")
ax.legend(); ax.grid(axis="y", alpha=0.3)
for i, m in enumerate(metrics_table):
    ax.text(i - w/2, m["Accuracy"] + 0.01, f"{m['Accuracy']:.2%}", ha="center", fontsize=8)

# 2. ROC-кривые
ax = axes[0, 1]
colors = ["#F44336", "#2196F3", "#FF9800", "#9C27B0"]
for i, (model_name, res) in enumerate(all_results.items()):
    if res.get("proba") is not None:
        fpr, tpr, _ = roc_curve(y_test, res["proba"])
        auc = roc_auc_score(y_test, res["proba"])
        short = model_name.replace("LogisticRegression", "LR").replace("GradientBoosting", "GB")
        ax.plot(fpr, tpr, color=colors[i % len(colors)], label=f"{short} (AUC={auc:.3f})")
ax.plot([0,1], [0,1], "k--", alpha=0.4)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC-кривые")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# 3. Матрица ошибок — лучшая модель
best_name = max(all_results, key=lambda k: all_results[k]["acc"])
ax = axes[1, 0]
cm = confusion_matrix(y_test, all_results[best_name]["preds"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_names, yticklabels=label_names, ax=ax)
ax.set_title(f"Матрица ошибок — {best_name}")
ax.set_xlabel("Предсказано"); ax.set_ylabel("Истина")

# 4. История обучения RuBERT
ax = axes[1, 1]
if os.path.exists("results/bert_history.json"):
    with open("results/bert_history.json") as f:
        hist = json.load(f)
    epochs    = [h["epoch"] for h in hist]
    train_acc = [h["train_acc"] for h in hist]
    val_acc   = [h["val_acc"]   for h in hist]
    ax.plot(epochs, train_acc, "b-o", label="Train Acc", markersize=5)
    ax.plot(epochs, val_acc,   "r-o", label="Val Acc",   markersize=5)
    ax.axhline(0.80, color="gray", linestyle="--", alpha=0.5, label="Цель 80%")
    ax.fill_between(epochs,
                    [t - v for t, v in zip(train_acc, val_acc)],
                    alpha=0.1, color="orange", label="Gap (оверфит)")
    ax.set_xlabel("Эпоха"); ax.set_ylabel("Accuracy")
    ax.set_title("Кривые обучения RuBERT")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
else:
    ax.text(0.5, 0.5, "История обучения\nне найдена",
            ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Кривые обучения RuBERT")

plt.tight_layout()
plt.savefig("results/plots/comparison.png", dpi=150, bbox_inches="tight")
print("  ✓ График сохранён: results/plots/comparison.png")
plt.close()

# ── Анализ ошибок ────────────────────────────────────────────
print("\n  Анализ типичных ошибок лучшей модели...")
best_preds = all_results[best_name]["preds"]
test_df_copy = test_df.copy()
test_df_copy["predicted"] = best_preds
test_df_copy["correct"]   = (np.array(best_preds) == np.array(y_test))

errors = test_df_copy[~test_df_copy["correct"]]
print(f"  Ошибок: {len(errors)} из {len(test_df_copy)} ({len(errors)/len(test_df_copy):.1%})")
print("\n  Примеры ошибочных предсказаний:")
id_to_label = {1: "positive", 0: "negative"}
for _, row in errors.sample(min(5, len(errors)), random_state=42).iterrows():
    true_l = id_to_label[int(row["label_id"])]
    pred_l = id_to_label[int(row["predicted"])]
    print(f"\n    Текст: {str(row.get('text', row.get('text_lemma', '')))[:120]}")
    print(f"    Истина: {true_l}  →  Предсказано: {pred_l}  ✗")

errors.to_csv("results/error_analysis.csv", index=False)

print("\n" + "=" * 60)
print(f"  ЛУЧШАЯ МОДЕЛЬ: {best_name}")
print(f"  Точность на тесте: {all_results[best_name]['acc']:.1%}")
print(f"\n  Все файлы сохранены в папку results/")
print("  Следующий шаг: python 5_predict.py")
print("=" * 60)
