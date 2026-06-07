"""
=============================================================
  ШАГ 6: Парсер Яндекс.Карт + Анализ тональности отзывов
  Интерфейс: Streamlit

  Запуск: streamlit run 6_parser_analyzer.py
  Браузер откроется автоматически на http://localhost:8501
=============================================================
"""

import os
import re
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import joblib
import torch
import torch.nn.functional as F
import nltk
import pymorphy3 as pymorphy2
import matplotlib.pyplot as plt
import numpy as np
from nltk.corpus import stopwords
from transformers import AutoTokenizer, AutoModelForSequenceClassification

for res in ["stopwords", "punkt"]:
    try:
        nltk.data.find(f"corpora/{res}" if res == "stopwords" else f"tokenizers/{res}")
    except LookupError:
        nltk.download(res, quiet=True)

STOP_WORDS  = set(stopwords.words("russian"))
EXTRA_STOPS = {
    "это","так","вот","быть","весь","свой","который","мочь",
    "человек","год","время","день","рука","говорить","знать",
    "стать","видеть","же","ещё","уже","сказать","тоже",
    "её","ему","они","мы","вы","он","она","то",
}
ALL_STOPS = STOP_WORDS | EXTRA_STOPS

@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    morph  = pymorphy2.MorphAnalyzer()
    result = {"device": device, "morph": morph, "ml": False, "bert": False}
    try:
        result["tfidf"]    = joblib.load("models/tfidf.pkl")
        result["lr"]       = joblib.load("models/lr_model.pkl")
        result["svm"]      = joblib.load("models/svm_model.pkl")
        result["gb"]       = joblib.load("models/gb_model.pkl")
        result["selector"] = joblib.load("models/gb_selector.pkl")
        if not hasattr(result["lr"], "multi_class"):
            result["lr"].multi_class = "deprecated"
        result["ml"] = True
    except Exception as e:
        result["ml_error"] = str(e)
    bert_path = "models/bert_best"
    if os.path.exists(bert_path):
        try:
            result["tokenizer"]  = AutoTokenizer.from_pretrained(bert_path)
            result["bert_model"] = AutoModelForSequenceClassification.from_pretrained(
                bert_path).to(device)
            result["bert_model"].eval()
            result["bert"] = True
        except Exception as e:
            result["bert_error"] = str(e)
    return result


def preprocess(text, morph):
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


def analyze_one(text, m):
    processed = preprocess(text, m["morph"])
    votes, report = [], {}
    if m["ml"]:
        vec = m["tfidf"].transform([processed])
        lr_pred  = m["lr"].predict(vec)[0]
        lr_proba = m["lr"].predict_proba(vec)[0][lr_pred]
        report["LR"]  = (lr_pred, float(lr_proba))
        votes.append(lr_pred)
        svm_pred = m["svm"].predict(vec)[0]
        svm_df   = m["svm"].decision_function(vec)[0]
        svm_conf = abs(svm_df) / (abs(svm_df) + 1)
        report["SVM"] = (svm_pred, float(svm_conf))
        votes.append(svm_pred)
        vec_sel  = m["selector"].transform(vec)
        gb_pred  = m["gb"].predict(vec_sel)[0]
        gb_proba = m["gb"].predict_proba(vec_sel)[0][gb_pred]
        report["GB"]  = (gb_pred, float(gb_proba))
        votes.append(gb_pred)
    if m["bert"]:
        enc = m["tokenizer"](
            processed, max_length=128, padding="max_length",
            truncation=True, return_tensors="pt"
        )
        with torch.no_grad():
            out = m["bert_model"](
                input_ids=enc["input_ids"].to(m["device"]),
                attention_mask=enc["attention_mask"].to(m["device"])
            )
        probs     = F.softmax(out.logits, dim=-1)[0]
        bert_pred = probs.argmax().item()
        bert_conf = probs[bert_pred].item()
        report["BERT"] = (bert_pred, float(bert_conf))
        votes.append(bert_pred)
    final     = 1 if votes and sum(votes) > len(votes) / 2 else 0
    agreement = sum(1 for v in votes if v == final) / len(votes) if votes else 0
    return {"models": report, "final": final, "agreement": agreement}


def parse_yandex_maps(url, max_reviews, progress_bar):
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.common.by import By
    from webdriver_manager.chrome import ChromeDriverManager

    result = {"company": "Неизвестно", "rating": None, "reviews": [], "error": None}
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--window-size=1920,1080")
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    driver = None
    try:
        progress_bar.progress(10, "Запуск браузера...")
        try:
            service = Service(ChromeDriverManager().install())
            driver  = webdriver.Chrome(service=service, options=options)
        except Exception:
            driver = webdriver.Chrome(options=options)

        progress_bar.progress(20, "Загрузка страницы...")
        driver.get(url)
        time.sleep(4)

        for sel in ["h1.orgpage-header-view__name","h1[class*='title']","[class*='org-title']","h1"]:
            try:
                result["company"] = driver.find_element(By.CSS_SELECTOR, sel).text.strip()
                if result["company"]: break
            except: pass
        if not result["company"] or result["company"] == "Неизвестно":
            title = driver.title
            if "—" in title:
                result["company"] = title.split("—")[0].strip()

        for sel in ["[class*='rating-value']","[class*='business-rating-badge'] [class*='value']"]:
            try:
                rt = driver.find_element(By.CSS_SELECTOR, sel).text.strip()
                result["rating"] = float(rt.replace(",","."))
                break
            except: pass

        try:
            tab = driver.find_element(By.XPATH,
                "//a[contains(@href,'reviews')] | //button[contains(text(),'Отзыв')]")
            tab.click()
            time.sleep(2)
        except: pass

        progress_bar.progress(40, "Сбор отзывов...")
        reviews_set, scroll_count = set(), 0
        while len(reviews_set) < max_reviews and scroll_count < 20:
            for sel in [
                "[class*='business-review-view__body-text']",
                "[class*='review-text']",
                "[itemprop='description']",
                "[class*='comment__text']",
            ]:
                for el in driver.find_elements(By.CSS_SELECTOR, sel):
                    txt = el.text.strip()
                    if txt and len(txt) > 15:
                        reviews_set.add(txt)
            if len(reviews_set) >= max_reviews: break
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            try:
                panel = driver.find_element(By.CSS_SELECTOR, "[class*='scroll__container']")
                driver.execute_script("arguments[0].scrollTop = arguments[0].scrollHeight;", panel)
            except: pass
            time.sleep(1.5)
            scroll_count += 1
            progress_bar.progress(min(40 + scroll_count*2, 70), f"Собрано: {len(reviews_set)}...")
        result["reviews"] = list(reviews_set)[:max_reviews]
    except Exception as e:
        result["error"] = str(e)
    finally:
        if driver: driver.quit()
    return result


MODEL_NAMES = {"LR":"Logistic Regression","SVM":"LinearSVC","GB":"Gradient Boosting","BERT":"RuBERT"}
MODEL_DESC  = {
    "LR":   "Смотрит на частоту эмоционально окрашенных слов. Быстрая и прозрачная.",
    "SVM":  "Ищет чёткую границу между позитивом и негативом. Надёжна на коротких текстах.",
    "GB":   "Ансамбль деревьев решений. Хорош на структурированных паттернах.",
    "BERT": "Понимает контекст целиком. Лучше справляется со сложными случаями.",
}

def verdict_text(pos_pct):
    if pos_pct >= 80: return "🟢 Компания работает хорошо. Используйте позитивные отзывы в маркетинге."
    elif pos_pct >= 60: return "🟡 В целом позитивно, есть точки роста. Отработайте негатив."
    elif pos_pct >= 40: return "🟠 Смешанная картина. Нужна активная работа с репутацией."
    else: return "🔴 Критическая ситуация. Требуется антикризисный PR."


st.set_page_config(page_title="Анализатор тональности", page_icon="🎯", layout="wide")
st.title("🎯 Анализатор тональности отзывов с Яндекс.Карт")
st.markdown("**Инструмент digital-агентства:** репутационный мониторинг компаний")
st.markdown("---")

with st.spinner("Загрузка моделей..."):
    m = load_models()

c1, c2, c3 = st.columns(3)
c1.metric("ML-модели", "✅ Загружены" if m["ml"] else "❌ Ошибка")
c2.metric("RuBERT", "✅ Загружен" if m["bert"] else "❌ Ошибка")
c3.metric("Устройство", "🖥 GPU" if m["device"].type == "cuda" else "💻 CPU")

st.markdown("---")
st.subheader("🔗 Введите ссылку на организацию")
url = st.text_input("Ссылка с Яндекс.Карт",
    placeholder="https://yandex.ru/maps/org/название/123456789/")
max_reviews = st.slider("Количество отзывов", 5, 50, 20, 5)
run_btn = st.button("🔍 Анализировать", type="primary", use_container_width=True)

if run_btn:
    if not url.strip():
        st.error("Введите ссылку!")
    elif "yandex" not in url and "2gis" not in url:
        st.error("Ссылка должна быть с Яндекс.Карт")
    else:
        progress = st.progress(0, "Начинаем...")
        with st.spinner("Парсинг отзывов..."):
            data = parse_yandex_maps(url, max_reviews, progress)

        reviews = data["reviews"]
        company = data["company"]
        rating  = data["rating"]

        if not reviews:
            st.error(f"Отзывы не найдены. {data.get('error','')}\n\nПопробуйте скопировать ссылку прямо из адресной строки браузера.")
        else:
            progress.progress(75, f"Анализ {len(reviews)} отзывов...")
            model_stats = {k: {"pos":0,"neg":0,"conf":0.0}
                           for k in (["LR","SVM","GB"] if m["ml"] else [])+(["BERT"] if m["bert"] else [])}
            for rev in reviews:
                res = analyze_one(rev, m)
                for k,(pred,conf) in res["models"].items():
                    model_stats[k]["pos" if pred==1 else "neg"] += 1
                    model_stats[k]["conf"] += conf
            progress.progress(100, "Готово!")
            time.sleep(0.3)
            progress.empty()

            model_results = {}
            for k,s in model_stats.items():
                total = s["pos"]+s["neg"]
                model_results[k] = {
                    "pos": s["pos"], "neg": s["neg"],
                    "pos_pct":  s["pos"]/total*100 if total else 0,
                    "avg_conf": s["conf"]/total if total else 0,
                }

            st.markdown("---")
            st.subheader(f"📋 Результаты: {company}")
            c1,c2,c3 = st.columns(3)
            c1.metric("Компания", company)
            c2.metric("Рейтинг", f"{rating:.1f} ⭐" if rating else "н/д")
            c3.metric("Отзывов", len(reviews))

            st.markdown("---")
            st.subheader("🤖 Вердикты каждой модели")
            cols = st.columns(2)
            for i,(k,mr) in enumerate(model_results.items()):
                with cols[i%2]:
                    st.markdown(f"### {MODEL_NAMES[k]}")
                    st.caption(MODEL_DESC[k])
                    st.progress(int(mr["pos_pct"])/100,
                        text=f"Позитив: {mr['pos_pct']:.0f}%  |  Уверенность: {mr['avg_conf']*100:.0f}%")
                    st.markdown(f"**Позитивных:** {mr['pos']} | **Негативных:** {mr['neg']}")
                    v = verdict_text(mr["pos_pct"])
                    if "🟢" in v: st.success(v)
                    elif "🟡" in v: st.warning(v)
                    else: st.error(v)

            st.markdown("---")
            st.subheader("📊 Сравнительный анализ")
            all_pos   = [mr["pos_pct"] for mr in model_results.values()]
            consensus = np.mean(all_pos)
            spread    = max(all_pos) - min(all_pos)

            col_a, col_b = st.columns([1,1])
            with col_a:
                fig, axes = plt.subplots(1,2,figsize=(10,4))
                fig.suptitle(f"Анализ: {company}", fontsize=11)
                keys   = list(model_results.keys())
                labels = [MODEL_NAMES[k] for k in keys]
                pos_vals = [model_results[k]["pos_pct"] for k in keys]
                colors   = ["#4CAF50" if p>=60 else "#FF9800" if p>=40 else "#F44336" for p in pos_vals]
                ax = axes[0]
                bars = ax.bar(labels, pos_vals, color=colors, width=0.5, edgecolor="white")
                ax.axhline(50, color="gray", linestyle="--", alpha=0.4)
                ax.set_ylim(0,110); ax.set_title("% позитива")
                ax.tick_params(axis="x", rotation=20)
                for bar,val in zip(bars,pos_vals):
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                            f"{val:.0f}%", ha="center", fontsize=10, fontweight="bold")
                ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
                best_k = "BERT" if "BERT" in model_results else keys[0]
                axes[1].pie(
                    [model_results[best_k]["pos"], model_results[best_k]["neg"]],
                    labels=["Позитив","Негатив"], colors=["#4CAF50","#F44336"],
                    autopct="%1.0f%%", startangle=90,
                    wedgeprops={"edgecolor":"white","linewidth":2}
                )
                axes[1].set_title(f"Итог ({MODEL_NAMES[best_k]})")
                plt.tight_layout()
                st.pyplot(fig); plt.close()

            with col_b:
                st.markdown("#### Итоговый вердикт")
                st.metric("Консенсус", f"{consensus:.0f}% позитива")
                if spread < 10: st.success("✅ Модели единодушны — результат надёжный")
                elif spread < 20: st.warning(f"🟡 Небольшие расхождения ({spread:.0f}%)")
                else: st.error(f"⚠️ Модели расходятся ({spread:.0f}%) — возможен сарказм")
                st.markdown("---")
                v = verdict_text(consensus)
                if "🟢" in v: st.success(v)
                elif "🟡" in v: st.warning(v)
                else: st.error(v)
                st.markdown("**По моделям:**")
                for k,mr in model_results.items():
                    st.markdown(f"- **{MODEL_NAMES[k]}:** {mr['pos_pct']:.0f}% позитива, уверенность {mr['avg_conf']*100:.0f}%")

            with st.expander("📝 Показать отзывы"):
                for i,rev in enumerate(reviews[:10],1):
                    res = analyze_one(rev,m)
                    lbl = "✅" if res["final"]==1 else "❌"
                    st.markdown(f"**{i}.** {lbl} {rev[:200]}")
                if len(reviews)>10:
                    st.caption(f"... и ещё {len(reviews)-10} отзывов")

st.markdown("---")
st.caption("Анализатор тональности | Digital-агентство | RuBERT + TF-IDF")
