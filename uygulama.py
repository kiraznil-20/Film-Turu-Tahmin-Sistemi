from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "film_turu_modeli.joblib"

st.set_page_config(page_title="Film Türü Tahmini", page_icon="🎬")
st.title("🎬 Film Açıklamalarından Film Türü Tahmini")
st.write("Film açıklamasını İngilizce girin. Model, açıklamanın en olası türünü tahmin eder.")

if not MODEL_PATH.exists():
    st.warning("Model henüz eğitilmemiş. Önce terminalde `python model_egit.py` komutunu çalıştırın.")
    st.stop()

model = joblib.load(MODEL_PATH)
description = st.text_area(
    "Film açıklaması",
    placeholder="Örnek: A detective investigates a mysterious crime in a small town..."
)

if st.button("Film Türünü Tahmin Et"):
    if not description.strip():
        st.error("Lütfen bir film açıklaması girin.")
    else:
        prediction = model.predict([description])[0]
        st.success(f"Tahmin edilen film türü: **{prediction}**")
        st.caption("Not: Bu eğitim projesindeki veri seti küçük ve örnek amaçlıdır; sonuç kesin sınıflandırma değildir.")
