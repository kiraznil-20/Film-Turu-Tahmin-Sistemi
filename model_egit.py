"""
Film Açıklamalarından Film Türü Tahmini
Bu dosya, CSV veri setiyle TF-IDF + LinearSVC modeli eğitir.
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "film_aciklamalari.csv"
MODEL_PATH = ROOT / "film_turu_modeli.joblib"

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["description", "genre"])
X_train, X_test, y_train, y_test = train_test_split(
    df["description"], df["genre"], test_size=0.25,
    random_state=42, stratify=df["genre"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True, stop_words="english",
        ngram_range=(1, 2), max_features=12000
    )),
    ("classifier", LinearSVC(class_weight="balanced", random_state=42))
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print(f"Toplam film açıklaması: {len(df)}")
print(f"Eğitim örneği: {len(X_train)} | Test örneği: {len(X_test)}")
print(f"Doğruluk (Accuracy): %{accuracy_score(y_test, predictions)*100:.2f}")
print("\nSınıflandırma raporu:")
print(classification_report(y_test, predictions, zero_division=0))

joblib.dump(model, MODEL_PATH)
print(f"\nModel kaydedildi: {MODEL_PATH}")

# Karışıklık matrisi
labels = sorted(df["genre"].unique())
cm = confusion_matrix(y_test, predictions, labels=labels)
plt.figure(figsize=(9, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title("Film Türü Tahmini - Karışıklık Matrisi")
plt.xlabel("Tahmin edilen tür")
plt.ylabel("Gerçek tür")
plt.tight_layout()
plt.savefig(ROOT / "karisiklik_matrisi.png", dpi=150)
plt.show()

def film_turu_tahmin_et(aciklama):
    """Verilen film açıklamasının türünü tahmin eder."""
    return model.predict([aciklama])[0]

if __name__ == "__main__":
    print("\nÖrnek tahmin:")
    sample = "A detective investigates a mysterious murder in an abandoned hotel."
    print("Açıklama:", sample)
    print("Tahmin:", film_turu_tahmin_et(sample))
