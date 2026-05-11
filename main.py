from pathlib import Path
import re
import json
import random
import warnings
import os
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pypdf import PdfReader

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ============================================================
# 1. Globale Konfiguration
# ============================================================

SEED = 42

RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

DATASET_PATH = PROCESSED_DATA_DIR / "dataset.csv"
MODEL_PATH = MODEL_DIR / "topic_classifier.keras"
LABEL_MAPPING_PATH = MODEL_DIR / "label_mapping.json"
CLASSIFICATION_REPORT_PATH = REPORT_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = REPORT_DIR / "confusion_matrix.png"

CHUNK_SIZE_WORDS = 350
CHUNK_OVERLAP_WORDS = 60

MAX_TOKENS = 20000
BATCH_SIZE = 16
EPOCHS = 30
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def create_directories() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Datenextraktion
# ============================================================

def extract_text_from_pdf(pdf_path: Path) -> str:
    try:
        reader = PdfReader(str(pdf_path))
        pages_text = []

        for page in reader.pages:
            text = page.extract_text() or ""
            text = text.strip()

            if text:
                pages_text.append(text)

        return "\n".join(pages_text)

    except Exception as exc:
        warnings.warn(f"PDF konnte nicht gelesen werden: {pdf_path}. Fehler: {exc}")
        return ""


def extract_text_from_plain_file(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        warnings.warn(f"Datei konnte nicht gelesen werden: {file_path}. Fehler: {exc}")
        return ""


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")

    # Windows / Keras save hatasına sebep olan özel Unicode karakterleri temizle
    # Örn: ❼, özel oklar, matematik sembolleri, bozuk PDF karakterleri
    text = text.encode("cp1252", errors="ignore").decode("cp1252")

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = text.strip()
    return text


def chunk_text(
    text: str,
    chunk_size_words: int = CHUNK_SIZE_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS
) -> list[str]:

    words = text.split()

    if len(words) == 0:
        return []

    if len(words) <= chunk_size_words:
        return [" ".join(words)]

    chunks = []
    step = chunk_size_words - overlap_words

    for start in range(0, len(words), step):
        end = start + chunk_size_words
        chunk_words = words[start:end]

        if len(chunk_words) < 50:
            continue

        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

    return chunks


def build_dataset_from_raw_files(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    if not raw_data_dir.exists():
        raise FileNotFoundError(
            f"Rohdatenordner nicht gefunden: {raw_data_dir}. "
            f"Bitte erst data/raw/<label>/ anlegen."
        )

    rows = []
    supported_extensions = {".pdf", ".txt", ".md", ".html", ".htm"}

    label_dirs = sorted([p for p in raw_data_dir.iterdir() if p.is_dir()])

    if not label_dirs:
        raise ValueError(
            f"Keine Label-Ordner in {raw_data_dir} gefunden. "
            f"Beispiel: data/raw/v1/v1.pdf"
        )

    for label_dir in label_dirs:
        label = label_dir.name

        files = sorted([
            p for p in label_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in supported_extensions
        ])

        if not files:
            warnings.warn(f"Keine unterstützten Dateien gefunden für Label: {label}")
            continue

        for file_path in files:
            suffix = file_path.suffix.lower()

            if suffix == ".pdf":
                raw_text = extract_text_from_pdf(file_path)
            else:
                raw_text = extract_text_from_plain_file(file_path)

            cleaned = clean_text(raw_text)
            chunks = chunk_text(cleaned)

            for chunk_id, chunk in enumerate(chunks):
                rows.append({
                    "text": chunk,
                    "label": label,
                    "source_file": str(file_path),
                    "chunk_id": chunk_id
                })

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError("Datensatz ist leer. Prüfe, ob PDF-Dateien Text enthalten.")

    return df


def save_dataset(df: pd.DataFrame, dataset_path: Path = DATASET_PATH) -> None:
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dataset_path, index=False, encoding="utf-8")
    print(f"[OK] Dataset gespeichert: {dataset_path}")


# ============================================================
# 3. Datenanalyse
# ============================================================

def print_dataset_summary(df: pd.DataFrame) -> None:
    print("\n==============================")
    print("Datenbasis Uebersicht")
    print("==============================")
    print(f"Anzahl Samples: {len(df)}")
    print(f"Anzahl Klassen: {df['label'].nunique()}")
    print("\nSamples pro Klasse:")
    print(df["label"].value_counts())

    print("\nBeispiel:")
    example = df.sample(1, random_state=SEED).iloc[0]
    print(f"Label: {example['label']}")
    print(f"Source: {example['source_file']}")
    print(f"Textauszug: {example['text'][:500]}...")


# ============================================================
# 4. Train / Validation / Test Split
# ============================================================

def encode_labels(labels: pd.Series) -> tuple[np.ndarray, dict, dict]:
    unique_labels = sorted(labels.unique())
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    y_encoded = labels.map(label_to_id).to_numpy()

    return y_encoded, label_to_id, id_to_label


def split_dataset(df: pd.DataFrame):
    X = df["text"].astype(str).to_numpy()
    y_encoded, label_to_id, id_to_label = encode_labels(df["label"])

    num_classes = len(label_to_id)

    try:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y_encoded,
            test_size=TEST_SIZE,
            random_state=SEED,
            stratify=y_encoded
        )

        val_relative_size = VALIDATION_SIZE / (1.0 - TEST_SIZE)

        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=val_relative_size,
            random_state=SEED,
            stratify=y_train_val
        )

    except ValueError as exc:
        warnings.warn(
            f"Stratified Split nicht moeglich, vermutlich zu wenige Samples pro Klasse. "
            f"Es wird ohne stratify gesplittet. Originalfehler: {exc}"
        )

        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y_encoded,
            test_size=TEST_SIZE,
            random_state=SEED
        )

        val_relative_size = VALIDATION_SIZE / (1.0 - TEST_SIZE)

        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=val_relative_size,
            random_state=SEED
        )

    print("\n==============================")
    print("Train / Validation / Test Split")
    print("==============================")
    print(f"Train: {len(X_train)}")
    print(f"Validation: {len(X_val)}")
    print(f"Test: {len(X_test)}")
    print(f"Klassen: {num_classes}")
    print(f"Label Mapping: {label_to_id}")

    return X_train, X_val, X_test, y_train, y_val, y_test, label_to_id, id_to_label


# ============================================================
# 5. DLNN Baseline-Modell
# ============================================================

def build_text_vectorizer(X_train: np.ndarray) -> layers.TextVectorization:
    vectorizer = layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="tf_idf",
        standardize="lower_and_strip_punctuation"
    )

    text_ds = tf.data.Dataset.from_tensor_slices(X_train).batch(BATCH_SIZE)
    vectorizer.adapt(text_ds)

    return vectorizer


def build_dlnn_model(vectorizer: layers.TextVectorization, num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(), dtype=tf.string, name="text")

    x = vectorizer(inputs)

    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(0.001)
    )(x)

    x = layers.Dropout(0.30)(x)

    x = layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(0.001)
    )(x)

    x = layers.Dropout(0.20)(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="topic"
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="ki_tutor_topic_classifier")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
):
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=0
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=0
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=0
    )

    print("[OK] Modelltraining abgeschlossen.")
    print(f"Train Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")

    return history


# ============================================================
# 6. Evaluation
# ============================================================

def evaluate_model(
    model: keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    id_to_label: dict
) -> None:

    print("\n==============================")
    print("Evaluation auf Testdaten")
    print("==============================")

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    y_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_proba, axis=1)

    labels_sorted = sorted(id_to_label.keys())
    target_names = [id_to_label[i] for i in labels_sorted]

    report = classification_report(
        y_test,
        y_pred,
        labels=labels_sorted,
        target_names=target_names,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    CLASSIFICATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("KI-Tutor Topic Classifier - Classification Report\n")
        f.write("================================================\n\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_accuracy:.4f}\n\n")
        f.write(report)

    print(f"[OK] Classification Report gespeichert: {CLASSIFICATION_REPORT_PATH}")

    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

    fig, ax = plt.subplots(figsize=(10, 8))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=target_names
    )
    display.plot(ax=ax, xticks_rotation=45)
    plt.title("Confusion Matrix - KI-Tutor Themenklassifikation")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=200)
    plt.close()

    print(f"[OK] Confusion Matrix gespeichert: {CONFUSION_MATRIX_PATH}")


def save_label_mapping(label_to_id: dict, id_to_label: dict) -> None:
    mapping = {
        "label_to_id": label_to_id,
        "id_to_label": {str(k): v for k, v in id_to_label.items()}
    }

    with open(LABEL_MAPPING_PATH, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    print(f"[OK] Label Mapping gespeichert: {LABEL_MAPPING_PATH}")


# ============================================================
# 7. Inferenz
# ============================================================

def predict_topic(model: keras.Model, text: str, id_to_label: dict, top_k: int = 3):
    cleaned = clean_text(text)

    input_text = tf.constant([cleaned], dtype=tf.string)

    predictions = model.predict(
        input_text,
        verbose=0
    )[0]

    top_indices = predictions.argsort()[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append({
            "label": id_to_label[int(idx)],
            "probability": float(predictions[idx])
        })

    return results


def demo_predictions(model: keras.Model, id_to_label: dict) -> None:
    examples = [
        "Self-Attention berechnet Query, Key und Value und verwendet Positional Encoding.",
        "CRISP-DM beschreibt Business Understanding, Data Understanding, Data Preparation, Modeling und Evaluation.",
        "Convolutional Neural Networks verwenden Filter, Pooling und vollstaendig verbundene Layer.",
        "Large Language Models basieren auf Foundation Models, Prompting, RAG und Agenten.",
        "Ein neuronales Netz nutzt Gewichte, Bias, Aktivierungsfunktionen und Gradientenverfahren."
    ]

    print("\n==============================")
    print("Demo Predictions")
    print("==============================")

    for text in examples:
        print("\nInput:")
        print(text)

        predictions = predict_topic(model, text, id_to_label, top_k=3)

        print("Top Predictions:")
        for pred in predictions:
            print(f"  {pred['label']}: {pred['probability']:.4f}")


# ============================================================
# 8. Main Pipeline
# ============================================================

def main() -> None:
    set_seed(SEED)
    create_directories()

    print("\n==============================")
    print("KI-Tutor Meilenstein 1 Pipeline")
    print("==============================")

    print("\n[1/7] Datenbasis wird aufgebaut...")
    df = build_dataset_from_raw_files(RAW_DATA_DIR)
    save_dataset(df, DATASET_PATH)
    print_dataset_summary(df)

    print("\n[2/7] Dataset wird gesplittet...")
    X_train, X_val, X_test, y_train, y_val, y_test, label_to_id, id_to_label = split_dataset(df)
    save_label_mapping(label_to_id, id_to_label)

    print("\n[3/7] TextVectorization Layer wird angepasst...")
    vectorizer = build_text_vectorizer(X_train)

    print("\n[4/7] DLNN-Baseline-Modell wird gebaut...")
    model = build_dlnn_model(vectorizer, num_classes=len(label_to_id))

    print("\n[5/7] Modell wird trainiert...")
    history = train_model(model, X_train, y_train, X_val, y_val)

    print("\n[6/7] Modell wird evaluiert...")
    evaluate_model(model, X_test, y_test, id_to_label)

    print("\n[7/7] Demo-Vorhersagen...")
    demo_predictions(model, id_to_label)

    print("\n==============================")
    print("Pipeline abgeschlossen")
    print("==============================")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Modell: {MODEL_PATH}")
    print(f"Label Mapping: {LABEL_MAPPING_PATH}")
    print(f"Report: {CLASSIFICATION_REPORT_PATH}")
    print(f"Confusion Matrix: {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()