import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm import tqdm

VECTORIZED_DIR = Path("data/vectorized")
PROCESSED_PATH = Path("data/processed/amazon_reviews_clean.csv")
SPLIT_PATH = Path("data/processed/train_test_split.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
REPORT_PATH = REPORTS_DIR / "model_comparison.md"
METRICS_PATH = REPORTS_DIR / "model_metrics.json"

RANDOM_STATE = 42

BINARY_CLASS_NAMES = ["Negativa", "Positiva"]
THREE_CLASS_NAMES = ["Negativa", "Neutral", "Positiva"]

SPARSE_REPRESENTATIONS = ["bow", "tfidf_unigram", "tfidf_bigram"]
DENSE_REPRESENTATIONS = ["glove"]

# Modelo pre-entrenado de 3 clases (negative / neutral / positive), mismo orden que nuestras etiquetas 0/1/2.
HF_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
HF_MAX_LENGTH = 512
HF_LABEL_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}


def load_labels():
    y_train = np.load(VECTORIZED_DIR / "y_train.npy")
    y_test = np.load(VECTORIZED_DIR / "y_test.npy")
    return y_train, y_test


def get_class_names(y):
    n_classes = len(np.unique(y))
    if n_classes == 3:
        return THREE_CLASS_NAMES
    if n_classes == 2:
        return BINARY_CLASS_NAMES
    raise ValueError(f"Se esperaban 2 o 3 clases, se encontraron {n_classes}.")


def load_matrices(name):
    if name in SPARSE_REPRESENTATIONS:
        x_train = sparse.load_npz(VECTORIZED_DIR / f"X_train_{name}.npz")
        x_test = sparse.load_npz(VECTORIZED_DIR / f"X_test_{name}.npz")
    else:
        x_train = np.load(VECTORIZED_DIR / f"X_train_{name}.npy")
        x_test = np.load(VECTORIZED_DIR / f"X_test_{name}.npy")
    return x_train, x_test


def build_classifiers(representation):
    """
    Devuelve los clasificadores aplicables a cada representación.
    class_weight="balanced" compensa el desbalance entre clases (la neutral tiene la mitad de ejemplos).
    """
    if representation in DENSE_REPRESENTATIONS:
        # Los embeddings tienen valores negativos (Naive Bayes no aplica) y escalas
        # distintas por dimensión, por eso se estandarizan antes de los modelos lineales.
        return {
            "Regresión Logística": make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            ),
            "SVM Lineal": make_pipeline(
                StandardScaler(), LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)
            ),
        }
    return {
        "Regresión Logística": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "SVM Lineal": LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
        "Naive Bayes": MultinomialNB(),
    }


def compute_metrics(y_true, y_pred, class_names):
    """Accuracy, métricas macro/weighted y precision/recall/F1/support por clase (Clase 7, diap. 12-14)."""
    labels = list(range(len(class_names)))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "per_class": {
            name: {
                "precision": float(p_cls[i]),
                "recall": float(r_cls[i]),
                "f1": float(f1_cls[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        },
    }


def save_confusion_matrix(y_true, y_pred, title, filename, class_names):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def slugify(text):
    return text.lower().replace(" ", "_").replace("í", "i").replace("ó", "o")


def evaluate_model(model, x_train, y_train, x_test, y_test, representation, model_name, class_names):
    start = time.time()
    model.fit(x_train, y_train)
    train_seconds = time.time() - start
    y_pred = model.predict(x_test)

    metrics = compute_metrics(y_test, y_pred, class_names)
    metrics.update({
        "representation": representation,
        "model": model_name,
        "train_seconds": round(train_seconds, 1),
    })

    slug = f"{representation}_{slugify(model_name)}"
    metrics["confusion_matrix"] = save_confusion_matrix(
        y_test, y_pred, f"{model_name} + {representation}", f"cm_{slug}.png", class_names
    ).name

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / f"model_{slug}.joblib")

    print(
        f"  {model_name:<20} acc={metrics['accuracy']:.4f}  "
        f"f1_macro={metrics['f1_macro']:.4f}  f1_weighted={metrics['f1_weighted']:.4f}  ({train_seconds:.1f}s)"
    )
    return metrics


def evaluate_baseline(y_train, y_test, class_names):
    """Baseline: predecir siempre la clase mayoritaria del train."""
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    y_pred = baseline.predict(np.zeros((len(y_test), 1)))
    metrics = compute_metrics(y_test, y_pred, class_names)
    metrics.update({"representation": "-", "model": "Baseline (clase mayoritaria)", "train_seconds": 0.0})
    metrics["confusion_matrix"] = save_confusion_matrix(
        y_test, y_pred, "Baseline (clase mayoritaria)", "cm_baseline.png", class_names
    ).name
    print(f"  {'Baseline':<20} acc={metrics['accuracy']:.4f}  f1_macro={metrics['f1_macro']:.4f}")
    return metrics


def load_test_texts():
    """Textos crudos del test, en el mismo orden que y_test (usa el split guardado en vectorize.py)."""
    split = pd.read_csv(SPLIT_PATH)
    test_ids = split.loc[split["split"] == "test", "id"]
    df = pd.read_csv(PROCESSED_PATH, usecols=["id", "text"]).drop_duplicates("id").set_index("id")
    return df.loc[test_ids, "text"].fillna("").astype(str).tolist()


def evaluate_huggingface(y_test, class_names, sample_size=None, batch_size=64):
    """Pipeline pre-entrenado de HF: inferencia directa sobre el texto crudo, sin entrenamiento propio."""
    import torch
    from transformers import pipeline

    texts = load_test_texts()
    labels = np.asarray(y_test)
    if len(texts) != len(labels):
        raise ValueError(f"Textos de test ({len(texts)}) y etiquetas ({len(labels)}) no coinciden.")

    if sample_size and sample_size < len(texts):
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(texts), size=sample_size, replace=False)
        texts = [texts[i] for i in idx]
        labels = labels[idx]

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Cargando {HF_MODEL} en dispositivo: {device}")
    clf = pipeline(
        "text-classification", model=HF_MODEL, device=device, truncation=True, max_length=HF_MAX_LENGTH
    )

    # Se ordena por longitud para minimizar el padding y se restaura el orden original al final.
    order = np.argsort([len(t) for t in texts])
    preds = np.zeros(len(texts), dtype=int)
    start = time.time()
    for begin in tqdm(range(0, len(texts), batch_size), desc="Inferencia HF", unit="lotes"):
        batch_idx = order[begin:begin + batch_size]
        outputs = clf([texts[i] for i in batch_idx], batch_size=batch_size)
        for i, out in zip(batch_idx, outputs):
            preds[i] = HF_LABEL_TO_ID[out["label"].lower()]
    seconds = time.time() - start

    metrics = compute_metrics(labels, preds, class_names)
    metrics.update({
        "representation": "hf_pipeline",
        "model": f"{HF_MODEL.split('/')[-1]} (pre-entrenado, n={len(texts):,})",
        "train_seconds": round(seconds, 1),
    })
    metrics["confusion_matrix"] = save_confusion_matrix(
        labels, preds, "HF pre-entrenado (roberta-sentiment)", "cm_hf_pipeline.png", class_names
    ).name
    print(f"  {'HF roberta':<20} acc={metrics['accuracy']:.4f}  f1_macro={metrics['f1_macro']:.4f}  ({seconds:.1f}s)")
    print(classification_report(labels, preds, target_names=class_names, digits=3, zero_division=0))
    return metrics


def write_report(results, n_train, n_test, class_names):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ranked = sorted(results, key=lambda r: r["f1_macro"], reverse=True)
    best = next((r for r in ranked if not r["model"].startswith("Baseline")), ranked[0])
    f1_header = " / ".join(f"F1 {n[:3].lower()}" for n in class_names)

    lines = [
        "# Comparativa de Modelos y Representaciones",
        "",
        f"Evaluación sobre el **test split del dataset de Amazon** ({n_test:,} reseñas; train: {n_train:,}). "
        f"Clasificación en {len(class_names)} clases: {', '.join(f'{i} = {n}' for i, n in enumerate(class_names))}.",
        "",
        "> **Alcance:** estas métricas son *in-distribution* (mismo dominio y estilo que el entrenamiento). "
        "La conclusión final de la entrega debe ratificarse con el banco adversarial del curso.",
        "",
        "## Resultados (ordenados por F1 macro)",
        "",
        f"| Representación | Modelo | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) | {f1_header} | Tiempo (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ranked:
        per_class_f1 = " / ".join(f"{r['per_class'][n]['f1']:.3f}" for n in class_names)
        lines.append(
            f"| {r['representation']} | {r['model']} | {r['accuracy']:.4f} | {r['precision_macro']:.4f} | "
            f"{r['recall_macro']:.4f} | **{r['f1_macro']:.4f}** | {r['f1_weighted']:.4f} | "
            f"{per_class_f1} | {r['train_seconds']} |"
        )

    lines += [
        "",
        f"**Mejor resultado in-distribution:** {best['model']} sobre `{best['representation']}` "
        f"(F1 macro = {best['f1_macro']:.4f}).",
        "",
        "## Detalle por clase del mejor modelo",
        "",
        "| Clase | Precision | Recall | F1 | Support |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for n in class_names:
        c = best["per_class"][n]
        lines.append(f"| {n} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} | {c['support']:,} |")

    lines += ["", "## Matrices de confusión", ""]
    for r in ranked:
        lines.append(f"- {r['representation']} / {r['model']}: `figures/{r['confusion_matrix']}`")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa clasificadores sobre las representaciones vectorizadas."
    )
    parser.add_argument("--skip-hf", action="store_true", help="Omitir la evaluación del pipeline de Hugging Face")
    parser.add_argument("--hf-sample", type=int, default=None, help="Evaluar HF solo sobre N reseñas del test")
    parser.add_argument("--hf-batch-size", type=int, default=64, help="Tamaño de lote para inferencia de HF")
    parser.add_argument(
        "--representations", nargs="+", default=SPARSE_REPRESENTATIONS + DENSE_REPRESENTATIONS,
        help="Representaciones a evaluar (por defecto todas)",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    y_train, y_test = load_labels()
    class_names = get_class_names(y_train)
    dist = ", ".join(f"{n}: {(y_test == i).mean():.1%}" for i, n in enumerate(class_names))
    print(f"Train: {len(y_train):,} | Test: {len(y_test):,} | clases en test -> {dist}")

    results = []
    print("\n[Baseline]")
    results.append(evaluate_baseline(y_train, y_test, class_names))

    for representation in args.representations:
        print(f"\n[{representation}]")
        x_train, x_test = load_matrices(representation)
        print(f"  shape train={x_train.shape} test={x_test.shape}")
        for model_name, model in build_classifiers(representation).items():
            results.append(
                evaluate_model(model, x_train, y_train, x_test, y_test, representation, model_name, class_names)
            )

    if not args.skip_hf:
        if len(class_names) != 3:
            print("\n[Hugging Face pipeline] omitido: el modelo pre-entrenado es de 3 clases "
                  "y el dataset está en modo binario.")
        else:
            print("\n[Hugging Face pipeline]")
            results.append(evaluate_huggingface(y_test, class_names, args.hf_sample, args.hf_batch_size))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(results, len(y_train), len(y_test), class_names)

    print("\n" + "=" * 78)
    print(">> EVALUACIÓN FINALIZADA")
    print("=" * 78)
    for r in sorted(results, key=lambda r: r["f1_macro"], reverse=True):
        print(f" {r['representation']:<14} {r['model']:<46} F1 macro: {r['f1_macro']:.4f}")
    print(f"\nReporte: {REPORT_PATH.resolve()}")


if __name__ == "__main__":
    main()
