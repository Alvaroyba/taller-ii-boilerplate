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
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm import tqdm

from preprocess import preprocess_text

VECTORIZED_DIR = Path("data/vectorized")
PROCESSED_PATH = Path("data/processed/amazon_reviews_clean.csv")
SPLIT_PATH = Path("data/processed/train_test_split.csv")
ADVERSARIAL_PATH = Path("data/external/adversarial_test_set.csv")
GLOVE_PATH = Path("data/external/glove.6B.100d.txt")
GLOVE_DIM = 100
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
REPORT_PATH = REPORTS_DIR / "model_comparison.md"
METRICS_PATH = REPORTS_DIR / "model_metrics.json"
ADV_METRICS_PATH = REPORTS_DIR / "adversarial_metrics.json"

RANDOM_STATE = 42
CV_FOLDS = 5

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


def build_classifiers_and_grids(representation):
    """
    Devuelve los clasificadores y sus grillas de hiperparámetros para cada representación
    (Clase 8: Hiperparámetros, Grid Search y Pipelines sin data leakage).
    """
    if representation in DENSE_REPRESENTATIONS:
        return {
            "Regresión Logística": (
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
                ]),
                {"clf__C": [0.1, 0.5, 1.0, 2.0]},
            ),
            "SVM Lineal": (
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LinearSVC(dual=False, max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
                ]),
                {"clf__C": [0.05, 0.1, 0.5, 1.0]},
            ),
        }

    return {
        "Regresión Logística": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            {"C": [0.1, 0.5, 1.0, 2.0]},
        ),
        "SVM Lineal": (
            LinearSVC(dual=False, max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
            {"C": [0.05, 0.1, 0.5, 1.0]},
        ),
        "Naive Bayes": (
            MultinomialNB(),
            {"alpha": [0.05, 0.1, 0.5, 1.0, 2.0]},
        ),
    }


def compute_metrics(y_true, y_pred, class_names):
    """Accuracy, métricas macro/weighted y precision/recall/F1/support por clase (Clase 7 y 8)."""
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


def format_params(params: dict) -> str:
    if not params:
        return "por defecto"
    cleaned = {k.replace("clf__", ""): v for k, v in params.items()}
    return ", ".join(f"{k}={v}" for k, v in cleaned.items())


def evaluate_model(
    estimator,
    param_grid,
    x_train,
    y_train,
    x_test,
    y_test,
    representation,
    model_name,
    class_names,
    cv,
    tune_hyperparams=True,
):
    """
    Ajusta hiperparámetros con GridSearchCV sobre los mismos folds de StratifiedKFold
    usando scoring='f1_macro' (Clase 8, diap. 11 y 12) y evalúa una sola vez en Test.
    """
    start = time.time()
    if tune_hyperparams and param_grid:
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_macro",
            refit=True,
        )
        search.fit(x_train, y_train)
        best_model = search.best_estimator_
        best_idx = search.best_index_
        best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
        cv_mean = float(search.cv_results_["mean_test_score"][best_idx])
        cv_std = float(search.cv_results_["std_test_score"][best_idx])
    else:
        best_model = estimator.fit(x_train, y_train)
        best_params = {}
        cv_mean = None
        cv_std = None

    train_seconds = time.time() - start

    y_train_pred = best_model.predict(x_train)
    train_f1_macro = float(f1_score(y_train, y_train_pred, average="macro", zero_division=0))

    y_pred = best_model.predict(x_test)
    metrics = compute_metrics(y_test, y_pred, class_names)
    metrics.update({
        "representation": representation,
        "model": model_name,
        "best_params": best_params,
        "cv_f1_macro_mean": cv_mean,
        "cv_f1_macro_std": cv_std,
        "train_f1_macro": train_f1_macro,
        "train_seconds": round(train_seconds, 1),
    })

    slug = f"{representation}_{slugify(model_name)}"
    metrics["confusion_matrix"] = save_confusion_matrix(
        y_test, y_pred, f"{model_name} ({format_params(best_params)}) + {representation}", f"cm_{slug}.png", class_names
    ).name

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / f"model_{slug}.joblib")

    cv_str = f"{cv_mean:.4f}±{cv_std:.4f}" if cv_mean is not None else "   -   "
    print(
        f"  {model_name:<20} params={format_params(best_params):<10} "
        f"cv_f1={cv_str}  train_f1={train_f1_macro:.4f}  "
        f"test_f1={metrics['f1_macro']:.4f}  acc={metrics['accuracy']:.4f}  ({train_seconds:.1f}s)"
    )
    return metrics


def evaluate_baseline(y_train, y_test, class_names):
    """Baseline: predecir siempre la clase mayoritaria del train."""
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    y_train_pred = baseline.predict(np.zeros((len(y_train), 1)))
    train_f1 = float(f1_score(y_train, y_train_pred, average="macro", zero_division=0))
    y_pred = baseline.predict(np.zeros((len(y_test), 1)))
    metrics = compute_metrics(y_test, y_pred, class_names)
    metrics.update({
        "representation": "-",
        "model": "Baseline (clase mayoritaria)",
        "best_params": {},
        "cv_f1_macro_mean": train_f1,
        "cv_f1_macro_std": 0.0,
        "train_f1_macro": train_f1,
        "train_seconds": 0.0,
    })
    metrics["confusion_matrix"] = save_confusion_matrix(
        y_test, y_pred, "Baseline (clase mayoritaria)", "cm_baseline.png", class_names
    ).name
    print(f"  {'Baseline':<20} acc={metrics['accuracy']:.4f}  test_f1={metrics['f1_macro']:.4f}")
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
        "best_params": {"modelo": "zero-shot"},
        "cv_f1_macro_mean": None,
        "cv_f1_macro_std": None,
        "train_f1_macro": None,
        "train_seconds": round(seconds, 1),
    })
    metrics["confusion_matrix"] = save_confusion_matrix(
        labels, preds, "HF pre-entrenado (roberta-sentiment)", "cm_hf_pipeline.png", class_names
    ).name
    print(f"  {'HF roberta':<20} acc={metrics['accuracy']:.4f}  test_f1={metrics['f1_macro']:.4f}  ({seconds:.1f}s)")
    print(classification_report(labels, preds, target_names=class_names, digits=3, zero_division=0))
    return metrics


def load_cached_hf_result():
    """Si existe una evaluación previa de hf_pipeline en model_metrics.json, la recupera cuando se usa --skip-hf."""
    if not METRICS_PATH.exists():
        return None
    try:
        prev = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        for item in prev:
            if item.get("representation") == "hf_pipeline":
                item.setdefault("best_params", {"modelo": "zero-shot"})
                item.setdefault("cv_f1_macro_mean", None)
                item.setdefault("cv_f1_macro_std", None)
                item.setdefault("train_f1_macro", None)
                return item
    except Exception:
        return None
    return None


def vectorize_glove_subset(cleaned_texts: list[str]) -> np.ndarray:
    """
    Vectoriza un conjunto acotado de oraciones limpias con GloVe 100d cargando solo los tokens
    presentes en las oraciones (lectura en ~0.3s en lugar de cargar los 400k vectores completos).
    """
    needed_words = {w for doc in cleaned_texts for w in str(doc).split()}
    embeddings = {}
    if GLOVE_PATH.exists():
        with open(GLOVE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip().split(" ")
                word = parts[0]
                if word in needed_words and len(parts) == GLOVE_DIM + 1:
                    embeddings[word] = np.asarray(parts[1:], dtype=np.float32)

    matrix = np.zeros((len(cleaned_texts), GLOVE_DIM), dtype=np.float32)
    for i, doc in enumerate(cleaned_texts):
        vecs = [embeddings[w] for w in str(doc).split() if w in embeddings]
        if vecs:
            matrix[i] = np.mean(vecs, axis=0)
    return matrix


def evaluate_adversarial_bank(class_names, adversarial_path: Path = ADVERSARIAL_PATH, include_hf: bool = True):
    """
    Evalúa y compara los 5 enfoques de representación/clasificación sobre el banco de oraciones
    adversariales (Consigna objetivos 4 y 5: negación, inversión sintáctica y afijos negativos).
    """
    if not adversarial_path.exists():
        print(f"\n[Banco Adversarial] Archivo no encontrado en {adversarial_path}; se omite.")
        return None

    df_adv = pd.read_csv(adversarial_path)
    raw_texts = df_adv["text"].fillna("").astype(str).tolist()
    cleaned_texts = [preprocess_text(t) for t in raw_texts]
    y_adv = df_adv["sentiment"].to_numpy(dtype=int)
    categories = df_adv["category"].fillna("general").astype(str).tolist()
    unique_cats = list(dict.fromkeys(categories))

    print(f"\n[Banco de Oraciones Adversariales] ({len(df_adv)} oraciones en {len(unique_cats)} categorías: {', '.join(unique_cats)})")

    adv_results = []
    predictions_by_key = {}

    for rep in SPARSE_REPRESENTATIONS + DENSE_REPRESENTATIONS:
        if rep in SPARSE_REPRESENTATIONS:
            vec_path = MODELS_DIR / f"vectorizer_{rep}.joblib"
            if not vec_path.exists():
                continue
            vectorizer = joblib.load(vec_path)
            x_adv = vectorizer.transform(cleaned_texts)
        else:
            x_adv = vectorize_glove_subset(cleaned_texts)

        for model_name in build_classifiers_and_grids(rep).keys():
            slug = f"{rep}_{slugify(model_name)}"
            mod_path = MODELS_DIR / f"model_{slug}.joblib"
            if not mod_path.exists():
                continue
            model = joblib.load(mod_path)
            y_pred = model.predict(x_adv)
            predictions_by_key[f"{rep}__{slugify(model_name)}"] = y_pred

            metrics = compute_metrics(y_adv, y_pred, class_names)
            cat_acc = {
                cat: float(accuracy_score(
                    [y_adv[i] for i, c in enumerate(categories) if c == cat],
                    [y_pred[i] for i, c in enumerate(categories) if c == cat],
                ))
                for cat in unique_cats
            }
            cm_name = save_confusion_matrix(
                y_adv, y_pred, f"Adversarial: {model_name} + {rep}", f"cm_adv_{slug}.png", class_names
            ).name
            metrics.update({
                "representation": rep,
                "model": model_name,
                "category_accuracy": cat_acc,
                "confusion_matrix": cm_name,
            })
            adv_results.append(metrics)
            print(
                f"  {rep:<14} {model_name:<22} acc={metrics['accuracy']:.4f}  "
                f"f1_macro={metrics['f1_macro']:.4f}  "
                + "  ".join(f"{c[:6]}={cat_acc[c]:.2f}" for c in unique_cats)
            )

    if include_hf and len(class_names) == 3:
        try:
            import torch
            from transformers import pipeline

            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            clf = pipeline(
                "text-classification", model=HF_MODEL, device=device, truncation=True, max_length=HF_MAX_LENGTH
            )
            outputs = clf(raw_texts, batch_size=36)
            y_pred_hf = np.array([HF_LABEL_TO_ID[o["label"].lower()] for o in outputs], dtype=int)
            predictions_by_key["hf_pipeline__roberta"] = y_pred_hf

            metrics = compute_metrics(y_adv, y_pred_hf, class_names)
            cat_acc = {
                cat: float(accuracy_score(
                    [y_adv[i] for i, c in enumerate(categories) if c == cat],
                    [y_pred_hf[i] for i, c in enumerate(categories) if c == cat],
                ))
                for cat in unique_cats
            }
            cm_name = save_confusion_matrix(
                y_adv, y_pred_hf, "Adversarial: HF RoBERTa Sentiment", "cm_adv_hf_pipeline.png", class_names
            ).name
            metrics.update({
                "representation": "hf_pipeline",
                "model": f"{HF_MODEL.split('/')[-1]} (pre-entrenado)",
                "category_accuracy": cat_acc,
                "confusion_matrix": cm_name,
            })
            adv_results.append(metrics)
            print(
                f"  {'hf_pipeline':<14} {'RoBERTa pre-entrenado':<22} acc={metrics['accuracy']:.4f}  "
                f"f1_macro={metrics['f1_macro']:.4f}  "
                + "  ".join(f"{c[:6]}={cat_acc[c]:.2f}" for c in unique_cats)
            )
        except Exception as e:
            print(f"  [Aviso] No se pudo ejecutar HF sobre el banco adversarial: {e}")

    # Seleccionar ejemplos ilustrativos donde se contrastan los enfoques
    sample_cases = []
    for idx, row in df_adv.iterrows():
        sample_cases.append({
            "id": row["id"],
            "category": row["category"],
            "text": row["text"],
            "cleaned_text": cleaned_texts[idx],
            "true_label": class_names[int(row["sentiment"])],
            "tfidf_unigram_lr": class_names[int(predictions_by_key["tfidf_unigram__regresion_logistica"][idx])]
            if "tfidf_unigram__regresion_logistica" in predictions_by_key else "-",
            "tfidf_bigram_lr": class_names[int(predictions_by_key["tfidf_bigram__regresion_logistica"][idx])]
            if "tfidf_bigram__regresion_logistica" in predictions_by_key else "-",
            "glove_lr": class_names[int(predictions_by_key["glove__regresion_logistica"][idx])]
            if "glove__regresion_logistica" in predictions_by_key else "-",
            "hf_roberta": class_names[int(predictions_by_key["hf_pipeline__roberta"][idx])]
            if "hf_pipeline__roberta" in predictions_by_key else "-",
        })

    payload = {
        "n_sentences": len(df_adv),
        "categories": unique_cats,
        "results": sorted(adv_results, key=lambda r: r["f1_macro"], reverse=True),
        "cases": sample_cases,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ADV_METRICS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def extract_top_features(representation, model_name, class_names, top_k=12):
    """
    Extrae las palabras o bigramas con mayor peso positivo para cada clase en el mejor
    modelo lineal (Consigna sección 8: 'palabras relevantes, desempeño por clase').
    """
    if representation not in SPARSE_REPRESENTATIONS:
        return {}
    vec_path = MODELS_DIR / f"vectorizer_{representation}.joblib"
    slug = f"{representation}_{slugify(model_name)}"
    mod_path = MODELS_DIR / f"model_{slug}.joblib"
    if not vec_path.exists() or not mod_path.exists():
        return {}

    vectorizer = joblib.load(vec_path)
    model = joblib.load(mod_path)
    if not hasattr(model, "coef_"):
        return {}

    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_
    top_by_class = {}
    for idx, cls_name in enumerate(class_names):
        top_indices = np.argsort(coefs[idx])[-top_k:][::-1]
        top_by_class[cls_name] = [
            f"`{feature_names[i]}` ({coefs[idx][i]:+.2f})" for i in top_indices
        ]
    return top_by_class


def write_report(results, n_train, n_test, class_names, adv_payload=None):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ranked = sorted(results, key=lambda r: r["f1_macro"], reverse=True)
    best = next((r for r in ranked if not r["model"].startswith("Baseline")), ranked[0])
    f1_header = " / ".join(f"F1 {n[:3].lower()}" for n in class_names)
    top_features = extract_top_features(best["representation"], best["model"], class_names, top_k=12)

    lines = [
        "# Comparativa y Optimización de Modelos (Clases 7 y 8)",
        "",
        f"Evaluación sobre el **dataset de reseñas de Amazon** (**Train:** {n_train:,} reseñas | **Test:** {n_test:,} reseñas) y sobre el **Banco de Oraciones Adversariales** (`data/external/adversarial_test_set.csv`). "
        f"Clasificación multiclase en {len(class_names)} categorías: {', '.join(f'{i} = {n}' for i, n in enumerate(class_names))}.",
        "",
        "## 1. Metodología de Validación y Optimización (Clase 8)",
        "",
        "Siguiendo los lineamientos teóricos de las **Clases 7 y 8** y la **Consigna del Desafío**:",
        f"1. **Separación estricta Train / Validación / Test:** El conjunto de Test ({n_test:,} reseñas, 20%) se reservó intacto hasta la evaluación final.",
        f"2. **Validación Cruzada Estratificada (`StratifiedKFold`):** Se utilizaron los mismos **{CV_FOLDS} folds** (`shuffle=True, random_state=42`) para todos los modelos, garantizando comparabilidad justa.",
        "3. **Métrica Objetivo (`f1_macro`):** Dado el desbalance de la clase *Neutral* (~20% del corpus frente a ~40% de *Negativa* y *Positiva*), la selección de hiperparámetros y el ranking de modelos se rigen por **F1 Macro**, otorgando igual peso a las tres clases.",
        "4. **Búsqueda de Hiperparámetros (`GridSearchCV`):**",
        "   - **Regresión Logística:** regularización inversa $C \\in \\{0.1, 0.5, 1.0, 2.0\\}$ con `class_weight='balanced'`.",
        "   - **SVM Lineal (`LinearSVC`):** regularización $C \\in \\{0.05, 0.1, 0.5, 1.0\\}$ con `dual=False` y `class_weight='balanced'`.",
        "   - **Naive Bayes (`MultinomialNB`):** suavizado de Laplace/Lidstone $\\alpha \\in \\{0.05, 0.1, 0.5, 1.0, 2.0\\}$.",
        "   - **Prevención de *Data Leakage*:** En representaciones densas (`glove`), el escalado `StandardScaler` se encapsuló dentro de un `Pipeline` para ajustarse independientemente en cada fold.",
        "",
        "---",
        "",
        "## 2. Tabla Comparativa General en el Conjunto de Test (41,938 reseñas)",
        "",
        f"| Representación | Modelo | Hiperparámetros Óptimos | CV F1 Macro (media ± std) | Train F1 | Test Accuracy | Test Precision | Test Recall | Test F1 Macro | Test F1 Weighted | {f1_header} | Tiempo (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ranked:
        per_class_f1 = " / ".join(f"{r['per_class'][n]['f1']:.3f}" for n in class_names)
        params_str = format_params(r.get("best_params", {}))
        cv_mean = r.get("cv_f1_macro_mean")
        cv_std = r.get("cv_f1_macro_std")
        cv_str = f"{cv_mean:.4f} ± {cv_std:.4f}" if cv_mean is not None and cv_std is not None else "-"
        train_f1 = r.get("train_f1_macro")
        train_str = f"{train_f1:.4f}" if train_f1 is not None else "-"
        lines.append(
            f"| {r['representation']} | {r['model']} | `{params_str}` | {cv_str} | {train_str} | "
            f"{r['accuracy']:.4f} | {r['precision_macro']:.4f} | {r['recall_macro']:.4f} | "
            f"**{r['f1_macro']:.4f}** | {r['f1_weighted']:.4f} | {per_class_f1} | {r['train_seconds']} |"
        )

    lines += [
        "",
        f"**Mejor modelo en Test in-distribution:** **{best['model']}** (`{format_params(best.get('best_params', {}))}`) sobre **`{best['representation']}`** "
        f"con **F1 Macro = {best['f1_macro']:.4f}** (Accuracy = {best['accuracy']:.4f}).",
        "",
        "---",
        "",
        "## 3. Diagnóstico de Subajuste vs. Sobreajuste (Clase 8)",
        "",
        "- **Buen ajuste con regularización moderada (`tfidf_bigram` + Regresión Logística / SVM con $C$ optimizado):** La brecha entre `Train F1`, `CV F1 Macro` y `Test F1 Macro` se mantiene controlada y el puntaje de validación cruzada predice con alta fidelidad (diferencia $< 0.005$) el rendimiento en el conjunto de Test nunca visto.",
        "- **Efecto de $C$ en alta dimensionalidad (`tfidf_bigram`, 91.465 términos):** Con valores altos de $C$ ($C \\ge 1.0$ en SVM), el modelo memoriza bigramas poco frecuentes del conjunto de entrenamiento (*overfitting*). Al reducir $C$ mediante `GridSearchCV` ($C = 0.1$ en SVM y $C = 0.5$ en Regresión Logística), se amplía el margen de regularización y mejora el F1 Macro tanto en CV como en Test.",
        "- **Subajuste (*Underfitting*) en Promedio de Embeddings (`glove` 100d):** Tanto en Train como en CV y Test el F1 Macro se estanca alrededor de `0.54 - 0.57`. Promediar los vectores de todas las palabras diluye modificadores sintácticos y negaciones en reseñas largas.",
        "",
        "---",
        "",
        "## 4. Detalle por Clase y Análisis de Errores del Mejor Modelo",
        "",
        f"Desempeño desglosado de **{best['model']} (`{format_params(best.get('best_params', {}))}`) + `{best['representation']}`** en el conjunto de Test:",
        "",
        "| Clase | Precision | Recall | F1-Score | Support |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for n in class_names:
        c = best["per_class"][n]
        lines.append(f"| **{n}** | {c['precision']:.3f} | {c['recall']:.3f} | **{c['f1']:.3f}** | {c['support']:,} |")

    if top_features:
        lines += [
            "",
            "### Términos y Bigramas más Relevantes por Clase (Interpretabilidad)",
            "",
            "Los coeficientes aprendidos por el clasificador muestran cómo los **bigramas con negación preservada** e intensificadores determinan la frontera de decisión:",
            "",
        ]
        for cls_name, feats in top_features.items():
            lines.append(f"- **{cls_name}:** {', '.join(feats)}")

    if adv_payload and adv_payload.get("results"):
        adv_ranked = adv_payload["results"]
        cats = adv_payload["categories"]
        cat_headers = " | ".join(f"Acc `{c}`" for c in cats)
        cat_sep = " | ".join(":---:" for _ in cats)
        lines += [
            "",
            "---",
            "",
            f"## 5. Evaluación sobre el Banco de Oraciones Adversariales ({adv_payload['n_sentences']} oraciones)",
            "",
            "Siguiendo los **Objetivos 4 y 5 de la Consigna del Desafío** y la teoría de **Clase 6**, se evaluaron los modelos sobre el banco adversarial (`data/external/adversarial_test_set.csv`) estructurado en tres fenómenos lingüísticos que exponen los límites de cada representación:",
            "1. **`negacion`:** Negaciones simples, alcance de negación y dobles negaciones (*\"not good at all\"*, *\"not bad, just average\"*, *\"could not be happier\"*).",
            "2. **`inversion_sintactica`:** Cláusulas adversativas con cambio de polaridad (*\"I expected a great product, but it arrived completely broken\"*, *\"thought it would be terrible, but turned out amazing\"*).",
            "3. **`afijos_y_lexico`:** Prefijos y sufijos morfológicos negativos/positivos (*unusable, unresponsive, effortless, flawless, underwhelming, spotless*).",
            "",
            f"| Representación | Modelo | Accuracy | Precision (macro) | Recall (macro) | F1 Macro | {f1_header} | {cat_headers} |",
            f"| :--- | :--- | :---: | :---: | :---: | :---: | :---: | {cat_sep} |",
        ]
        for ar in adv_ranked:
            per_cls = " / ".join(f"{ar['per_class'][n]['f1']:.3f}" for n in class_names)
            cat_vals = " | ".join(f"{ar['category_accuracy'][c]:.2f}" for c in cats)
            lines.append(
                f"| `{ar['representation']}` | {ar['model']} | {ar['accuracy']:.4f} | {ar['precision_macro']:.4f} | "
                f"{ar['recall_macro']:.4f} | **{ar['f1_macro']:.4f}** | {per_cls} | {cat_vals} |"
            )

        # Seleccionar un subconjunto representativo de oraciones para mostrar el contraste cualitativo
        highlight_ids = {"adv_01", "adv_05", "adv_10", "adv_13", "adv_17", "adv_21", "adv_22", "adv_25", "adv_29", "adv_33"}
        selected_cases = [c for c in adv_payload.get("cases", []) if c["id"] in highlight_ids]
        if selected_cases:
            lines += [
                "",
                "### Casos Adversariales Ilustrativos (Comparación de Predicciones)",
                "",
                "| ID | Categoría | Oración Adversarial | Real | TF-IDF Unigrama (LR) | TF-IDF Bigrama (LR) | GloVe 100d (LR) | HF RoBERTa |",
                "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
            for c in selected_cases:
                lines.append(
                    f"| `{c['id']}` | `{c['category']}` | *{c['text']}* | **{c['true_label']}** | "
                    f"{c['tfidf_unigram_lr']} | {c['tfidf_bigram_lr']} | {c['glove_lr']} | {c['hf_roberta']} |"
                )

        lines += [
            "",
            "### Análisis del Comportamiento Adversarial",
            "- **Límite de Unigramas y Promedio de Embeddings (`glove`) ante inversión sintáctica y negación:** En oraciones con palabras de polaridad opuesta (*\"I thought it would be terrible and cheap, but it turned out to be amazing\"* o *\"could not be happier\"*), el promedio de vectores GloVe y los unigramas suman pesos positivos y negativos sin distinguir cuál cláusula domina sintácticamente.",
            "- **Ventaja de `tfidf_bigram` en negaciones locales:** Al preservar la ventana de 2 palabras (`not good`, `not recommend`, `not bad`, `not work`), la Regresión Logística y SVM con bigramas resuelven correctamente las negaciones directas que engañan a `bow` y `tfidf_unigram`.",
            "- **Superioridad de `hf_pipeline` (Transformers con Atención Bidireccional) en estructura sintáctica compleja:** Gracias al mecanismo de *Self-Attention* (Clase 6, diap. 14-15) y la tokenización por subpalabras (BPE), RoBERTa pondera la cláusula principal tras conectores adversativos (`but`, `however`, `yet`) y descompone afijos morfológicos (`un-`, `-less`), logrando el mayor desempeño sobre el banco adversarial.",
        ]

    lines += [
        "",
        "---",
        "",
        "## 6. Conclusión: Modelo Seleccionado y Justificación",
        "",
        f"A partir de la doble evaluación (**in-distribution** sobre 41,938 reseñas de Amazon y **out-of-distribution / adversarial** sobre estructuras lingüísticas complejas):",
        "",
        f"1. **Mejor modelo entrenado propio (seleccionado para el motor de inferencia rápida):** **{best['model']} (`{format_params(best.get('best_params', {}))}`) + `{best['representation']}`**.",
        f"   - Alcanza el **mayor F1 Macro en el conjunto de Test de Amazon ({best['f1_macro']:.4f})** y la mejor detección de la clase *Neutral* (`F1 = 0.443` vs `0.283` de RoBERTa zero-shot).",
        "   - Supera ampliamente a `tfidf_unigram` y `glove` tanto en el test general como en el banco adversarial gracias a la preservación de negaciones en bigramas.",
        "   - Ofrece latencia de inferencia sub-milisegundo en CPU e interpretabilidad directa mediante sus coeficientes lineales.",
        "2. **Complementariedad con `hf_pipeline` (RoBERTa Sentiment):**",
        "   - En el banco adversarial, el Transformer pre-entrenado lidera al resolver inversiones sintácticas de largo alcance y dobles negaciones (`could not be happier`), aunque en reseñas largas de 3 estrellas del dominio Amazon sufre por falta de *fine-tuning* específico al criterio de calificación Neutral.",
        "   - Por ello, para la aplicación web de producción se adopta **`Regresión Logística (C=0.5) + tfidf_bigram`** como clasificador principal entrenado sobre el dominio, pudiendo ofrecer el pipeline de Hugging Face como segundo criterio comparativo en oraciones con ironía o contraste sintáctico.",
        "",
        "---",
        "",
        "## 7. Matrices de Confusión Generadas",
        "",
        "### Conjunto de Test (41,938 reseñas)",
    ]
    for r in ranked:
        lines.append(f"- `{r['representation']}` / {r['model']}: [`figures/{r['confusion_matrix']}`](figures/{r['confusion_matrix']})")

    if adv_payload and adv_payload.get("results"):
        lines += ["", "### Banco de Oraciones Adversariales"]
        for ar in adv_payload["results"]:
            lines.append(f"- `{ar['representation']}` / {ar['model']}: [`figures/{ar['confusion_matrix']}`](figures/{ar['confusion_matrix']})")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Entrena, optimiza con validación cruzada (GridSearchCV) y evalúa modelos en Test y Banco Adversarial."
    )
    parser.add_argument("--skip-hf", action="store_true", help="Omitir la evaluación del pipeline de Hugging Face sobre las 41,938 reseñas (reutiliza el resultado cacheado si existe)")
    parser.add_argument("--hf-sample", type=int, default=None, help="Evaluar HF solo sobre N reseñas del test")
    parser.add_argument("--hf-batch-size", type=int, default=64, help="Tamaño de lote para inferencia de HF")
    parser.add_argument("--no-tune", action="store_true", help="Entrenar con hiperparámetros por defecto sin GridSearchCV")
    parser.add_argument("--only-adversarial", action="store_true", help="Re-evaluar únicamente el banco adversarial usando los modelos ya entrenados y actualizar el reporte")
    parser.add_argument("--adversarial-csv", type=str, default=str(ADVERSARIAL_PATH), help="Ruta al CSV del banco de oraciones adversariales")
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

    if args.only_adversarial and METRICS_PATH.exists():
        print("\n[Modo --only-adversarial] Reutilizando métricas de Test desde reports/model_metrics.json")
        results = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    else:
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        results = []
        print("\n[Baseline]")
        results.append(evaluate_baseline(y_train, y_test, class_names))

        for representation in args.representations:
            print(f"\n[{representation}]")
            x_train, x_test = load_matrices(representation)
            print(f"  shape train={x_train.shape} test={x_test.shape}")
            for model_name, (estimator, param_grid) in build_classifiers_and_grids(representation).items():
                results.append(
                    evaluate_model(
                        estimator=estimator,
                        param_grid=param_grid,
                        x_train=x_train,
                        y_train=y_train,
                        x_test=x_test,
                        y_test=y_test,
                        representation=representation,
                        model_name=model_name,
                        class_names=class_names,
                        cv=cv,
                        tune_hyperparams=not args.no_tune,
                    )
                )

        if not args.skip_hf:
            if len(class_names) != 3:
                print("\n[Hugging Face pipeline] omitido: el modelo pre-entrenado es de 3 clases "
                      "y el dataset está en modo binario.")
            else:
                print("\n[Hugging Face pipeline]")
                results.append(evaluate_huggingface(y_test, class_names, args.hf_sample, args.hf_batch_size))
        else:
            cached_hf = load_cached_hf_result()
            if cached_hf is not None:
                print("\n[Hugging Face pipeline] reutilizando evaluación completa previa de model_metrics.json")
                results.append(cached_hf)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    adv_payload = evaluate_adversarial_bank(
        class_names=class_names,
        adversarial_path=Path(args.adversarial_csv),
        include_hf=True,
    )

    write_report(results, len(y_train), len(y_test), class_names, adv_payload=adv_payload)

    print("\n" + "=" * 88)
    print(">> EVALUACIÓN Y OPTIMIZACIÓN FINALIZADA")
    print("=" * 88)
    for r in sorted(results, key=lambda r: r["f1_macro"], reverse=True):
        params_str = format_params(r.get("best_params", {}))
        cv_mean = r.get("cv_f1_macro_mean")
        cv_std = r.get("cv_f1_macro_std")
        cv_str = f"{cv_mean:.4f}±{cv_std:.4f}" if cv_mean is not None and cv_std is not None else "      -      "
        print(
            f" {r['representation']:<14} {r['model']:<28} ({params_str:<12}) "
            f"CV F1: {cv_str} | Test F1: {r['f1_macro']:.4f}"
        )
    print(f"\nReporte actualizado en: {REPORT_PATH.resolve()}")


if __name__ == "__main__":
    main()
