# Comparativa de Modelos y Representaciones

Evaluación sobre el **test split del dataset de Amazon** (41,938 reseñas; train: 167,751). Clasificación en 3 clases: 0 = Negativa, 1 = Neutral, 2 = Positiva.

> **Alcance:** estas métricas son *in-distribution* (mismo dominio y estilo que el entrenamiento). La conclusión final de la entrega debe ratificarse con el banco adversarial del curso.

## Resultados (ordenados por F1 macro)

| Representación | Modelo | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) | F1 neg / F1 neu / F1 pos | Tiempo (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| tfidf_bigram | Regresión Logística | 0.7013 | 0.6654 | 0.6650 | **0.6632** | 0.7091 | 0.750 / 0.434 / 0.806 | 5.9 |
| tfidf_unigram | Regresión Logística | 0.6750 | 0.6475 | 0.6446 | **0.6420** | 0.6862 | 0.726 / 0.421 / 0.779 | 3.1 |
| tfidf_bigram | SVM Lineal | 0.6938 | 0.6349 | 0.6349 | **0.6345** | 0.6896 | 0.747 / 0.359 / 0.797 | 5.9 |
| bow | Regresión Logística | 0.6691 | 0.6370 | 0.6346 | **0.6330** | 0.6786 | 0.721 / 0.405 / 0.773 | 6.0 |
| tfidf_unigram | SVM Lineal | 0.6884 | 0.6273 | 0.6257 | **0.6247** | 0.6799 | 0.745 / 0.348 / 0.781 | 2.8 |
| hf_pipeline | twitter-roberta-base-sentiment-latest (pre-entrenado, n=41,938) | 0.6975 | 0.6192 | 0.6219 | **0.6171** | 0.6838 | 0.757 / 0.283 / 0.811 | 160.4 |
| bow | SVM Lineal | 0.6825 | 0.6181 | 0.6165 | **0.6144** | 0.6715 | 0.740 / 0.329 / 0.774 | 18.6 |
| bow | Naive Bayes | 0.6718 | 0.6111 | 0.6103 | **0.6089** | 0.6635 | 0.726 / 0.336 / 0.764 | 0.0 |
| glove | Regresión Logística | 0.5985 | 0.5785 | 0.5717 | **0.5700** | 0.6113 | 0.662 / 0.363 / 0.685 | 0.5 |
| tfidf_bigram | Naive Bayes | 0.7024 | 0.6398 | 0.5942 | **0.5506** | 0.6415 | 0.766 / 0.096 / 0.790 | 0.0 |
| glove | SVM Lineal | 0.6296 | 0.5559 | 0.5505 | **0.5381** | 0.6027 | 0.691 / 0.215 / 0.709 | 7.8 |
| tfidf_unigram | Naive Bayes | 0.6720 | 0.6008 | 0.5683 | **0.5264** | 0.6137 | 0.736 / 0.089 / 0.754 | 0.0 |
| - | Baseline (clase mayoritaria) | 0.4003 | 0.1334 | 0.3333 | **0.1906** | 0.2288 | 0.572 / 0.000 / 0.000 | 0.0 |

**Mejor resultado in-distribution:** Regresión Logística sobre `tfidf_bigram` (F1 macro = 0.6632).

## Detalle por clase del mejor modelo

| Clase | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| Negativa | 0.776 | 0.727 | 0.750 | 16,786 |
| Neutral | 0.394 | 0.483 | 0.434 | 8,391 |
| Positiva | 0.827 | 0.785 | 0.806 | 16,761 |

## Matrices de confusión

- tfidf_bigram / Regresión Logística: `figures/cm_tfidf_bigram_regresion_logistica.png`
- tfidf_unigram / Regresión Logística: `figures/cm_tfidf_unigram_regresion_logistica.png`
- tfidf_bigram / SVM Lineal: `figures/cm_tfidf_bigram_svm_lineal.png`
- bow / Regresión Logística: `figures/cm_bow_regresion_logistica.png`
- tfidf_unigram / SVM Lineal: `figures/cm_tfidf_unigram_svm_lineal.png`
- hf_pipeline / twitter-roberta-base-sentiment-latest (pre-entrenado, n=41,938): `figures/cm_hf_pipeline.png`
- bow / SVM Lineal: `figures/cm_bow_svm_lineal.png`
- bow / Naive Bayes: `figures/cm_bow_naive_bayes.png`
- glove / Regresión Logística: `figures/cm_glove_regresion_logistica.png`
- tfidf_bigram / Naive Bayes: `figures/cm_tfidf_bigram_naive_bayes.png`
- glove / SVM Lineal: `figures/cm_glove_svm_lineal.png`
- tfidf_unigram / Naive Bayes: `figures/cm_tfidf_unigram_naive_bayes.png`
- - / Baseline (clase mayoritaria): `figures/cm_baseline.png`
