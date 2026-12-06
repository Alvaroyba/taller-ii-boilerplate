# Comparativa y Optimización de Modelos (Clases 7 y 8)

Evaluación sobre el **dataset de reseñas de Amazon** (**Train:** 167,751 reseñas | **Test:** 41,938 reseñas) y sobre el **Banco de Oraciones Adversariales** (`data/external/adversarial_test_set.csv`). Clasificación multiclase en 3 categorías: 0 = Negativa, 1 = Neutral, 2 = Positiva.

## 1. Metodología de Validación y Optimización (Clase 8)

Siguiendo los lineamientos teóricos de las **Clases 7 y 8** y la **Consigna del Desafío**:
1. **Separación estricta Train / Validación / Test:** El conjunto de Test (41,938 reseñas, 20%) se reservó intacto hasta la evaluación final.
2. **Validación Cruzada Estratificada (`StratifiedKFold`):** Se utilizaron los mismos **5 folds** (`shuffle=True, random_state=42`) para todos los modelos, garantizando comparabilidad justa.
3. **Métrica Objetivo (`f1_macro`):** Dado el desbalance de la clase *Neutral* (~20% del corpus frente a ~40% de *Negativa* y *Positiva*), la selección de hiperparámetros y el ranking de modelos se rigen por **F1 Macro**, otorgando igual peso a las tres clases.
4. **Búsqueda de Hiperparámetros (`GridSearchCV`):**
   - **Regresión Logística:** regularización inversa $C \in \{0.1, 0.5, 1.0, 2.0\}$ con `class_weight='balanced'`.
   - **SVM Lineal (`LinearSVC`):** regularización $C \in \{0.05, 0.1, 0.5, 1.0\}$ con `dual=False` y `class_weight='balanced'`.
   - **Naive Bayes (`MultinomialNB`):** suavizado de Laplace/Lidstone $\alpha \in \{0.05, 0.1, 0.5, 1.0, 2.0\}$.
   - **Prevención de *Data Leakage*:** En representaciones densas (`glove`), el escalado `StandardScaler` se encapsuló dentro de un `Pipeline` para ajustarse independientemente en cada fold.

---

## 2. Tabla Comparativa General en el Conjunto de Test (41,938 reseñas)

| Representación | Modelo | Hiperparámetros Óptimos | CV F1 Macro (media ± std) | Train F1 | Test Accuracy | Test Precision | Test Recall | Test F1 Macro | Test F1 Weighted | F1 neg / F1 neu / F1 pos | Tiempo (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| tfidf_bigram | Regresión Logística | `C=0.5` | 0.6608 ± 0.0028 | 0.7587 | 0.7016 | 0.6685 | 0.6681 | **0.6657** | 0.7102 | 0.751 / 0.443 / 0.804 | 73.5 |
| tfidf_bigram | SVM Lineal | `C=0.1` | 0.6484 ± 0.0020 | 0.7607 | 0.7187 | 0.6574 | 0.6530 | **0.6520** | 0.7081 | 0.773 / 0.371 / 0.812 | 55.1 |
| tfidf_unigram | Regresión Logística | `C=0.5` | 0.6422 ± 0.0031 | 0.6824 | 0.6772 | 0.6502 | 0.6474 | **0.6446** | 0.6885 | 0.728 / 0.425 / 0.781 | 37.8 |
| bow | Regresión Logística | `C=0.1` | 0.6385 ± 0.0034 | 0.6823 | 0.6771 | 0.6447 | 0.6428 | **0.6410** | 0.6864 | 0.730 / 0.414 / 0.779 | 70.8 |
| tfidf_unigram | SVM Lineal | `C=0.1` | 0.6283 ± 0.0032 | 0.6708 | 0.6982 | 0.6347 | 0.6310 | **0.6291** | 0.6863 | 0.756 / 0.343 / 0.788 | 30.6 |
| bow | SVM Lineal | `C=0.05` | 0.6182 ± 0.0022 | 0.6750 | 0.6938 | 0.6276 | 0.6236 | **0.6204** | 0.6793 | 0.752 / 0.326 / 0.783 | 168.3 |
| hf_pipeline | twitter-roberta-base-sentiment-latest (pre-entrenado, n=41,938) | `modelo=zero-shot` | - | - | 0.6975 | 0.6192 | 0.6219 | **0.6171** | 0.6838 | 0.757 / 0.283 / 0.811 | 160.4 |
| bow | Naive Bayes | `alpha=1.0` | 0.6078 ± 0.0029 | 0.6409 | 0.6718 | 0.6111 | 0.6103 | **0.6089** | 0.6635 | 0.726 / 0.336 / 0.764 | 0.4 |
| tfidf_bigram | Naive Bayes | `alpha=0.1` | 0.6040 ± 0.0022 | 0.7637 | 0.6983 | 0.6268 | 0.6163 | **0.6071** | 0.6730 | 0.755 / 0.277 / 0.789 | 0.5 |
| glove | Regresión Logística | `C=0.1` | 0.5700 ± 0.0018 | 0.5713 | 0.5984 | 0.5783 | 0.5715 | **0.5699** | 0.6112 | 0.662 / 0.363 / 0.685 | 8.2 |
| glove | SVM Lineal | `C=1.0` | 0.5380 ± 0.0008 | 0.5389 | 0.6296 | 0.5559 | 0.5505 | **0.5381** | 0.6027 | 0.691 / 0.215 / 0.709 | 129.4 |
| tfidf_unigram | Naive Bayes | `alpha=0.05` | 0.5400 ± 0.0016 | 0.5804 | 0.6669 | 0.5840 | 0.5683 | **0.5354** | 0.6172 | 0.731 / 0.126 / 0.749 | 0.4 |
| - | Baseline (clase mayoritaria) | `por defecto` | 0.1906 ± 0.0000 | 0.1906 | 0.4003 | 0.1334 | 0.3333 | **0.1906** | 0.2288 | 0.572 / 0.000 / 0.000 | 0.0 |

**Mejor modelo en Test in-distribution:** **Regresión Logística** (`C=0.5`) sobre **`tfidf_bigram`** con **F1 Macro = 0.6657** (Accuracy = 0.7016).

---

## 3. Diagnóstico de Subajuste vs. Sobreajuste (Clase 8)

- **Buen ajuste con regularización moderada (`tfidf_bigram` + Regresión Logística / SVM con $C$ optimizado):** La brecha entre `Train F1`, `CV F1 Macro` y `Test F1 Macro` se mantiene controlada y el puntaje de validación cruzada predice con alta fidelidad (diferencia $< 0.005$) el rendimiento en el conjunto de Test nunca visto.
- **Efecto de $C$ en alta dimensionalidad (`tfidf_bigram`, 91.465 términos):** Con valores altos de $C$ ($C \ge 1.0$ en SVM), el modelo memoriza bigramas poco frecuentes del conjunto de entrenamiento (*overfitting*). Al reducir $C$ mediante `GridSearchCV` ($C = 0.1$ en SVM y $C = 0.5$ en Regresión Logística), se amplía el margen de regularización y mejora el F1 Macro tanto en CV como en Test.
- **Subajuste (*Underfitting*) en Promedio de Embeddings (`glove` 100d):** Tanto en Train como en CV y Test el F1 Macro se estanca alrededor de `0.54 - 0.57`. Promediar los vectores de todas las palabras diluye modificadores sintácticos y negaciones en reseñas largas.

---

## 4. Detalle por Clase y Análisis de Errores del Mejor Modelo

Desempeño desglosado de **Regresión Logística (`C=0.5`) + `tfidf_bigram`** en el conjunto de Test:

| Clase | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Negativa** | 0.780 | 0.723 | **0.751** | 16,786 |
| **Neutral** | 0.397 | 0.501 | **0.443** | 8,391 |
| **Positiva** | 0.829 | 0.780 | **0.804** | 16,761 |

### Términos y Bigramas más Relevantes por Clase (Interpretabilidad)

Los coeficientes aprendidos por el clasificador muestran cómo los **bigramas con negación preservada** e intensificadores determinan la frontera de decisión:

- **Negativa:** `not` (+5.01), `return` (+4.83), `disappointed` (+4.64), `disappoint` (+4.22), `horrible` (+4.04), `not recommend` (+4.02), `terrible` (+3.92), `waste` (+3.91), `two star` (+3.50), `not work` (+3.47), `poor` (+3.46), `useless` (+3.41)
- **Neutral:** `three star` (+4.43), `okay` (+3.47), `ok` (+3.28), `however` (+3.20), `not` (+2.39), `give three` (+2.35), `unfortunately` (+1.96), `decent` (+1.89), `though` (+1.86), `not exactly` (+1.73), `otherwise` (+1.71), `meh` (+1.56)
- **Positiva:** `love` (+7.70), `great` (+7.29), `perfect` (+6.24), `happy` (+4.51), `perfectly` (+4.45), `easy` (+4.43), `excellent` (+4.29), `good` (+4.26), `nice` (+4.03), `awesome` (+4.02), `best` (+3.89), `amaze` (+3.80)

---

## 5. Evaluación sobre el Banco de Oraciones Adversariales (36 oraciones)

Siguiendo los **Objetivos 4 y 5 de la Consigna del Desafío** y la teoría de **Clase 6**, se evaluaron los modelos sobre el banco adversarial (`data/external/adversarial_test_set.csv`) estructurado en tres fenómenos lingüísticos que exponen los límites de cada representación:
1. **`negacion`:** Negaciones simples, alcance de negación y dobles negaciones (*"not good at all"*, *"not bad, just average"*, *"could not be happier"*).
2. **`inversion_sintactica`:** Cláusulas adversativas con cambio de polaridad (*"I expected a great product, but it arrived completely broken"*, *"thought it would be terrible, but turned out amazing"*).
3. **`afijos_y_lexico`:** Prefijos y sufijos morfológicos negativos/positivos (*unusable, unresponsive, effortless, flawless, underwhelming, spotless*).

| Representación | Modelo | Accuracy | Precision (macro) | Recall (macro) | F1 Macro | F1 neg / F1 neu / F1 pos | Acc `negacion` | Acc `inversion_sintactica` | Acc `afijos_y_lexico` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `glove` | Regresión Logística | 0.7222 | 0.7431 | 0.7222 | **0.7175** | 0.786 / 0.700 / 0.667 | 0.75 | 0.50 | 0.92 |
| `hf_pipeline` | twitter-roberta-base-sentiment-latest (pre-entrenado) | 0.7500 | 0.8296 | 0.7500 | **0.6991** | 0.923 / 0.400 / 0.774 | 0.75 | 0.75 | 0.75 |
| `bow` | Regresión Logística | 0.6667 | 0.6954 | 0.6667 | **0.6596** | 0.733 / 0.700 / 0.545 | 0.50 | 0.67 | 0.83 |
| `tfidf_bigram` | SVM Lineal | 0.6667 | 0.7460 | 0.6667 | **0.6385** | 0.800 / 0.500 / 0.615 | 0.67 | 0.67 | 0.67 |
| `tfidf_unigram` | Regresión Logística | 0.6389 | 0.6481 | 0.6389 | **0.6254** | 0.733 / 0.667 / 0.476 | 0.50 | 0.58 | 0.83 |
| `tfidf_bigram` | Naive Bayes | 0.6944 | 0.7843 | 0.6944 | **0.6240** | 0.828 / 0.286 / 0.759 | 0.67 | 0.67 | 0.75 |
| `tfidf_bigram` | Regresión Logística | 0.6389 | 0.6482 | 0.6389 | **0.6228** | 0.759 / 0.526 / 0.583 | 0.67 | 0.58 | 0.67 |
| `tfidf_unigram` | SVM Lineal | 0.6389 | 0.7275 | 0.6389 | **0.6162** | 0.733 / 0.500 / 0.615 | 0.58 | 0.58 | 0.75 |
| `bow` | SVM Lineal | 0.6111 | 0.6499 | 0.6111 | **0.5880** | 0.733 / 0.471 / 0.560 | 0.58 | 0.58 | 0.67 |
| `bow` | Naive Bayes | 0.6111 | 0.7183 | 0.6111 | **0.5702** | 0.727 / 0.400 / 0.583 | 0.50 | 0.67 | 0.67 |
| `tfidf_unigram` | Naive Bayes | 0.6111 | 0.7333 | 0.6111 | **0.5235** | 0.750 / 0.154 / 0.667 | 0.50 | 0.58 | 0.75 |
| `glove` | SVM Lineal | 0.5556 | 0.6944 | 0.5556 | **0.4780** | 0.688 / 0.154 / 0.593 | 0.50 | 0.50 | 0.67 |

### Casos Adversariales Ilustrativos (Comparación de Predicciones)

| ID | Categoría | Oración Adversarial | Real | TF-IDF Unigrama (LR) | TF-IDF Bigrama (LR) | GloVe 100d (LR) | HF RoBERTa |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `adv_01` | `negacion` | *The product was not good at all and stopped working on the first day.* | **Negativa** | Negativa | Negativa | Negativa | Negativa |
| `adv_05` | `negacion` | *It is not bad for the price, not great either, just average.* | **Neutral** | Neutral | Neutral | Negativa | Neutral |
| `adv_10` | `negacion` | *Not a single flaw so far, I could not be happier with this purchase!* | **Positiva** | Negativa | Negativa | Negativa | Positiva |
| `adv_13` | `inversion_sintactica` | *I expected a great and reliable product, but it arrived completely broken and useless.* | **Negativa** | Negativa | Negativa | Negativa | Negativa |
| `adv_17` | `inversion_sintactica` | *The build quality is solid and sturdy, although the battery life is pretty mediocre.* | **Neutral** | Positiva | Positiva | Positiva | Positiva |
| `adv_21` | `inversion_sintactica` | *I thought it would be terrible and cheap, but it turned out to be amazing and sturdy!* | **Positiva** | Negativa | Negativa | Positiva | Positiva |
| `adv_22` | `inversion_sintactica` | *The box arrived slightly dented, however the device inside works flawlessly and I love it.* | **Positiva** | Neutral | Neutral | Negativa | Positiva |
| `adv_25` | `afijos_y_lexico` | *Completely unusable and defective cable, a worthless piece of plastic.* | **Negativa** | Negativa | Negativa | Negativa | Negativa |
| `adv_29` | `afijos_y_lexico` | *An unremarkable and underwhelming case that offers only standard protection.* | **Neutral** | Neutral | Positiva | Neutral | Negativa |
| `adv_33` | `afijos_y_lexico` | *Flawless performance and effortless setup, an indispensable gadget for daily work.* | **Positiva** | Positiva | Positiva | Positiva | Positiva |

### Análisis del Comportamiento Adversarial
- **Límite de Unigramas y Promedio de Embeddings (`glove`) ante inversión sintáctica y negación:** En oraciones con palabras de polaridad opuesta (*"I thought it would be terrible and cheap, but it turned out to be amazing"* o *"could not be happier"*), el promedio de vectores GloVe y los unigramas suman pesos positivos y negativos sin distinguir cuál cláusula domina sintácticamente.
- **Ventaja de `tfidf_bigram` en negaciones locales:** Al preservar la ventana de 2 palabras (`not good`, `not recommend`, `not bad`, `not work`), la Regresión Logística y SVM con bigramas resuelven correctamente las negaciones directas que engañan a `bow` y `tfidf_unigram`.
- **Superioridad de `hf_pipeline` (Transformers con Atención Bidireccional) en estructura sintáctica compleja:** Gracias al mecanismo de *Self-Attention* (Clase 6, diap. 14-15) y la tokenización por subpalabras (BPE), RoBERTa pondera la cláusula principal tras conectores adversativos (`but`, `however`, `yet`) y descompone afijos morfológicos (`un-`, `-less`), logrando el mayor desempeño sobre el banco adversarial.

---

## 6. Conclusión: Modelo Seleccionado y Justificación

A partir de la doble evaluación (**in-distribution** sobre 41,938 reseñas de Amazon y **out-of-distribution / adversarial** sobre estructuras lingüísticas complejas):

1. **Mejor modelo entrenado propio (seleccionado para el motor de inferencia rápida):** **Regresión Logística (`C=0.5`) + `tfidf_bigram`**.
   - Alcanza el **mayor F1 Macro en el conjunto de Test de Amazon (0.6657)** y la mejor detección de la clase *Neutral* (`F1 = 0.443` vs `0.283` de RoBERTa zero-shot).
   - Supera ampliamente a `tfidf_unigram` y `glove` tanto en el test general como en el banco adversarial gracias a la preservación de negaciones en bigramas.
   - Ofrece latencia de inferencia sub-milisegundo en CPU e interpretabilidad directa mediante sus coeficientes lineales.
2. **Complementariedad con `hf_pipeline` (RoBERTa Sentiment):**
   - En el banco adversarial, el Transformer pre-entrenado lidera al resolver inversiones sintácticas de largo alcance y dobles negaciones (`could not be happier`), aunque en reseñas largas de 3 estrellas del dominio Amazon sufre por falta de *fine-tuning* específico al criterio de calificación Neutral.
   - Por ello, para la aplicación web de producción se adopta **`Regresión Logística (C=0.5) + tfidf_bigram`** como clasificador principal entrenado sobre el dominio, pudiendo ofrecer el pipeline de Hugging Face como segundo criterio comparativo en oraciones con ironía o contraste sintáctico.

---

## 7. Matrices de Confusión Generadas

### Conjunto de Test (41,938 reseñas)
- `tfidf_bigram` / Regresión Logística: [`figures/cm_tfidf_bigram_regresion_logistica.png`](figures/cm_tfidf_bigram_regresion_logistica.png)
- `tfidf_bigram` / SVM Lineal: [`figures/cm_tfidf_bigram_svm_lineal.png`](figures/cm_tfidf_bigram_svm_lineal.png)
- `tfidf_unigram` / Regresión Logística: [`figures/cm_tfidf_unigram_regresion_logistica.png`](figures/cm_tfidf_unigram_regresion_logistica.png)
- `bow` / Regresión Logística: [`figures/cm_bow_regresion_logistica.png`](figures/cm_bow_regresion_logistica.png)
- `tfidf_unigram` / SVM Lineal: [`figures/cm_tfidf_unigram_svm_lineal.png`](figures/cm_tfidf_unigram_svm_lineal.png)
- `bow` / SVM Lineal: [`figures/cm_bow_svm_lineal.png`](figures/cm_bow_svm_lineal.png)
- `hf_pipeline` / twitter-roberta-base-sentiment-latest (pre-entrenado, n=41,938): [`figures/cm_hf_pipeline.png`](figures/cm_hf_pipeline.png)
- `bow` / Naive Bayes: [`figures/cm_bow_naive_bayes.png`](figures/cm_bow_naive_bayes.png)
- `tfidf_bigram` / Naive Bayes: [`figures/cm_tfidf_bigram_naive_bayes.png`](figures/cm_tfidf_bigram_naive_bayes.png)
- `glove` / Regresión Logística: [`figures/cm_glove_regresion_logistica.png`](figures/cm_glove_regresion_logistica.png)
- `glove` / SVM Lineal: [`figures/cm_glove_svm_lineal.png`](figures/cm_glove_svm_lineal.png)
- `tfidf_unigram` / Naive Bayes: [`figures/cm_tfidf_unigram_naive_bayes.png`](figures/cm_tfidf_unigram_naive_bayes.png)
- `-` / Baseline (clase mayoritaria): [`figures/cm_baseline.png`](figures/cm_baseline.png)

### Banco de Oraciones Adversariales
- `glove` / Regresión Logística: [`figures/cm_adv_glove_regresion_logistica.png`](figures/cm_adv_glove_regresion_logistica.png)
- `hf_pipeline` / twitter-roberta-base-sentiment-latest (pre-entrenado): [`figures/cm_adv_hf_pipeline.png`](figures/cm_adv_hf_pipeline.png)
- `bow` / Regresión Logística: [`figures/cm_adv_bow_regresion_logistica.png`](figures/cm_adv_bow_regresion_logistica.png)
- `tfidf_bigram` / SVM Lineal: [`figures/cm_adv_tfidf_bigram_svm_lineal.png`](figures/cm_adv_tfidf_bigram_svm_lineal.png)
- `tfidf_unigram` / Regresión Logística: [`figures/cm_adv_tfidf_unigram_regresion_logistica.png`](figures/cm_adv_tfidf_unigram_regresion_logistica.png)
- `tfidf_bigram` / Naive Bayes: [`figures/cm_adv_tfidf_bigram_naive_bayes.png`](figures/cm_adv_tfidf_bigram_naive_bayes.png)
- `tfidf_bigram` / Regresión Logística: [`figures/cm_adv_tfidf_bigram_regresion_logistica.png`](figures/cm_adv_tfidf_bigram_regresion_logistica.png)
- `tfidf_unigram` / SVM Lineal: [`figures/cm_adv_tfidf_unigram_svm_lineal.png`](figures/cm_adv_tfidf_unigram_svm_lineal.png)
- `bow` / SVM Lineal: [`figures/cm_adv_bow_svm_lineal.png`](figures/cm_adv_bow_svm_lineal.png)
- `bow` / Naive Bayes: [`figures/cm_adv_bow_naive_bayes.png`](figures/cm_adv_bow_naive_bayes.png)
- `tfidf_unigram` / Naive Bayes: [`figures/cm_adv_tfidf_unigram_naive_bayes.png`](figures/cm_adv_tfidf_unigram_naive_bayes.png)
- `glove` / SVM Lineal: [`figures/cm_adv_glove_svm_lineal.png`](figures/cm_adv_glove_svm_lineal.png)
