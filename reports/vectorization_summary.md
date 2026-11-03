# Resumen de Representaciones y Vectorización de Texto

**Proyecto:** Desafío Taller II - Modelo de Análisis de Sentimiento (Strata)  
**Autor:** Alvaro Ybañez  
**Partición:** 167,751 reseñas en Train (80%) y 41,938 en Test (20%) estratificadas (seed=42).

---

## 📊 Comparativa de Tamaños de Vocabulario y Dimensiones

| Enfoque de Representación | Tamaño de Vocabulario | Dimensiones | Shape Train | Shape Test | Notas / Densidad |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **bow** | 12,298 | 12,298 | `(167751, 12298)` | `(41938, 12298)` | min_df=5, densidad=0.1217% |
| **tfidf_unigram** | 12,298 | 12,298 | `(167751, 12298)` | `(41938, 12298)` | min_df=5, densidad=0.1217% |
| **tfidf_bigram** | 91,465 | 91,465 | `(167751, 91465)` | `(41938, 91465)` | min_df=5, densidad=0.0257% |
| **embeddings_glove_100d** | 400,000 | 100 | `(167751, 100)` | `(41938, 100)` | cobertura de vocabulario: 86.7%, embeddings 100d promediados |
| **hf_pipeline (twitter-roberta-base-sentiment-latest)** | 50,265 | 768 | `(167,751, 512)` | `-` | Subpalabras (BPE); media=42.7 tokens, truncadas(>512)=0.02% |

---

## 📌 Conclusiones y Decisiones de Modelado
1. **Partición sin fuga de información:** Todos los vectorizadores se ajustaron (`fit`) exclusivamente con el conjunto de Train.
2. **Eficiencia en memoria:** Las matrices BoW y TF-IDF se almacenaron en formato disperso comprimido `.npz` (`scipy.sparse`), reduciendo el uso de disco de varios gigabytes a apenas megabytes.
3. **Léxico y Embeddings:** GloVe 100d ofrece cobertura semántica global previa al entrenamiento, mientras que BoW y TF-IDF capturan términos específicos del dominio del corpus con un umbral `min_df=5`.
4. **Pipeline Hugging Face:** El tokenizador de subpalabras maneja palabras fuera de vocabulario dividiéndolas en fragmentos conocidos y define una longitud máxima de 512 tokens para la etapa de inferencia con modelos basados en Transformers.
