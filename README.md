
# Pipeline Analizador Automatico

Un pipeline robusto para análisis de datos, NLP y modelado de tópicos diseñado para transformar archivos Excel con texto crudo multilingüe en un dashboard HTML interactivo.

Este proyecto implementa una arquitectura modular en Python que combina BERTopic, K-Means, UMAP y Spacy para descubrir patrones semánticos, detectar outliers y generar visualizaciones avanzadas.

## Características Principales

* **Entradas del sistema:** Ejecución paramétrica desde línea de comandos.
* **NLP Avanzado:** Limpieza, tokenización y lematización con `Spacy`.
* **Clusterización Híbrida:** Usa `BERTopic` forzando `K-Means` para estabilidad, con detección automática del número óptimo de tópicos ($k$) basada en *Silhouette Score*.
* **Ablación Semántica (MMR):** Diversificación de palabras clave para evitar redundancia en la descripción de tópicos.
* **Detección de Outliers:** Identificación de textos anómalos (Tópico -1) mediante cálculo de distancia coseno al centroide (Umbral: Media + 1.5 Desviación Estándar).
* **Dashboard:** Genera un archivo HTML autocontenido con gráficas interactivas, nubes de palabras y galerías de documentos.

## Uso

El script se ejecuta desde la terminal pasando 2 argumentos obligatorios:

1.  Nombre del archivo CSV.
2.  Nombre de la columna a analizar.

### Sintaxis

```bash
python analisis_automatico.py <nombre_csv> <columna_texto>
```

### Ejemplo

```bash
python analisis_automatico.py "encuesta_clientes" "Comentarios"
```

Al finalizar, el script generará un archivo `Dashboard_Analizador_<nombre_csv>.html` en la misma carpeta.

## Estructura del Código

El algoritmo sigue la siguiente estructura para garantizar mantenibilidad:

| Clase | Responsabilidad |
|-------|-----------------|
| **`NLPProcessor`** | Carga modelos de Spacy, limpieza regex, eliminación de stopwords y lematización por lotes (`nlp.pipe`). Generación de N-Gramas. |
| **`TopicModeler`** | Cerebro del análisis. Gestiona Embeddings (`SentenceTransformers`), reducción dimensional (`UMAP`), Clustering (`K-Means`), Ablación (`MMR`) y cálculo matemático de Outliers. |
| **`ReportGenerator`** | Motor de renderizado. Convierte figuras de `Plotly` y `WordCloud` en un reporte HTML estático con estilos CSS. |

## Visualizaciones Generadas

El dashboard resultante incluye:

1.  **Mapa Semántico (Scatter Plot):** Proyección 2D interactiva donde la cercanía representa similitud semántica.
2.  **Barras de Tópicos Diversificados:** Palabras clave principales aplicando *MMR*.
3.  **Análisis de N-Gramas:** Bigramas y Trigramas más frecuentes.
4.  **Galería de Documentos:** Muestra los textos más representativos de cada clúster.
5.  **Sección de Outliers:** Tabla dedicada a los casos atípicos detectados estadísticamente, con análisis de sus características léxicas.

## Requisitos

````
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
spacy>=3.0.0
plotly>=5.0.0
bertopic>=0.15.0
sentence-transformers>=2.2.0
umap-learn>=0.5.0
wordcloud>=1.8.0
matplotlib>=3.5.0
openpyxl>=3.0.0
````
