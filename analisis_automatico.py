import pandas as pd
import numpy as np
import re
import spacy
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from typing import List
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances
from umap import UMAP
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from bertopic.representation import MaximalMarginalRelevance
from wordcloud import WordCloud
import base64
from io import BytesIO
import sys

if len(sys.argv) < 3:
    print("\n ERROR: Falta de parametros")
    print("----------------------------------------------------------------")
    print("Ejemplo de uso:")
    print('  python analisis_automatico.py <nombre_csv> <columna_texto>')
    print("----------------------------------------------------------------\n")
    sys.exit(1)

ARCHIVO_EXCEL = sys.argv[1]
COL_TEXTO = sys.argv[2]
IDIOMA_SPACY = "es_core_news_lg"

# PREPROCESAMIENTO (NLP)
class NLPProcessor:
    def __init__(self, model_name: str):
        print(f"Modelo NLP: {model_name}")
        try:
            self.nlp = spacy.load(model_name, disable=["ner", "parser"])
            self.nlp.max_length = 2000000
        except OSError:
            raise OSError(f"Modelo no encontrado. Ejecuta: python -m spacy download {model_name}")

    def clean_and_process(self, df: pd.DataFrame, text_col: str) -> pd.DataFrame:
        print("Procesando textos (Limpieza y Lematización)")
        
        def basic_clean(text):
            if not isinstance(text, str): return ""
            text = text.lower()
            text = re.sub(r'http\S+', '', text)
            text = re.sub(r'\s+', ' ', text).strip()
            return text

        clean_texts = df[text_col].apply(basic_clean).tolist()
        lemmas_list = []
        
        for doc in self.nlp.pipe(clean_texts, batch_size=50):
            lemmas = [token.lemma_ for token in doc if not (token.is_stop or token.is_punct or token.is_space or token.like_num or token.like_url) and len(token.text) > 2]
            lemmas_list.append(" ".join(lemmas))

        df['lemmas_str'] = lemmas_list
        return df

    def get_ngrams(self, df: pd.DataFrame, n: int = 2, top_n: int = 10):
        label = "Bigramas" if n == 2 else "Trigramas"
        try:
            c_vec = CountVectorizer(ngram_range=(n, n), min_df=2)
            ngrams = c_vec.fit_transform(df['lemmas_str'])
            count_values = ngrams.sum(axis=0).A1

            vocab = c_vec.vocabulary_
            
            ngram_freq = pd.DataFrame(sorted([(count_values[i], k) for k, i in vocab.items()], reverse=True))
            ngram_freq.columns = ["frecuencia", "ngram"]
            return ngram_freq.head(top_n)
        except ValueError:
            print(f"Datos insuficientes para {label}.")
            return pd.DataFrame()


# MODELADO DE TOPICOS
class TopicModeler:
    def __init__(self):
        self.embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.topic_model = None
        self.topics = None

    def _find_optimal_k(self, embeddings, min_k=2, max_k=9):
        # Calcula el número óptimo de clústers usando Silhouette Score (Simulando decisión automática)
        reduced_data = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42).fit_transform(embeddings)
        
        scores = []
        k_range = range(min_k, min(max_k, len(embeddings)//2)) 
        
        if len(k_range) == 0: return 3 
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, n_init=5, random_state=42)
            labels = kmeans.fit_predict(reduced_data)
            score = silhouette_score(reduced_data, labels)
            scores.append(score)
            
        best_k = k_range[np.argmax(scores)]
        print(f"Número óptimo: {best_k} Tópicos.")
        return best_k
    
    def calculate_outliers(self, df_processed, threshold_percentile=90):
        topic_centroids = self.topic_model.topic_embeddings_
        
        distances = []
        for i, topic in enumerate(self.topics):
            centroid = topic_centroids[topic]
            doc_vec = self.embeddings[i]
            # Distancia coseno (1 - similitud)
            dist = pairwise_distances([doc_vec], [centroid], metric='cosine')[0][0]
            distances.append(dist)
            
        df_processed['distance_to_centroid'] = distances
        
        limit = np.percentile(distances, threshold_percentile)
        outliers_df = df_processed[df_processed['distance_to_centroid'] > limit].sort_values(by='distance_to_centroid', ascending=False)
        return outliers_df.head(10)
    
    def run_pipeline(self, docs: List[str]):
        # Embeddings
        print(f"VECTORIZANDO {len(docs)} filas")
        self.embeddings = self.embedding_model.encode(docs, show_progress_bar=True)
        
        # K óptimo
        optimal_k = self._find_optimal_k(self.embeddings)
        
        # Reducción para Visualización (2D)
        umap_viz = UMAP(n_neighbors=15, n_components=2, min_dist=0.1, metric='cosine', random_state=42)
        coords_2d = umap_viz.fit_transform(self.embeddings)
        
        # Clustering y Extracción de Tópicos
        cluster_model = KMeans(n_clusters=optimal_k, n_init=10, random_state=42)
        
        # MMR 
        representation_model = MaximalMarginalRelevance(diversity=0.6)

        self.topic_model = BERTopic(
            embedding_model=self.embedding_model,
            hdbscan_model=cluster_model,
            representation_model=representation_model,
            language="multilingual",
            calculate_probabilities=False,
            verbose=True
        )
        
        topics, _ = self.topic_model.fit_transform(docs, self.embeddings)
        self.topics = topics
        
        return coords_2d, self.topic_model.get_topic_info(), optimal_k


# VISUALIZACIÓN & REPORTE WEB
class ReportGenerator:
    def __init__(self, output_file=str):
        self.output_file = output_file
        self.colors = px.colors.qualitative.Safe 
        self.head = """
        <head>
            <meta charset="utf-8">
            <title>Dashboard de Análisis de Datos</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body { font-family: 'Segoe UI', sans-serif; background: #f0f2f5; margin: 0; padding: 20px; color: #333; }
                .container { max-width: 1300px; margin: 0 auto; }
                h1 { text-align: center; color: #1a237e; margin-bottom: 10px; }
                .subtitle { text-align: center; color: #666; margin-bottom: 40px; }
                .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
                .card { background: white; padding: 20px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); }
                .full-width { grid-column: span 2; }
                h2 { color: #2c3e50; border-bottom: 2px solid #e0e0e0; padding-bottom: 10px; font-size: 1.2em; margin-top: 0; }
                .img-container { text-align: center; }
                img { max-width: 100%; height: auto; border-radius: 8px; }
                .footer { text-align: center; margin-top: 40px; color: #999; font-size: 0.8em; }
            </style>
        </head>
        """

    def create_scatter(self, df, text_col):
        df['topic_str'] = df['topic_name'].astype(str)
        fig = px.scatter(
            df, x='x', y='y', color='topic_str',
            hover_data=[text_col],
            color_discrete_sequence=self.colors,
            template="plotly_white",
            height=500
        )
        fig.update_layout(margin=dict(l=0,r=0,t=0,b=0), legend_title="Tópicos")
        return self._fig_to_html(fig)

    def create_bars(self, topic_model, n_topics):
        # Top 10 palabras por topico
        topic_info = topic_model.get_topic_info().head(n_topics)
        fig = go.Figure()
        
        for i, row in topic_info.iterrows():
            tid = row['Topic']
            words_scores = topic_model.get_topic(tid)[:10] 
            if not words_scores: continue
            
            words = [w[0] for w in words_scores][::-1] 
            scores = [w[1] for w in words_scores][::-1]
            
            fig.add_trace(go.Bar(
                name=row['Name'], y=words, x=scores, orientation='h'
            ))

        fig.update_layout(title="Top 10 Palabras Clave por Tópico", barmode='group', template="plotly_white", height=500)
        return self._fig_to_html(fig)

    def create_wordcloud(self, text_list):
        text = " ".join(text_list)
        wc = WordCloud(width=800, height=400, background_color='white', colormap='viridis', max_words=100).generate(text)
        
        img = BytesIO()
        wc.to_image().save(img, format='PNG')
        encoded = base64.b64encode(img.getvalue()).decode()
        return f'<img src="data:image/png;base64,{encoded}">'

    def create_ngrams_plot(self, df_ngrams, title):
        fig = px.bar(df_ngrams, x='frecuencia', y='ngram', orientation='h', 
                     title=title, color_discrete_sequence=['#009688'])
        fig.update_layout(yaxis=dict(autorange="reversed"), template="plotly_white", height=350, margin=dict(l=0,r=0,t=40,b=0))
        return self._fig_to_html(fig)
    
    def create_doc_gallery(self, topic_model, topic_info):
        html = "<div class='grid'>"
        
        for _, row in topic_info.head(10).iterrows():
            topic_id = row['Topic']
            name = row['Name']
            # Documentos representativos
            docs = topic_model.get_representative_docs(topic_id)
            
            html += f"""
            <div class="card">
                <h3>{name}</h3>
                <div class="doc-container">
            """
            for doc in docs:
                html += f'<div class="doc-item"><span class="doc-badge"> </span>{doc}</div>'
            html += "</div></div>"
            
        html += "</div>"
        return html
    
    def create_outliers_section(self, outliers_df, text_col):
        html = """
        <div class="card full-width">
            </h2>
            <div class="doc-container">
        """
        for i, row in outliers_df.iterrows():
            dist = round(row['distance_to_centroid'], 3)
            txt = row[text_col]
            html += f"""
            <div class="doc-item outlier-item">
                <b>[Distancia: {dist}]</b><br>
                {txt}
            </div>
            """
        html += "</div></div>"
        return html
    
    def _fig_to_html(self, fig):
        return pio.to_html(fig, full_html=False, include_plotlyjs=False)

    def generate(self, viz_data, doc_gallery_html, outliers_html):
        body = f"""
        <body>
            <div class="container">
                <h1>Dashboard de Análisis de {ARCHIVO_EXCEL}</h1>
                
                <div class="grid">
                    <div class="card full-width">
                        <h2>Distribución Semántica</h2>
                        {viz_data['scatter']}
                    </div>

                    <div class="card full-width">
                        <h2>Palabras Clave y Temáticas</h2>

                         {viz_data['bars']}
                    </div>

                    <div class="card">

                        {viz_data['bigrams']}
                    </div>
                    <div class="card">
                        {viz_data['trigrams']}
                    </div>

                    <div class="card full-width">
                        <h2>Nube de Palabras Global</h2>
                        <div class="img-container">
                            {viz_data['wordcloud']}
                        </div>
                    </div>
                    
                    <div class="card full-width">
                        <h2> Documentos Representativos por Tópico</h2>
                        {doc_gallery_html}
                    </div>
                    <div class="card full-width">
                        <h2> Outliers</h2>
                        {outliers_html}
                    </div>
                </div>
                
            </div>
        </body>
        """
        full_html = f"<!DOCTYPE html><html>{self.head}{body}</html>"
        with open(self.output_file, "w", encoding="utf-8") as f:
            f.write(full_html)
        print(f"\nDASHBOARD ACTUALIZADO: {self.output_file}")

def main():
    # Cargar datos y NLP
    try:
        archivo = ARCHIVO_EXCEL + ".csv"
        df = pd.read_csv(archivo)
        if COL_TEXTO not in df.columns:
            raise ValueError("Columna no encontrada.")
    except Exception as e:
        print(f"Error archivo: {e}"); return

    nlp = NLPProcessor(IDIOMA_SPACY)
    df_processed = nlp.clean_and_process(df, COL_TEXTO)
    
    # Generar N-Gramas
    df_bigrams = nlp.get_ngrams(df_processed, n=2, top_n=10)
    df_trigrams = nlp.get_ngrams(df_processed, n=3, top_n=10)

    # Modelado topicos
    modeler = TopicModeler()
    coords, topic_info, k_detected = modeler.run_pipeline(df_processed['lemmas_str'].tolist())
    
    df_processed['x'] = coords[:, 0]
    df_processed['y'] = coords[:, 1]
    df_processed['topic'] = modeler.topics
    topic_map = dict(zip(topic_info['Topic'], topic_info['Name']))
    df_processed['topic_name'] = df_processed['topic'].map(topic_map)

    df_processed_with_original = df.copy() 
    df_processed_with_original['distance_to_centroid'] = 0.0 
    df_processed_with_original['topic_name'] = df_processed['topic_name']
    
    outliers_df = modeler.calculate_outliers(df_processed_with_original, threshold_percentile=90)
    
    # Dashboard
    name = "Dashboard_Analizador_"+ ARCHIVO_EXCEL + ".html"
    reporter = ReportGenerator(name)
    
    doc_gallery = reporter.create_doc_gallery(modeler.topic_model, topic_info)
    outliers_html = reporter.create_outliers_section(outliers_df, COL_TEXTO)
    
    viz_data = {
        'scatter': reporter.create_scatter(df_processed, COL_TEXTO),
        'bars': reporter.create_bars(modeler.topic_model, k_detected),
        'bigrams': reporter.create_ngrams_plot(df_bigrams, "Top 10 Bigramas"),
        'trigrams': reporter.create_ngrams_plot(df_trigrams, "Top 10 Trigramas"),
        'wordcloud': reporter.create_wordcloud(df_processed['lemmas_str'].tolist())
    }
    
    reporter.generate(viz_data, doc_gallery, outliers_html)

if __name__ == "__main__":
    main()
        