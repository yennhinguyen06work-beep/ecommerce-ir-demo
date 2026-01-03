import re
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

st.set_page_config(page_title="E-commerce IR Demo", layout="wide")

def tokenize_bm25(text: str):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()

@st.cache_resource
def load_system():
    df = pd.read_csv("dataset_clean.csv")
    doc_embeddings = np.load("doc_embeddings.npy")

    corpus = df["product_text_norm"].astype(str).tolist()
    tokenized_corpus = [tokenize_bm25(d) for d in corpus]
    bm25 = BM25Okapi(tokenized_corpus, k1=1.5, b=0.75)

    bert = SentenceTransformer("all-MiniLM-L6-v2")
    return df, doc_embeddings, bm25, bert

df, doc_embeddings, bm25, bert = load_system()

st.title("🔎 E-commerce Search (BM25 → BERT rerank)")

query = st.text_input("Search product")
run = st.button("Search")

top_k_final = st.slider("Top-K results", 5, 30, 10)
top_k_bm25 = st.slider("BM25 candidates", 20, 200, 50)

if run and query.strip():
    q_tokens = tokenize_bm25(query)
    bm25_scores = bm25.get_scores(q_tokens)
    top_ids = np.argsort(bm25_scores)[::-1][:top_k_bm25]

    q_emb = bert.encode(query, normalize_embeddings=True)
    cand_embs = doc_embeddings[top_ids]
    bert_scores = cand_embs @ q_emb

    rerank_order = np.argsort(bert_scores)[::-1][:top_k_final]
    final_ids = top_ids[rerank_order]
    final_scores = bert_scores[rerank_order]

    for rank, (doc_id, score) in enumerate(zip(final_ids, final_scores), start=1):
        row = df.iloc[int(doc_id)]
        st.markdown(f"### {rank}. {row.get('product_name','(no name)')}")
        st.write(row.get("about_product", ""))
        st.caption(f"BERT score: {float(score):.4f}")
        st.divider()
