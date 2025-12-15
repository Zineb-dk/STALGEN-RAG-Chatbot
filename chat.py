import os
from pathlib import Path
import numpy as np
import streamlit as st
from streamlit_float import *
import ollama

DOC_PATH = Path("STALGEN_clean_source.txt")  
EMBED_MODEL = "nomic-embed-text" 
LLM_MODEL = "qwen3:8b"

class OllamaRAG:
    def __init__(self, doc_path: Path):
        self.doc_path = doc_path

        # 1) Load + chunk document
        self.documents = self._load_and_chunk_document(doc_path)

        # 2) Compute all embeddings using Ollama
        self.doc_embeddings = self._compute_document_embeddings()

        self.system_prompt = (
            "Tu es un assistant basé uniquement sur le document STALGEN. "
            "Si l'information n'existe pas dans le document, tu dis que tu ne sais pas."
        )

    def _load_and_chunk_document(self, path: Path, chunk=800, overlap=200):
        text = path.read_text(encoding="utf-8")
        chunks = []

        start = 0
        while start < len(text):
            end = start + chunk
            chunks.append(text[start:end].strip())
            start = end - overlap

        return [c for c in chunks if len(c) > 20]


    def _embed(self, text: str) -> np.ndarray:
        resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
        return np.array(resp["embedding"], dtype="float32")

    def _compute_document_embeddings(self):
        return np.vstack([self._embed(doc) for doc in self.documents])

    def search(self, query: str, top_k=3):
        query_emb = self._embed(query)

        scores = np.dot(self.doc_embeddings, query_emb)
        best_idx = scores.argsort()[::-1][:top_k]

        return [
            {
                "document_index": int(i),
                "score": float(scores[i]),
                "content": self.documents[i]
            }
            for i in best_idx
        ]


    def build_prompt(self, question: str, retrieved, chat_history):
        history_text = "\n".join(
            [f"{'Utilisateur' if m['role']=='user' else 'Assistant'} : {m['content']}"
             for m in chat_history[-6:]]
        )

        context = ""
        for i, p in enumerate(retrieved):
            context += f"[DOC {i+1}] {p['content']}\n\n"

        return (
            f"{self.system_prompt}\n\n"
            "=== CONTEXTE FOURNI ===\n"
            f"{context}\n\n"
            "=== HISTORIQUE ===\n"
            f"{history_text}\n\n"
            "=== QUESTION ===\n"
            f"{question}\n\n"
            "Réponse :"
        )

    def rag_answer(self, question: str, chat_history):
        retrieved = self.search(question, top_k=3)
        prompt = self.build_prompt(question, retrieved, chat_history)

        try:
            resp = ollama.chat(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ]
            )
            answer = resp["message"]["content"]

        except Exception as e:
            answer = f"Erreur Ollama : {e}"

        return retrieved, answer


def init_state():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "rag" not in st.session_state:
        st.session_state.rag = OllamaRAG(DOC_PATH)


def main():
    st.set_page_config(page_title="STALGEN RAG Chatbot", page_icon="🤖", layout="wide")

    float_init()

    st.markdown("<h1 style='text-align:center;'>STALGEN RAG Chatbot</h1>", unsafe_allow_html=True)

    init_state()
    rag: OllamaRAG = st.session_state.rag

    # Display history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Footer input
    footer = st.container()
    with footer:
        user_query = st.chat_input("Pose ta question sur le projet STALGEN...")

    footer.float("bottom:0;height:70px;")

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Analyse du document..."):
                retrieved, answer = rag.rag_answer(user_query, st.session_state.chat_history)
                st.markdown(answer)

                with st.expander("📚 Passages utilisés (RAG)"):
                    for i, p in enumerate(retrieved):
                        st.markdown(f"**DOC {i+1} — score={p['score']:.3f}**")
                        st.markdown(p["content"])
                        st.write("---")

        st.session_state.chat_history.append({"role": "assistant", "content": answer})

    # Sidebar
    st.sidebar.header("Options")
    if st.sidebar.button("🔄 Réinitialiser la conversation"):
        st.session_state.chat_history = []
        st.experimental_rerun()


if __name__ == "__main__":
    main()
