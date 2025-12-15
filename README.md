# STALGEN RAG Chatbot

## Overview

The **STALGEN RAG Chatbot** is a local Retrieval-Augmented Generation (RAG) application designed to answer questions strictly based on the content of the *STALGEN* project documentation.

The system combines semantic search over document embeddings with a locally hosted large language model (LLM) to produce grounded, traceable, and document-faithful answers. If the requested information does not exist in the source document, the system explicitly indicates that it cannot answer.

This project targets academic, industrial, and engineering use cases where data privacy, explainability, and strict source control are required.

---

## Design Principles

- **Source-grounded responses**  
  Answers are generated exclusively from retrieved document segments.

- **Local execution**  
  All embeddings and generations run locally via Ollama. No external APIs or cloud services are required.

- **Traceability and transparency**  
  The document passages used to generate each answer are exposed to the user.

- **Deterministic retrieval**  
  Vector similarity is computed using dot-product scoring for consistent results.

---

## System Architecture

The application implements a standard Retrieval-Augmented Generation workflow:

1. Document ingestion and chunking
2. Embedding generation using a local embedding model
3. Vector similarity search at query time
4. Prompt construction using retrieved context and conversation history
5. Answer generation using a local large language model
6. Visualization through a Streamlit-based chat interface

---

## Project Structure

```

STALGEN_LLM/
├── chat.py
├── STALGEN_clean_source.txt
├── requirements.txt
└── README.md

````

### File Descriptions

- **chat.py**  
  Main application file implementing document loading, embedding computation, retrieval logic, prompt construction, and the Streamlit user interface.

- **STALGEN_clean_source.txt**  
  Cleaned and preprocessed reference document used as the exclusive knowledge source.

- **requirements.txt**  
  Python dependencies required to run the application.

---

## Technology Stack

- Python 3.10+
- Streamlit (web-based user interface)
- Ollama (local model serving)
- nomic-embed-text (text embedding model)
- qwen3:8b (large language model)

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-organization/STALGEN-RAG-Chatbot.git
cd STALGEN-RAG-Chatbot
````

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate 
```

### 3. Install Python dependencies

```bash
pip install -r req.txt
```

### 4. Install and start Ollama

Download and install Ollama from:

[https://ollama.com/download](https://ollama.com/download)

Pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:8b
```

Ensure the Ollama service is running before launching the application.

---

## Running the Application

Start the Streamlit application with:

```bash
streamlit run chat.py
```

Once launched, the application will be available in your local browser.

---

## Usage

1. Enter a question related to the STALGEN project.
2. The system retrieves the most relevant document chunks.
3. A response is generated strictly based on the retrieved content.
4. The retrieved document passages are displayed for verification and transparency.

If the information requested is not present in the document, the system will explicitly state that the information is unavailable.

---

## Limitations

* The chatbot cannot answer questions outside the scope of the provided document.
* Performance depends on document quality and chunking strategy.
* Embeddings are recomputed at startup; large documents may increase initialization time.

