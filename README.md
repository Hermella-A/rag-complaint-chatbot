# RAG Complaint Chatbot – CrediTrust Financial

[![CI](https://github.com/Hermella-A/rag-complaint-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Hermella-A/rag-complaint-chatbot/actions/workflows/ci.yml)

## Project Overview

This project builds a **Retrieval-Augmented Generation (RAG)** chatbot for CrediTrust Financial. It enables internal teams (Product, Support, Compliance) to ask plain‑English questions about customer complaints across four product categories:

- Credit Cards
- Personal Loans
- Savings Accounts
- Money Transfers

The system uses semantic search (ChromaDB) over 1.37 million complaint chunks and generates concise, evidence‑backed answers using an LLM.

**Key KPIs:**
- Reduce time to identify complaint trends from days to minutes.
- Empower non‑technical teams to get answers without a data analyst.
- Shift from reactive to proactive issue identification.

---

## Data

- **Source:** Consumer Financial Protection Bureau (CFPB) complaint dataset.
- **Full size:** ~464K complaints.
- **Pre‑built vector store:** 1.37 million chunks (500‑character chunks, 50‑character overlap) embedded with `all‑MiniLM‑L6‑v2`.

The filtered dataset (four products, non‑empty narratives) contains **80,667 complaints**.

---

## Tasks Completed

### Task 1 – EDA and Preprocessing
- Loaded the full CFPB dataset in chunks to avoid memory errors.
- Filtered for the four specified products.
- Removed empty complaint narratives.
- Cleaned text (lowercase, removed boilerplate, stripped special characters).
- Saved the filtered dataset as `data/processed/filtered_complaints.csv`.

### Task 2 – Chunking, Embedding, and Vector Store
- Created a stratified 10,000‑row sample (preserving product proportions).
- Chunked narratives using `RecursiveCharacterTextSplitter` (500‑char chunks, 50 overlap).
- Generated embeddings with `all‑MiniLM‑L6‑v2`.
- Built and persisted a ChromaDB vector store (`vector_store/`).

### Task 3 – RAG Core Logic and Evaluation
- **Retriever:** Embed user query, retrieve top‑5 relevant chunks from ChromaDB.
- **Prompt template:** Instructs the LLM to act as a financial analyst and answer only from the provided context.
- **Generator:** Used a lightweight Hugging Face model (`gpt‑neo‑125M`) to generate answers.
- **Qualitative evaluation:** Evaluated 9 representative questions; produced an evaluation table with quality scores and comments.

### Task 4 – Interactive UI
- Built a Gradio interface (`app.py`) that allows users to type questions and receive LLM‑generated answers in real time.
- The UI connects directly to the persisted vector store and generator.

---

## Repository Structure
├── .github/workflows/ci.yml # CI/CD (linting + tests)
├── data/ # raw and processed (ignored by Git)
│ ├── raw/
│ └── processed/
├── vector_store/ # ChromaDB index (ignored)
├── notebooks/
│ ├── eda_preprocessing.ipynb # Task 1
│ ├── chunk_embed_index.ipynb # Task 2
│ └── rag_pipeline.ipynb # Task 3
├── src/ # reusable modules (future)
├── tests/ # unit tests
├── app.py # Gradio UI (Task 4)
├── requirements.txt
├── README.md
└── .gitignore

