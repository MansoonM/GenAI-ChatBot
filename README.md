# GenAI-ChatBot

# 📘 Explainable RAG-Based GenAI Chatbot

An **Explainable Retrieval-Augmented Generation (RAG) chatbot** built using Python and open-source GenAI tools.  
The system answers user queries from domain-specific documents while providing **source-grounded, explainable responses** to reduce hallucinations.

---

## 🚀 Project Overview

This project demonstrates how **Retrieval-Augmented Generation (RAG)** can be used to build trustworthy GenAI systems.  
Instead of relying only on an LLM, the chatbot first retrieves relevant document chunks using **semantic search**, then generates answers **strictly grounded in retrieved context**.

### 🔑 Key Highlights
- End-to-end GenAI pipeline (Ingestion → Retrieval → Generation)
- Source-cited answers for explainability
- Open-source embeddings and LLMs
- Modular and extensible architecture

---

## 🧠 Architecture

User Query
↓
Embedding Model (Sentence Transformers)
↓
Vector Database (FAISS)
↓
Relevant Document Chunks
↓
LLM (Context-Grounded Answer)
↓
Answer + Source Attribution


---

## 🛠️ Tech Stack

- **Programming Language:** Python  
- **Embeddings:** Sentence-Transformers (`all-MiniLM-L6-v2`)  
- **Vector Store:** FAISS  
- **LLM:** HuggingFace Transformer (FLAN-T5)  
- **Frameworks:** LangChain (community modules)

---

## 📂 Project Structure

genai-rag-chatbot/
│
├── data/
│ └── genai_notes.txt
│
├── rag_chatbot.py


---

## 📄 Sample Dataset

The chatbot uses domain-specific documents such as:
- Academic notes
- AI / ML learning material
- Text or PDF files

Example:
```txt
Retrieval-Augmented Generation (RAG) is a technique that combines
information retrieval with large language models to generate accurate answers.

⚙️ Setup Instructions
1️⃣ Create Virtual Environment (Recommended)
python -m venv genai_env
genai_env\Scripts\activate

2️⃣ Install Dependencies
pip install langchain langchain-community langchain-text-splitters
pip install sentence-transformers faiss-cpu transformers torch

3️⃣ Run the Application
python rag_chatbot.py

💬 Example Usage

User Input:
What is Retrieval-Augmented Generation?


Output:
Retrieval-Augmented Generation is a technique that combines information
retrieval with large language models to generate accurate answers.

Source:
- genai_notes.txt



👨‍💻 Author
Mansoon Mohanty
AI / ML Enthusiast | GenAI & Agentic Systems Learner
