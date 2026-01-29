import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline

# ----------------------------
# STEP 1: Load Documents
# ----------------------------
loader = TextLoader("data/genai_notes.txt")
documents = loader.load()

# ----------------------------
# STEP 2: Split Text
# ----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)

# ----------------------------
# STEP 3: Create Embeddings
# ----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# STEP 4: Store in FAISS
# ----------------------------
vector_db = FAISS.from_documents(docs, embeddings)

# ----------------------------
# STEP 5: Load LLM (Small + Fast)
# ----------------------------
generator = pipeline(
    "text-generation",
    model="google/flan-t5-small",
    max_length=200
)

# ----------------------------
# STEP 6: Ask Question
# ----------------------------
def ask_question(query):
    # Retrieve relevant docs
    retrieved_docs = vector_db.similarity_search(query, k=2)

    context = ""
    sources = []

    for doc in retrieved_docs:
        context += doc.page_content + "\n"
        sources.append("genai_notes.txt")

    prompt = f"""
Answer the question using ONLY the context below.
If answer is not present, say "I don't know".

Context:
{context}

Question:
{query}
"""

    response = generator(prompt)[0]["generated_text"]

    print("\n🔹 Answer:\n", response)
    print("\n📌 Sources:")
    for src in set(sources):
        print("-", src)


# ----------------------------
# STEP 7: Run Chatbot
# ----------------------------
if __name__ == "__main__":
    while True:
        user_input = input("\nAsk a question (or type exit): ")
        if user_input.lower() == "exit":
            break
        ask_question(user_input)
