import gradio as gr
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import warnings
warnings.filterwarnings('ignore')

# Load vector store and model (same as Task 3)
model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path="vector_store")
collection = client.get_collection("complaints_chunks")

# Load generator (lightweight model)
generator = pipeline("text-generation", model="EleutherAI/gpt-neo-125M", device=-1)

def retrieve_chunks(query, k=5):
    query_embedding = model.encode([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=k
    )
    return results

def build_prompt(query, chunks):
    context = "\n\n---\n\n".join(chunks)
    prompt = f"""
You are a financial analyst assistant for CrediTrust. Use the following complaint excerpts to answer the question. If the context doesn't contain the answer, say that you don't have enough information.

Context:
{context}

Question: {query}

Answer:
"""
    return prompt

def generate_answer(prompt):
    response = generator(prompt, max_new_tokens=200, do_sample=True, temperature=0.2)
    return response[0]['generated_text']

def rag_answer(query):
    results = retrieve_chunks(query, k=5)
    chunks = results['documents'][0]
    prompt = build_prompt(query, chunks)
    answer = generate_answer(prompt)
    # Extract only the answer part (after "Answer:")
    if "Answer:" in answer:
        answer = answer.split("Answer:")[-1].strip()
    return answer

# Gradio interface
iface = gr.Interface(
    fn=rag_answer,
    inputs=gr.Textbox(label="Ask a question about complaints", placeholder="e.g., Why are customers unhappy with credit cards?"),
    outputs=gr.Textbox(label="Answer", lines=10),
    title="Complaint RAG Chatbot",
    description="Ask questions about customer complaints across Credit Cards, Personal Loans, Savings Accounts, and Money Transfers."
)

if __name__ == "__main__":
    iface.launch() 