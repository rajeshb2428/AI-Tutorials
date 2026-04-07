from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import chromadb
from sentence_transformers import SentenceTransformer

# -----------------------------
# Setup
# -----------------------------
client = chromadb.Client()
collection = client.get_or_create_collection("knowledge")

embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# Add documents (only first time)
documents = [
    "RAG stands for Retrieval-Augmented Generation.",
    "RAG helps LLMs use external knowledge during generation.",
    "Vector databases store embeddings for similarity search.",
    "LangChain is a framework for building LLM applications.",
    "Embeddings convert text into numerical vectors."
]

embeddings = embed_model.encode(documents)

for i, doc in enumerate(documents):
    collection.add(
        ids=[str(i)],
        embeddings=[embeddings[i]],
        documents=[doc]
    )

# Load GPT model
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

# -----------------------------
# Interactive loop
# -----------------------------
while True:
    query = input("\nAsk question (or type 'exit'): ")

    if query == "exit":
        break

    # Retrieve
    query_vector = embed_model.encode(query)
    results = collection.query(query_embeddings=[query_vector], n_results=2)

    retrieved_docs = results['documents'][0]
    context = " ".join(retrieved_docs)

    print("\nRetrieved Context:")
    print(context)

    # Generate
    input_text = f"Context: {context}\nQuestion: {query}\nAnswer:"
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=150,
            temperature=0.7
        )

    answer = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    print("\nAnswer:")
    print(answer)