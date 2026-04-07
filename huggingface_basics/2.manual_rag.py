from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import chromadb
from sentence_transformers import SentenceTransformer

# -----------------------------
# Step 1: Connect to Chroma and get collection
# -----------------------------
client = chromadb.Client()
collection_name = "knowledge"

try:
    collection = client.get_collection(collection_name)
except chromadb.errors.NotFoundError:
    collection = client.create_collection(collection_name)

# Load embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# Add documents if collection is empty
if len(collection.get()["ids"]) == 0:
    documents = [
  "RAG stands for Retrieval-Augmented Generation.",
    "Vector databases store embeddings for similarity search.",
    "LangChain helps build LLM applications using RAG.",
    "Embeddings convert text into numerical vectors.",
    "GPT models generate text using context."
    ]
    embeddings = embed_model.encode(documents)
    for i, doc in enumerate(documents):
        collection.add(
            ids=[str(i)],
            embeddings=[embeddings[i]],
            documents=[doc],
            metadatas=[{"info": doc}]
        )

# -----------------------------
# Step 2: Query and retrieve
# -----------------------------
query = "What is LangChain?"
query_vector = embed_model.encode(query)
results = collection.query(query_embeddings=[query_vector], n_results=2)

retrieved_docs = results['documents'][0]
context = " ".join(retrieved_docs)
print("Retrieved context:\n", context)

# -----------------------------
# Step 3: Load GPT2 model
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

# -----------------------------
# Step 4: Prepare input with context
# -----------------------------
input_text = f"Context: {context}\n\nQuestion: {query}\nAnswer:"
input_ids = tokenizer(input_text, return_tensors="pt").input_ids

# -----------------------------
# Step 5: Generate output
# -----------------------------
with torch.no_grad():
    output_ids = model.generate(
        input_ids,
        max_length=150,
        num_beams=3,
        no_repeat_ngram_size=2,
        early_stopping=True
    )

output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
print("\nGenerated Answer:\n", output_text)