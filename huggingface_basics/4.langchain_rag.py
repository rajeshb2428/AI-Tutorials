from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA

from transformers import pipeline

# Documents
documents = [
    "RAG stands for Retrieval-Augmented Generation.",
    "Vector databases store embeddings for similarity search.",
    "LangChain helps build LLM applications.",
    "Embeddings convert text into vectors."
]

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector DB
vectordb = Chroma.from_texts(documents, embeddings)
retriever = vectordb.as_retriever()

# Local model (GPT2)
pipe = pipeline(
    "text-generation",
    model="gpt2",
    max_length=150,
    truncation=True
)

llm = HuggingFacePipeline(pipeline=pipe)

# RAG chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# Loop
while True:
    query = input("\nAsk question (exit to quit): ")

    if query == "exit":
        break

    result = qa.run(query)
    print("\nAnswer:")
    print(result)