from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader

from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate

from transformers import pipeline
import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

persist_dir = "./chroma_db"
# -------------------------
# Load file
# -------------------------
loader = TextLoader("knowledge.txt")
documents = loader.load()

# -------------------------
# Split documents
# -------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

docs = splitter.split_documents(documents)

# -------------------------
# Embeddings
# -------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------
# Vector DB
# -------------------------


if os.path.exists(persist_dir):
    print("Loading existing vector DB...")
    vectordb = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
else:
    print("Creating new vector DB...")
    vectordb = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory=persist_dir
    )

retriever = vectordb.as_retriever()
retriever = vectordb.as_retriever()

# -------------------------
# Local LLM (instruction model)
# -------------------------
pipe = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_length=150
)

llm = HuggingFacePipeline(pipeline=pipe)

# -------------------------
# Prompt
# -------------------------
# prompt = PromptTemplate.from_template(
#     "Answer using context:\n{context}\n\nQuestion: {question}"
# )

# prompt = PromptTemplate.from_template(
#     """Use the context below to answer the question.
# You may also add general knowledge if helpful.

# Context:
# {context}

# Question: {question}

# Answer:"""
# )

prompt = PromptTemplate.from_template(
"""Answer the question using the context below.
Give a clear and short explanation.

Context:
{context}

Question: {question}

Helpful Answer:"""
)

# -------------------------
# RAG chain
# -------------------------
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# -------------------------
# Ask loop
# -------------------------
while True:
    q = input("\nQuestion: ")
    print("\nAnswer:")
    print(chain.invoke(q))