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
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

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
    model="google/flan-t5-large",
    max_length=400,
    temperature=0.7
)

llm = HuggingFacePipeline(pipeline=pipe,
                          model_kwargs={"temperature":0.7,"max_length":400})


prompt = PromptTemplate.from_template(
"""Answer the question using the context below.
Give a clear and short explanation.

Context:
{context}

Question: {question}

Helpful Answer:"""
)

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    combine_docs_chain_kwargs={"prompt": prompt} 
)

# -------------------------
# Ask loop
# -------------------------

while True:
    q = input("\nQuestion: ")

    if q == "exit":
        break

    result = qa.invoke({"question": q})
    print("\nAnswer:")
    print(result["answer"])