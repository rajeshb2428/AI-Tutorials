# Text Generation and RAG Examples

This repository demonstrates multiple approaches for text generation and Retrieval-Augmented Generation (RAG) using transformers and LangChain.  

It includes:

1. **Simple Text Generation**  
2. **Manual RAG (Static Context + GPT2)**  
3. **Interactive RAG (Loop)**  
4. **LangChain RAG (RetrievalQA)**  
5. **LangChain RAG with Text File Splitting**  
6. **LangChain RAG with Persistent DB**  
7. **LangChain Conversational RAG (Memory + Chat)**  

---

## 1️⃣ Simple Text Generation

**File:** `simple_generation.py`  

**Description:**  
- Basic text generation using Hugging Face `pipeline`.  
- Model used: `facebook/opt-1.3b`.  
- No retrieval or external knowledge.

**Usage:**
```bash
python simple_generation.py