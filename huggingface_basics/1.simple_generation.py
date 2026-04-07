from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="gpt2"
)

response = pipe(
    "Explain RAG in simple words:",
    max_length=100,
    truncation=True
)

print(response[0]["generated_text"])

