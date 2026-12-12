import chromadb
from docx import Document

# Read the company document
doc = Document("data/Exchnage onpremise realetd data .docx")
full_text = " ".join(p.text for p in doc.paragraphs if p.text.strip())

# Split into chunks of 100 words, overlapping by 20
words = full_text.split()
chunk_size, overlap = 100, 20
chunks = []
start = 0
while start < len(words):
    chunks.append(" ".join(words[start:start + chunk_size]))
    start += chunk_size - overlap

# Save the chunks in a local Chroma database
client = chromadb.PersistentClient(path="athena_db")
collection = client.get_or_create_collection(name="athena_docs")

collection.upsert(
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))],
)

print("Chunks stored:", collection.count())
