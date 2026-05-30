from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import shutil  # <--- Added to delete old DB folder
import pandas as pd
import json

# ================= CONFIGURATION =================
JSON_FILE_PATH = "rag_dataset_with_links_Now_produced_here@1838.json"
DB_LOCATION = "./chroma_langchain_db"
OLLAMA_MODEL = "mxbai-embed-large"

# Set this to TRUE to force a fresh rebuild of the database
# (Keep it True while you are still editing your dataset)
RESET_DB = False
# =================================================

print(f"Loading data from {JSON_FILE_PATH}...")
df = pd.read_json(JSON_FILE_PATH)

# --- RESET LOGIC: Delete old DB if requested ---
if RESET_DB and os.path.exists(DB_LOCATION):
    print(f"⚠️ RESET_DB is True. Deleting existing database at {DB_LOCATION}...")
    shutil.rmtree(DB_LOCATION)
    print("Old database deleted. Starting fresh build.")

# Check if DB exists (if we just deleted it, this will be False)
add_documents = not os.path.exists(DB_LOCATION)

documents: list[Document] = []

for index, row in df.iterrows():
    # Convert list of links/emails to a single string for storage
    links_data = row.get('found_links', [])
    links_str = ", ".join(links_data) if isinstance(links_data, list) else ""

    doc = Document(
        page_content=row['text'],
        metadata={
            "id": row['id'],
            "source_page": row['source_page'],
            "source_pdf": row.get('source_pdf', 'unknown'),
            "source_url": row.get('source_url', ''),
            "citation": row.get('citation', ''),
            "found_links": links_str 
        }
    )
    documents.append(doc)

print(f"Prepared {len(documents)} LangChain Document objects.")

embeddings = OllamaEmbeddings(model=OLLAMA_MODEL)
print(f"Initialized embeddings model: {OLLAMA_MODEL}")

if add_documents:
    print("Creating new vector store...")
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=DB_LOCATION
    )
    print("✅ Vector store created and data persisted.")
else:
    print("Loading existing vector store...")
    vector_store = Chroma(
        persist_directory=DB_LOCATION, 
        embedding_function=embeddings
    )

# ================= VERIFICATION TEST =================
# We intentionally search for "Instagram" to prove the .txt file was ingested
print("\n--- Testing Retrieval (Verifying Social Media Data) ---")
query = "how to report fake instagram account" 

retriever = vector_store.as_retriever(search_kwargs={"k": 3})
results = retriever.invoke(query)

if results:
    for i, doc in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(f"📄 Source: {doc.metadata.get('source_pdf')}") # Should say 'social_media_contacts.txt' for one of them
        print(f"📝 Text: {doc.page_content[:150]}...")
        
        # Check if links/emails were found
        links = doc.metadata.get('found_links', '')
        if links:
            print(f"🔗 Links/Emails Found: {links.split(', ')}")
else:
    print("❌ No results found. Check if 'social_media_contacts.txt' was processed.")