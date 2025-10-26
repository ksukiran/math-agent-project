# backend/build_vectordb.py

import os
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

knowledge_base_content = """
Question: Natalia sold 48 liters of milk in the morning and 27 liters in the afternoon. If a liter of milk costs $1.50, how much money did she earn in total?
Solution: Step 1: Calculate the total liters of milk sold. 48 + 27 = 75 liters. Step 2: Calculate the total earnings. 75 * $1.50 = $112.50. Final Answer: Natalia earned $112.50.
Question: A rectangle has a length of 15 cm and a width of 8 cm. What is its perimeter and area?
Solution: Step 1: Calculate the perimeter. P = 2 * (15 + 8) = 46 cm. Step 2: Calculate the area. A = 15 * 8 = 120 sq cm. Final Answer: The perimeter is 46 cm and the area is 120 sq cm.
Question: If a train travels at 120 km/h, how far will it travel in 3.5 hours?
Solution: Step 1: Use the formula distance = speed * time. Step 2: Distance = 120 * 3.5 = 420 km. Final Answer: The train will travel 420 km.
"""

with open("kb_temp.txt", "w") as f:
    f.write(knowledge_base_content)

print("Loading documents...")
loader = TextLoader("kb_temp.txt")
documents = loader.load()

print("Splitting text...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

print("Initializing local embeddings model (this may download the model on first run)...")
# Use a local, open-source embedding model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("Embedding documents and creating FAISS index... (This runs on your CPU)")
db = FAISS.from_documents(docs, embeddings)

# Save the FAISS index locally
db.save_local("faiss_index")

os.remove("kb_temp.txt")

print("\nSUCCESS: Local FAISS index has been created and saved to the 'faiss_index' folder.")