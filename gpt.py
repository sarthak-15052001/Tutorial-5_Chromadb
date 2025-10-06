'''
In this Tuturial 5 I have done Vector Databses Chromadbcls with Langchain.
'''

from langchain.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv


load_dotenv()  # Load keys from .env file
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# 🔹 Step 1: Load Data

# Start by loading your documents (like PDFs, text files, CSVs, etc.)🔹 Step 1: Load Data

# Start by loading your documents (like PDFs, text files, CSVs, etc.)

loader = PyPDFDirectoryLoader("pdfs")
data = loader.load()
print('data: ', data)



# 🔹 Step 2: Split Text into Chunks

# Documents are usually large → break them into smaller, overlapping chunks.

# This ensures better semantic embedding and retrieval accuracy.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
print('text_splitter: ', text_splitter)
chunks = text_splitter.split_documents(data)
print('chunks: ', chunks)


# 🔹 Step 3: Create Embeddings

# Convert each chunk of text into a vector (numerical representation of meaning).

# Use free models like:

# sentence-transformers/all-MiniLM-L6-v2

# or OpenAI, Groq (if available)


embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print('embedding_model: ', embedding_model)


# Step 4: Store Vectors in ChromaDB

# Store all embeddings + text chunks in ChromaDB (your local vector database).

vector_store = Chroma.from_documents(chunks, embedding_model, persist_directory="chroma_db")
vector_store.persist()


# Step 5: User Query

# When the user asks a question, embed the query using the same embedding model.

query = "What is encoders"
print('query: ', query)


# 🔹 Step 6: Similarity Search in Chroma

# ChromaDB compares the query embedding to all stored vectors.

# Returns the most semantically similar chunks.

retriever = vector_store.as_retriever()
print('retriever: ', retriever)
relevant_docs = retriever.get_relevant_documents(query)
print('relevant_docs: ', relevant_docs)


# 🔹 Step 7: Pass Context + Query to LLM

# Combine the retrieved chunks with the user query and send to an LLM (e.g., Groq, OpenAI, etc.)


llm = ChatGroq(groq_api_key=GROQ_API_KEY, model="llama-3.1-8b-instant")
print('llm: ', llm)

qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
print('qa: ', qa)
response = qa.run(query)
print('response: ', response)