import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


# ---------------------------
# Initialize Chroma Client
# ---------------------------
chroma_client = chromadb.Client(Settings(
    chroma_db_impl="duckdb+parquet",
    persist_directory="./chroma_store"
))

# Embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------
# Backend Functions
# ---------------------------

def load_and_clean_csv(file):
    """Load CSV and perform basic cleaning (lowercase, separate categorical/numeric)."""
    df = pd.read_csv(file)
    df = df.applymap(lambda x: str(x).lower() if isinstance(x, str) else x)

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    return df, categorical_cols, numeric_cols


def chunk_categorical_data(df, categorical_cols, chunk_size=200, overlap_size=50):
    """Perform smart boundary chunking on categorical columns."""
    text_data = ""
    for col in categorical_cols:
        text_data += " ".join(df[col].dropna().astype(str).tolist()) + " "

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap_size,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_text(text_data)
    return chunks


def embed_and_store(chunks, df, numeric_cols, collection_name="chunked_data"):
    """Generate embeddings and store with metadata in ChromaDB."""
    embeddings = embed_model.encode(chunks)

    collection = chroma_client.get_or_create_collection(name=collection_name)

    metadata_list = [{"source": "categorical", "numeric_info": str(df[numeric_cols].to_dict())}] * len(chunks)

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadata_list,
        ids=[f"doc_{i}" for i in range(len(chunks))]
    )
    return collection


def retrieve(query, collection, n_results=3):
    """Retrieve top documents based on query."""
    query_embedding = embed_model.encode([query])
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results
    )
    return results