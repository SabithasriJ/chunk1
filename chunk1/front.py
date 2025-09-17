import streamlit as st
import pandas as pd
from langchain.text_splitter import CharacterTextSplitter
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
# Streamlit UI
# ---------------------------
st.title("📂 Fixed Size Chunking Optimizer Tool")

# Step 1: File upload
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    # Load CSV
    df = pd.read_csv(uploaded_file)

    st.subheader("🔍 Preview of Uploaded Data")
    st.write(df.head())

    # Step 2: Basic cleaning
    df = df.applymap(lambda x: str(x).lower() if isinstance(x, str) else x)

    # Separate numerical and categorical
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    st.write("*Categorical Columns:*", categorical_cols)
    st.write("*Numerical Columns (treated as metadata):*", numeric_cols)

    if categorical_cols:
        # User input for chunk size and overlap
        chunk_size = st.number_input("Enter chunk size", min_value=50, max_value=1000, value=200)
        overlap_size = st.number_input("Enter overlap size", min_value=0, max_value=200, value=50)

        # Combine categorical data into text
        text_data = ""
        for col in categorical_cols:
            text_data += " ".join(df[col].dropna().astype(str).tolist()) + " "

        # Step 3: Fixed size chunking
        splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            separator=" "
        )
        chunks = splitter.split_text(text_data)

        st.subheader("📑 Sample Chunks")
        st.write(chunks[:5])

        # Step 4: Embeddings
        embeddings = embed_model.encode(chunks)

        # Step 5: Store in ChromaDB
        collection = chroma_client.get_or_create_collection(name="chunked_data")

        metadata_list = [{"source": "categorical", "numeric_info": str(df[numeric_cols].to_dict())}] * len(chunks)

        collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadata_list,
            ids=[f"doc_{i}" for i in range(len(chunks))]
        )

        st.success("✅ Embeddings stored in ChromaDB!")

        # Step 6: Retrieval
        query = st.text_input("Enter a query to search in chunks")
        if query:
            query_embedding = embed_model.encode([query])
            results = collection.query(
                query_embeddings=query_embedding,
                n_results=3
            )
            st.subheader("🔎 Top Retrieval Results")
            for i, doc in enumerate(results["documents"][0]):
                st.write(f"Result {i+1}: {doc}")
                st.write("Metadata:", results["metadatas"][0][i])
    else:
        st.warning("⚠️ No categorical columns found in the dataset!")