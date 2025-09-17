import streamlit as st
from backend import load_and_clean_csv, chunk_categorical_data, embed_and_store, retrieve

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("📂 Smart Boundary Fixed Size Chunking Tool")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    # Step 1: Load and clean
    df, categorical_cols, numeric_cols = load_and_clean_csv(uploaded_file)

    st.subheader("🔍 Preview of Uploaded Data")
    st.write(df.head())

    st.write("*Categorical Columns:*", categorical_cols)
    st.write("*Numerical Columns (metadata):*", numeric_cols)

    if categorical_cols:
        # Step 2: User input
        chunk_size = st.number_input("Enter chunk size", min_value=50, max_value=1000, value=200)
        overlap_size = st.number_input("Enter overlap size", min_value=0, max_value=200, value=50)

        # Step 3: Chunking
        chunks = chunk_categorical_data(df, categorical_cols, chunk_size, overlap_size)
        st.subheader("📑 Sample Chunks")
        st.write(chunks[:5])

        # Step 4: Embeddings + Store
        collection = embed_and_store(chunks, df, numeric_cols)
        st.success("✅ Embeddings stored in ChromaDB!")

        # Step 5: Retrieval
        query = st.text_input("Enter a query to search in chunks")
        if query:
            results = retrieve(query, collection)
            st.subheader("🔎 Top Retrieval Results")
            for i, doc in enumerate(results["documents"][0]):
                st.write(f"*Result {i+1}:* {doc}")
                st.write("Metadata:", results["metadatas"][0][i])
    else:
        st.warning("⚠️ No categorical columns found in the dataset!")