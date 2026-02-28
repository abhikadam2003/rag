import os

import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

# LangChain integrations (no use of langchain.chains to avoid version issues)
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline


# ---------- Configuration ----------

DATA_FILE = "data.txt"  # File that holds the knowledge base text
INDEX_DIR = "faiss_index"  # Folder where the FAISS index will be stored


# ---------- Helper Functions ----------

@st.cache_resource
def get_embeddings():
    """
    Create and cache the HuggingFace embeddings model.

    We use the "all-MiniLM-L6-v2" model as requested.
    """
    # The full Hugging Face model name is "sentence-transformers/all-MiniLM-L6-v2"
    # which corresponds to the shorter name "all-MiniLM-L6-v2".
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource
def load_llm_base_model():
    """
    Download and cache the base FLAN-T5 model and tokenizer.

    This is done once and kept in memory so that we don't
    re-download or re-load the weights on every question.
    """
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def build_llm(temperature: float, max_new_tokens: int):
    """
    Build a HuggingFace text2text generation pipeline wrapped as a LangChain LLM.

    The temperature and max_new_tokens values are controlled by Streamlit sliders.
    """
    tokenizer, model = load_llm_base_model()

    # Create a standard Hugging Face pipeline
    text2text = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        # max_new_tokens controls how long the answer can be
        max_new_tokens=max_new_tokens,
        # temperature controls creativity (0 = more deterministic)
        temperature=temperature,
    )

    # Wrap the transformers pipeline so it can be used by LangChain
    return HuggingFacePipeline(pipeline=text2text)


def load_text_data(file_path: str) -> str:
    """
    Load all text from the given file.

    Raises user-friendly errors when the file is missing or empty.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Data file '{file_path}' was not found. "
            "Make sure it exists in the same folder as 'app.py'."
        )

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    if not text.strip():
        raise ValueError(
            f"Data file '{file_path}' is empty. "
            "Please add some text so the chatbot has something to read."
        )

    return text


def create_text_chunks(text: str):
    """
    Split the long text into smaller overlapping chunks.

    We use:
    - chunk_size = 500 characters
    - chunk_overlap = 50 characters
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    return splitter.split_text(text)


@st.cache_resource
def load_or_create_faiss_index():
    """
    Load a FAISS index from disk if it exists, otherwise create it.

    The index is built from the contents of data.txt using HuggingFace embeddings.
    """
    embeddings = get_embeddings()

    # If an index folder already exists, try to load it (caching behavior)
    if os.path.isdir(INDEX_DIR):
        try:
            vectorstore = FAISS.load_local(
                INDEX_DIR,
                embeddings,
                allow_dangerous_deserialization=True,  # Needed for safe loading in LangChain
            )
            status_message = "Loaded existing FAISS index from disk."
            return vectorstore, status_message
        except Exception:
            # If loading fails for any reason, we will rebuild the index.
            pass

    # No usable index found, so we need to read the data file and build one.
    raw_text = load_text_data(DATA_FILE)
    chunks = create_text_chunks(raw_text)

    # Create FAISS index from the text chunks
    vectorstore = FAISS.from_texts(chunks, embeddings)

    # Save the index locally so we don't have to rebuild next time
    vectorstore.save_local(INDEX_DIR)
    status_message = "Created new FAISS index from 'data.txt'."
    return vectorstore, status_message


def build_rag_components():
    """
    Build the main RAG components:
    - FAISS retriever
    - Local HuggingFace LLM (FLAN-T5)

    We manually perform retrieval + generation instead of relying on
    `langchain.chains` so that the app works across LangChain versions.
    """
    vectorstore, status_message = load_or_create_faiss_index()

    # Set up a retriever that will use similarity search with top_k = 3
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},  # top_k = 3
    )

    # Use fixed, sensible defaults for generation settings
    llm = build_llm(temperature=0.3, max_new_tokens=128)

    return retriever, llm, status_message


# ---------- Streamlit UI ----------

def main():
    """Define the Streamlit user interface and interaction logic."""
    st.set_page_config(page_title="RAG Chatbot")

    # Hide the default Streamlit header, footer, and menu (including Deploy/menu icons)
    st.markdown(
        """
        <style>
        header {visibility: hidden;}
        footer {visibility: hidden;}
        #MainMenu {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    # App title
    st.title("RAG Chatbot")
    st.write(
        "This is a simple Retrieval-Augmented Generation (RAG) chatbot that "
        "uses local HuggingFace models, FAISS, and LangChain."
    )

    # Main question input
    st.subheader("Ask a question about the contents of data.txt")
    user_question = st.text_input("Enter your question:", "")

    # Button to run the RAG pipeline
    if st.button("Get Answer"):
        # Make sure the user typed a question
        if not user_question.strip():
            st.error("Please enter a non-empty question.")
            return

        try:
            # Show a spinner while we build the chain and get an answer
            with st.spinner("Thinking..."):
                retriever, llm, status_message = build_rag_components()

                # We keep index status internally, but we don't show it in the UI.

                # ----- Manual RAG pipeline (retrieval + generation) -----
                # 1. Retrieve the most relevant documents.
                #    In newer LangChain versions, retrievers are Runnable objects,
                #    so we use `.invoke(question)` to get the list of Documents.
                docs = retriever.invoke(user_question)

                # 2. Combine the retrieved documents into a single context string.
                context_text = "\n\n".join(doc.page_content for doc in docs)

                # 3. Build a simple prompt that feeds context + question to the LLM
                prompt = (
                    "You are a helpful assistant. Use the following context to answer "
                    "the question. If the context does not contain the answer, say "
                    '"I am not sure based on the provided information.".\n\n'
                    f"Context:\n{context_text}\n\n"
                    f"Question: {user_question}\n\n"
                    "Answer:"
                )

                # 4. Generate an answer with the local HuggingFace model
                answer = llm.invoke(prompt)

        except FileNotFoundError as e:
            # Handle missing data.txt
            st.error(str(e))
            return
        except ValueError as e:
            # Handle empty data.txt
            st.error(str(e))
            return
        except Exception as e:
            # Catch-all for unexpected errors
            st.error(f"An unexpected error occurred: {e}")
            return

        # Display only the chatbot answer
        st.markdown("### Chatbot Answer")
        st.write(answer)

        st.caption(
            "Answer generated using Retrieval-Augmented Generation (RAG) "
            "with local models and FAISS."
        )


if __name__ == "__main__":
    main()

