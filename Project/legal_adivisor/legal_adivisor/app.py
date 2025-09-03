import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.schema import Document

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

if not GROQ_API_KEY or not HUGGINGFACE_API_KEY:
    st.error("API keys not found. Please check your .env file.")
    st.stop()

# Set environment variables
os.environ["GROQ_API_KEY"] = GROQ_API_KEY
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# Streamlit UI Header
st.set_page_config(page_title="Legal Advisor Chatbot", layout="wide")
st.title("Smart AI-Based Legal Advisor Chatbot")
# File Path for Disease Data
disease_file_path = r'C:\Users\LETS\PycharmProjects\pythonProject\legal_adivisor\qdata.csv'
persist_directory = "legal"

# Function to Load CSV File as Documents
def load_csv_as_documents(file_path):
    try:
        df = pd.read_csv(file_path, encoding="utf-8")  # Change encoding if needed
        st.sidebar.success("✅ Dependency loaded successfully!")
        return [Document(page_content=str(row.to_dict()), metadata={"index": idx}) for idx, row in df.iterrows()]
    except Exception as e:
        st.sidebar.error(f"❌ Dependency loading: {e}")
        return []

# Load & Process Documents
try:
    documents = load_csv_as_documents(disease_file_path)
    if not documents:
        st.sidebar.error("❌ No data found in the file.")
        st.stop()
    st.sidebar.success("✅ Requirements loaded successfully!")
except Exception as e:
    st.sidebar.error(f"❌ Error loading Requirements: {e}")
    st.stop()

# Split text into chunks
text_splitter = CharacterTextSplitter(chunk_size=2500, chunk_overlap=500)
text_chunks = text_splitter.split_documents(documents)

# Initialize Embeddings & Vector Store
st.sidebar.write("🔄 Initializing embeddings...")
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Load or Create Chroma Database
if os.path.exists(persist_directory) and os.listdir(persist_directory):
    st.sidebar.write(f"📂 Loading existing `{persist_directory}` database...")
    vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embedding)
else:
    st.sidebar.write(f"🆕 Creating new `{persist_directory}` database...")
    vectorstore = Chroma.from_documents(
        documents=text_chunks,
        embedding=embedding,
        persist_directory=persist_directory
    )
    vectorstore.persist()

st.sidebar.success("✅ Embedding setup complete!")

# Set up Retriever & Chat Model
retriever = vectorstore.as_retriever()
st.sidebar.write("🤖 Loading AI Model...")
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# Initialize Chat History
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# User Query Input
query = st.text_input("🔎 Enter your question:", "")

if st.button("🔍 Ask"):
    if query:
        with st.spinner("Processing..."):
            try:
                response = qa_chain.invoke({"query": query})
                answer = response["result"]

                # Store the query and response in chat history
                st.session_state["chat_history"].append({"query": query, "response": answer})

                # Display Response
                st.write("### Response:")
                st.success(answer)
            except Exception as e:
                st.error(f"Error processing query: {e}")

# Display Chat History
st.sidebar.write("🗂️ **Chat History**")
for chat in st.session_state["chat_history"]:
    with st.sidebar.expander(f"🗨️ {chat['query']}"):
        st.write(f"**Response:** {chat['response']}")
