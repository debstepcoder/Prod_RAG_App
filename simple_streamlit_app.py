import streamlit as st
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tempfile
import shutil

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)

@st.cache_resource
def process_pdf(file_path, api_key):
    """Process uploaded PDF and create RAG system"""
    try:
        # Initialize LLM
        llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.7,
            openai_api_key=api_key
        )
        
        # Load and process PDF
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        
        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=100,
        )
        chunks = splitter.split_documents(docs)
        
        # Create embeddings and vector store
        embedding_model = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=api_key
        )
        
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            collection_name="uploaded_pdf"
        )
        
        retriever = vectorstore.as_retriever(
            search_type="similarity", 
            search_kwargs={"k": 3}
        )
        
        return llm, retriever, len(docs), len(chunks)
        
    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
        return None, None, 0, 0

def main():
    st.title("📚 RAG Document Assistant with PDF Upload")
    st.write("Upload a PDF file and ask questions about its content!")
    
    # Check if API key exists
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("❌ OpenAI API key not found. Please check your .env file.")
        st.stop()
    
    st.success("✅ OpenAI API key loaded successfully!")
    
    # Initialize session state
    if "rag_system" not in st.session_state:
        st.session_state.rag_system = None
    if "pdf_processed" not in st.session_state:
        st.session_state.pdf_processed = False
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Sidebar for PDF upload
    with st.sidebar:
        st.header("📁 Upload PDF")
        uploaded_file = st.file_uploader(
            "Choose a PDF file", 
            type="pdf",
            help="Upload a PDF file to ask questions about its content"
        )
        
        if uploaded_file is not None:
            if st.button("Process PDF", type="primary"):
                with st.spinner("Processing PDF... This may take a moment."):
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_file_path = tmp_file.name
                    
                    try:
                        # Process the PDF
                        llm, retriever, num_pages, num_chunks = process_pdf(tmp_file_path, api_key)
                        
                        if llm and retriever:
                            st.session_state.rag_system = (llm, retriever)
                            st.session_state.pdf_processed = True
                            st.success(f"✅ PDF processed successfully!")
                            st.info(f"📄 Pages: {num_pages} | 🔤 Chunks: {num_chunks}")
                            # Clear previous messages when new PDF is processed
                            st.session_state.messages = []
                        else:
                            st.error("Failed to process PDF")
                    
                    finally:
                        # Clean up temporary file
                        if os.path.exists(tmp_file_path):
                            os.unlink(tmp_file_path)
        
        # System info
        st.header("🔧 System Info")
        if st.session_state.pdf_processed:
            st.write("**Status**: ✅ PDF Loaded & Ready")
            st.write("**Model**: GPT-4")
            st.write("**Embeddings**: text-embedding-3-small")
        else:
            st.write("**Status**: ⏳ Waiting for PDF upload")
        
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()
        
        if st.button("Reset System"):
            st.session_state.rag_system = None
            st.session_state.pdf_processed = False
            st.session_state.messages = []
            st.cache_resource.clear()
            st.rerun()
    
    # Main chat interface
    st.subheader("💬 Chat Interface")
    
    if not st.session_state.pdf_processed:
        st.info("👆 Please upload and process a PDF file using the sidebar to start chatting!")
        return
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about your uploaded document..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        
        # Get RAG response
        with st.chat_message("assistant"):
            if st.session_state.rag_system:
                llm, retriever = st.session_state.rag_system
                
                try:
                    with st.spinner("Searching for relevant information..."):
                        # Retrieve relevant documents
                        retrieved_docs = retriever.invoke(prompt)
                        context = "\n".join([doc.page_content for doc in retrieved_docs])
                    
                    with st.spinner("Generating response..."):
                        # Generate response
                        response = llm.invoke(f"""
                        Context from the document:
                        {context}
                        
                        Question: {prompt}
                        
                        Please provide a comprehensive answer based on the context provided. If the information is not available in the context, please say so.
                        """)
                        bot_response = response.content
                    
                    st.write(bot_response)
                    st.session_state.messages.append({"role": "assistant", "content": bot_response})
                    
                    # Show retrieved context in expander
                    with st.expander("📄 View Retrieved Context", expanded=False):
                        for i, doc in enumerate(retrieved_docs, 1):
                            st.markdown(f"**Chunk {i}:**")
                            st.text(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
                            if i < len(retrieved_docs):
                                st.markdown("---")
                
                except Exception as e:
                    error_msg = f"Error processing your question: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
            else:
                error_msg = "Please upload and process a PDF first."
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

if __name__ == "__main__":
    main()