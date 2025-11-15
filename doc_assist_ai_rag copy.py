from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import ChatMessage
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
   
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in environment variables. Please check your .env file.")


# Adding a chatbot interface to the RAG model

def chatbot_interface():

    print("Loading Please wait...")

    llm = ChatOpenAI(
        model="gpt-4",
        temperature=0.7,
        openai_api_key=api_key
    )
    loader = PyPDFLoader("GATE2026-IB-10102025.pdf")
    docs = loader.load()

    print(len(docs))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=0,
    )

    chunks = splitter.split_documents(docs)

    print(len(chunks))

    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="my_collection"
    )


    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":2})
    
    print("Welcome to the RAG Chatbot! Type 'exit' to quit.")

    while True:

        user_query = input("You: ")
        if user_query.lower() == 'exit':
            print("Goodbye!")
            break

        # Retrieve relevant documents

        # retrieved_docs = retriever.invoke(user_query)
        # if isinstance(retrieved_docs, list):
        #     context = "\n".join([doc.page_content if hasattr(doc, 'page_content') else str(doc) for doc in retrieved_docs])
        # else:
        #     context = str(retrieved_docs)
        # Generate a response using OpenAI

        retrieved_docs = retriever.invoke(user_query)
        context = "\n".join([doc.page_content for doc in retrieved_docs])

        response = llm.invoke(f"Context: {context}\n\nQuestion: {user_query}")
        
        # Display the response
        print(f"Chatbot: {response.content}")

# Run the chatbot
if __name__ == "__main__":
    chatbot_interface()



