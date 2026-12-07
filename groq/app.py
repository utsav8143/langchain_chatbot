import time
import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.prompts import ChatPromptTemplate

from dotenv import load_dotenv

load_dotenv()

# load groq api key

groq_api = os.getenv('GROQ_API_KEY')

st.title("Chatgroq with Llama 3 Demo")

llm = ChatGroq(api_key=groq_api, model="openai/gpt-oss-20b")

prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question
    <context>
    {context}
    </context>
    Questions:{input}
    """

)


def vector_embedding():

    if "vectors" not in st.session_state:
        st.session_state.embeddings = OllamaEmbeddings(
            model="nomic-embed-text")
        st.session_state.loader = PyPDFDirectoryLoader(
            "./us_census")  # Data Injestion
        st.session_state.docs = st.session_state.loader.load()  # Document Loading
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200)  # Chunk Creation
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(
            st.session_state.docs[:20])  # splitting
        st.session_state.vectors = FAISS.from_documents(
            # Vector Ollama Embeddings
            st.session_state.final_documents, st.session_state.embeddings)


prompt1 = st.text_input("Enter your question from documnets")

if st.button("Documents Embedding"):
    vector_embedding()
    st.write("Vectorstore DB is ready.")

response = None

if prompt1:
    if "vectors" not in st.session_state:
        st.warning("Please click 'Documents Embedding' first.")
    else:
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, document_chain)
        start = time.process_time()
        response = retrieval_chain.invoke({'input': prompt1})
        print("Response time :", time.process_time()-start)
        st.write(response['answer'])

# With a streamlit expander
if response:
    with st.expander("Documnet Similarity Search"):
        # Find relevant chunks
        for doc in response["context"]:
            st.write(doc.page_content)
            st.write("-----------------------")
