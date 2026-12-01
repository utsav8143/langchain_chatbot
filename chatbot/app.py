from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

# Langsmith Tracking
key = os.getenv("LANGCHAIN_API_KEY")
if key:
    os.environ["LANGCHAIN_API_KEY"] = key
    os.environ["LANGCHAIN_TRACING_V2"] = "true"

# Prompt Template

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. PLease response to the user queries"),
        ("user", "Question:{question}")
    ]
)

# Streamlit framework

st.title("Langchain Demo with OPENAI API")
input_text = st.text_input("Search the topic you want")

# Ollama LLM
llm = ChatOllama(model="qwen3:4b")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

if input_text:
    st.write(chain.invoke({'question': input_text}))
