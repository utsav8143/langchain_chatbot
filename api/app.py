from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langserve import add_routes
import uvicorn
import os
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="Langchain Server",
    version="1.0",
    description="A simple API server"
)

add_routes(
    app,
    ChatOllama(model="qwen3:4b"),
    path="/ollama"
)

llm = OllamaLLM(model="qwen3:4b")

prompt1 = ChatPromptTemplate.from_template(
    "Write me an eassay about {topic} around 100 words")
prompt2 = ChatPromptTemplate.from_template(
    "Write me a poem about {topic} around 100 words")

add_routes(
    app,
    prompt1 | llm,
    path="/essay"
)

add_routes(
    app,
    prompt2 | llm,
    path="/poem"
)

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)
