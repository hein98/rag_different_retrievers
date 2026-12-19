from langchain_ollama import ChatOllama
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OLLAMA_API_KEY")
if not API_KEY:
    raise ValueError("API Key not found ")


llm = ChatOllama(
    model="gpt-oss:20b-cloud",
    base_url="https://ollama.com",
    client_kwargs={"headers": {"Authorization": f"Bearer {API_KEY}"}},
    temperature=0,
)


def ask_llm(prompt):
    response = llm.invoke(prompt)

    return response.content
