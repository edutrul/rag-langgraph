from langchain_ollama import ChatOllama
from memory_tools import search_memory

llm = ChatOllama(
    model="qwen3:8b",
    temperature=0
)

llm_with_tools = llm.bind_tools([search_memory])