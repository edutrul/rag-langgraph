from langchain_ollama import ChatOllama
from memory_tools import search_memory, save_memory

llm = ChatOllama(
    model="qwen3:8b",
    temperature=0
)

tools = [search_memory, save_memory]

llm_with_tools = llm.bind_tools(tools)
