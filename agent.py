import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from config import Config

def create_agent():
    # 1. Setup Retrieval Tool
    embeddings = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL)
    
    vectorstore = Chroma(
        persist_directory=Config.CHROMA_PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    
    # Configure top 3 retrieval
    retriever = vectorstore.as_retriever(search_kwargs={"k": Config.TOP_K})
    
    retriever_tool = create_retriever_tool(
        retriever,
        "search_knowledge_base",
        "Searches and returns excerpts from the knowledge base. Always use this tool if you need factual information about MLOps or the provided documents."
    )
    
    tools = [retriever_tool]
    
    # 2. Setup LLM (Groq Llama-3.3-70B)
    llm = ChatGroq(
        model=Config.GROQ_MODEL,
        temperature=0,
        api_key=Config.GROQ_API_KEY
    )
    
    # 3. Setup Agent
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the search_knowledge_base tool to answer the user's questions based on the provided documents. If the tool returns information, use it to answer the question. If you don't know the answer, say that you don't know."),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    return agent_executor

if __name__ == "__main__":
    agent_executor = create_agent()
    print("\n--- Agentic RAG Assistant ---")
    print("Type 'exit' or 'quit' to stop.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        try:
            response = agent_executor.invoke({"input": user_input})
            print(f"Assistant: {response['output']}\n")
        except Exception as e:
            print(f"Error: {e}")
