import os
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from config import Config

def get_rag_response(question, retriever, llm):
    # Retrieve top 3 contexts
    docs = retriever.invoke(question)
    contexts = [doc.page_content for doc in docs]
    
    # Generate answer based on context
    context_str = "\n\n".join(contexts)
    prompt = f"Answer the question based only on the following context:\n\n{context_str}\n\nQuestion: {question}"
    
    response = llm.invoke(prompt)
    return response.content, contexts

def run_evaluation():
    print("Setting up for programmatic validation...")
    
    # Initialize components
    embeddings = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=Config.CHROMA_PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": Config.TOP_K})
    
    llm = ChatGroq(
        model=Config.GROQ_MODEL,
        temperature=0,
        api_key=Config.GROQ_API_KEY
    )
    
    # Evaluation Dataset
    questions = [
        "What is MLOps?",
        "How is MLOps different from ModelOps?"
    ]
    
    ground_truths = [
        ["MLOps is a set of practices that aims to deploy and maintain machine learning models in production reliably and efficiently."],
        ["MLOps is focused on the operationalization of ML models, while ModelOps covers the operationalization of all types of AI models."]
    ]
    
    answers = []
    contexts_list = []
    
    print("Generating responses for evaluation dataset...")
    for q in questions:
        ans, ctx = get_rag_response(q, retriever, llm)
        answers.append(ans)
        contexts_list.append(ctx)
        
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data)
    
    print("Running RAGAS evaluation (4 LLM-as-judge metrics)...")
    # Evaluating with Groq LLM as the judge for metrics
    
    # In Ragas 0.1.x, we can pass llm to evaluate or wrap it in RagasLLM
    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=llm,
        embeddings=embeddings
    )
    
    print("\n--- Evaluation Results ---")
    df = result.to_pandas()
    print(df[['question', 'faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']])
    
    # Flagging Hallucinated Citations
    print("\n--- Hallucination Analysis ---")
    for index, row in df.iterrows():
        # Faithfulness < 1.0 indicates potential hallucinations (claims in answer not supported by context)
        if row['faithfulness'] < 0.9:
            print(f"FLAGGED: Potential hallucination in question: '{row['question']}'")
            print(f"Faithfulness Score: {row['faithfulness']}")
            print(f"Answer: {row['answer']}")
        else:
            print(f"PASS: Answer for '{row['question']}' is faithful to the retrieved context.")
            
if __name__ == "__main__":
    if not Config.GROQ_API_KEY or Config.GROQ_API_KEY == "your_groq_api_key_here":
        print("Please set your GROQ_API_KEY in the .env file to run evaluation.")
    else:
        run_evaluation()
