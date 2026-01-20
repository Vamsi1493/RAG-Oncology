# RAG_flow.py
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

DB_PATH = "vectorstore/"

def load_rag_pipeline():
    # 1️⃣ Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 2️⃣ FAISS vectorstore
    vectorstore = FAISS.load_local(
        DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # 3️⃣ Ollama LLM
    llm = Ollama(
        model="llama3",
        temperature=0.1
    )

    # 4️⃣ Prompt template for RAG
    prompt = PromptTemplate.from_template(
        """You are a helpful assistant. Use the context below to answer the question.
If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{question}

Answer:"""
    )

    # 5️⃣ Chain using LCEL (langchain_core)
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}  # inputs
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever, llm
