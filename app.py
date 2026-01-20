from RAG_flow import load_rag_pipeline

if __name__ == "__main__":
    # Unpack the RAG pipeline components
    qa_chain, retriever, llm = load_rag_pipeline()

    while True:
        query = input("\nAsk a question (type 'exit' to quit): ")

        if query.lower() == "exit":
            break

        # Get answer from the QA chain
        result = qa_chain.invoke(query)

        # Handle if result is a dict or string
        if isinstance(result, dict):
            answer = result.get("result", str(result))
            source_docs = result.get("source_documents", [])
        else:
            answer = str(result)
            source_docs = []

        print("\nAnswer:\n", answer)

        if source_docs:
            print("\nRetrieved Contexts:")
            for i, doc in enumerate(source_docs, 1):
                # Ollama RAG may return strings instead of Document objects
                content = getattr(doc, "page_content", str(doc))
                print(f"{i}. {content}\n")
