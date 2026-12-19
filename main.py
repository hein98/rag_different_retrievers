from ingestion import load_text, chunk_docs, embedding, vector_store
from llm import ask_llm, llm
from retrievers import (
    similarity_retriever,
    self_query_retriever,
    multi_query_retriever,
    mmr_retriever,
)


def main():
    # Initialize RAG components // RAG Pipeline

    documents = load_text()
    chunks = chunk_docs(documents)  #
    embeddings = embedding()
    vectorstore = vector_store(chunks, embeddings)

    print("Fitness RAG application is ready")

    while True:
        query = input("\n Ask a fitness question (or type('exit'))")

        if query.lower() == "exit":
            break

        print("\n Choose your query retriever:")
        print("1.Similarity Search")
        print("2.MMR")
        print("3.Multi-Query")
        print("4.Self-Query ")

        try:
            choice = int(input("Enter your choice: "))
        except ValueError:
            print("Pls enter a number between 1 and 4")
            continue

        match choice:
            case 1:
                similarity = similarity_retriever(vectorstore)
                results = similarity.invoke(query)
            case 2:
                mmr = mmr_retriever(vectorstore)
                results = mmr.invoke(query)
            case 3:
                multi_query = multi_query_retriever(vectorstore, llm)
                results = multi_query.invoke(query)

            case 4:
                self_query = self_query_retriever(vectorstore, llm)
                results = self_query.invoke(query)

            case _:
                print("Invalid choice, please select again")
                continue

        # Display Retrieved Docs

        for i, doc in enumerate(results):
            print(f"\nDocument {i+1}:")
            print(doc.page_content)
            print(f"Metadata:{doc.metadata}")
            print("-" * 40)

        # Combine retrieved documents from context
        context = "\n\n".join([doc.page_content for doc in results])

        # Prompt Template
        prompt = f"""
                You are a professional fitness assistant.
                Answer the question using the provided context.

                Context:
                {context}

                User Question:
                {query}

                if the context does not contain enough information,explain that you don't have sufficient information.
                """

        # Generate Answer
        response = ask_llm(prompt)
        print("\nAI Answer: ")

        print(response)


if __name__ == "__main__":
    main()
