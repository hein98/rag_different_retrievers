from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from pathlib import Path

print("Import Done")


from pathlib import Path


def load_text():
    loader = DirectoryLoader(
        "./dataset",
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )

    documents = loader.load()

    for doc in documents:
        filename = Path(doc.metadata["source"]).name

        if filename == "workout.txt":
            doc.metadata["category"] = "workout"

        elif filename == "muscle_growth.txt":
            doc.metadata["category"] = "muscle_growth"

        elif filename == "nutrition.txt":
            doc.metadata["category"] = "nutrition"

    return documents


def chunk_docs(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=50, length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    return chunks


def embedding():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings


def vector_store(chunks, embedding):

    # Create vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory="./vector_store",
        collection_name="fitness_knowledge",
    )

    return vectorstore


def similarity_search(query: str, vectorstore):
    results = vectorstore.similarity_search(query, k=3)

    for i, doc in enumerate(results):
        print(f"Result {i + 1}:")
        print(f"Content: {doc.page_content}")
        print(f"Metadata: {doc.metadata}")
        print("-" * 50)


# if __name__ == "__main__":

#     documents = load_text()

#     chunks = chunk_docs(documents)

#     embeddings = embedding()

#     vectorstore = vector_store(chunks, embeddings)

#     query = input("Ask a fitness related question: ")

#     similarity_search(query, vectorstore)
