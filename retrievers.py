from langchain_classic.retrievers import MultiQueryRetriever, SelfQueryRetriever

# from langchain_classic.retrievers import MultiQueryRetriever, SelfQueryRetriever
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_community.query_constructors.chroma import ChromaTranslator


def multi_query_retriever(vectorstore, llm):
    multi_query_result = MultiQueryRetriever.from_llm(
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}), llm=llm
    )
    return multi_query_result


def self_query_retriever(vectorstore, llm):

    metadata_field_info = [
        AttributeInfo(
            name="category",
            description="The category of fitness knowledge. Values can be workout, muscle_growth, or nutrition.",
            type="string",
        ),
        AttributeInfo(
            name="source",
            description="The original filename of the fitness document.",
            type="string",
        ),
    ]

    document_contents = """
    A fitness knowledge database containing information about
    workout plans, muscle growth, nutrition, and exercise.
    """

    self_query_results = SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vectorstore,
        document_contents=document_contents,
        metadata_field_info=metadata_field_info,
        structured_query_translator=ChromaTranslator(),
        search_kwargs={"k": 3},
        verbose=True,
    )

    return self_query_results


def similarity_retriever(vectorstore):
    similarity_result = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 3}
    )
    return similarity_result


def mmr_retriever(vectorstore):
    mmr_result = vectorstore.as_retriever(
        search_type="mmr", search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5}
    )
    return mmr_result


print("All done")
