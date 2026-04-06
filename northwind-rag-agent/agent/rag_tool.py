from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import Tool
from dotenv import load_dotenv

load_dotenv()

FAISS_INDEX_PATH = "data/faiss_index"

def get_rag_tool():
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    def retrieve_docs(query: str) -> str:
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant documents found."
        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            results.append(f"[Source {i}: {source}]\n{doc.page_content}")
        return "\n\n".join(results)

    rag_tool = Tool(
        name="business_policy_search",
        func=retrieve_docs,
        description=(
            "Use this tool to answer questions about business policies, "
            "shipping, returns, product catalog, or company information. "
            "Input should be a natural language question."
        )
    )

    return rag_tool


if __name__ == "__main__":
    tool = get_rag_tool()
    result = tool.invoke("What is the return policy?")
    print(result)