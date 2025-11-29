from langchain_community.retrievers import WikipediaRetriever
from langchain_core.documents import Document

retriever = WikipediaRetriever(
    top_k_results=2,
    doc_content_chars_max=1500
)

query = "Quantum Computing."
docs = retriever.invoke(input=query)

print(f"Top {len(docs)} for the query: {query}\n\n")

for i, doc in enumerate(docs):
    print(f"Result {i+1}: {doc.metadata['title']}\n")
    print(doc.page_content, "\n")
    print(f"Source: {doc.metadata['source']}\n")
    
   