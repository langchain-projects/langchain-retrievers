from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

documents = [
    Document(
        page_content="Cats are domestic animals that love to sleep and play with toys.",
        metadata={"source": "pet_guide", "type": "mammal"}
    ),
    Document(
        page_content="Dogs are loyal companions that enjoy walking and fetching balls.",
        metadata={"source": "pet_guide", "type": "mammal"}
    ),
    Document(
        page_content="Python is a popular programming language for data science and AI.",
        metadata={"source": "tech_blog", "type": "programming"}
    ),
    Document(
        page_content="JavaScript is used for web development and creating interactive websites.",
        metadata={"source": "tech_blog", "type": "programming"}
    )
]

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./ChromaDB"
)

print("Documents stored in chroma directory")

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k":2}
)

queries = [
    "What do cat like to do?",
    "Tell me some programming languages.",
    "Give me some example of pet animals."
]

for query in queries:
    print(f"\nQuery: '{query}'")
    results = retriever.invoke(query)
    
    print("Top matches:")
    for i, doc in enumerate(results):
        print(f"  {i+1}. {doc.page_content[:60]}... (Source: {doc.metadata['source']})")


