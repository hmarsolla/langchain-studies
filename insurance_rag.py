from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import ChatPromptTemplate

from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("API_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.5,
    api_key=api_key
)

# Use local HuggingFace embeddings instead of Google API (no quota limits)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

document = TextLoader("rag_docs/GTB_gold_Nov23.txt", encoding="utf-8").load()

chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(document)

vectorstore = FAISS.from_documents(chunks, embeddings).as_retriever(search_kwargs={"k": 2})

prompt_insurance = ChatPromptTemplate.from_messages([
    ("system", "You are an expert travel insurance consultant. You will exclusively answer using the provided content"),
    ("user", "Based on the following context, answer the question.\n\nContext:\n{context}\n\nQuestion: {question}")
])

chain = prompt_insurance | model | StrOutputParser()

def answer(question: str) -> str:
    retrieved_docs = vectorstore.invoke(question)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    return chain.invoke({
        "context": context,
        "question": question
    })

print(answer("Como devo proceder caso tenha um item roubado?"))