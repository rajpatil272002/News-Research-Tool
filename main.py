import os
import time
import streamlit as st
from dotenv import load_dotenv

# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from langchain_ollama import ChatOllama, OllamaEmbeddings

# Load environment variables
load_dotenv()

# ---------------- UI ----------------
st.set_page_config(page_title="RockyBot: News Research Tool 📈")
st.title("RockyBot: News Research Tool 📈")
st.sidebar.title("News Article URLs")

urls = [st.sidebar.text_input(f"URL {i+1}") for i in range(3)]
process_url_clicked = st.sidebar.button("Process URLs")

VECTOR_DB_PATH = "faiss_store_openai"

main_placeholder = st.empty()

# ---------------- LLM ----------------
llm = ChatOllama(model="llama3.2:1b", temperature=0.3)

# llm = ChatOpenAI(
#     model="gpt-4o-mini",  # cost-efficient & modern
#     temperature=0.3
# )

# ---------------- Process URLs ----------------
if process_url_clicked:
    valid_urls = [url for url in urls if url.strip()]
    if not valid_urls:
        st.sidebar.error("Please enter at least one valid URL.")
    else:
        # Load documents
        main_placeholder.text("Loading articles...")
        loader = WebBaseLoader(valid_urls)
        documents = loader.load()

        # Split text
        main_placeholder.text("Splitting text...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        docs = splitter.split_documents(documents)

        # Create embeddings + FAISS
        main_placeholder.text("Building vector database...")

        # Embedding Model
        # embeddings = OpenAIEmbeddings()
        embeddings = OllamaEmbeddings(model="nomic-embed-text")

        vectorstore = FAISS.from_documents(docs, embeddings)

        # Persist FAISS index
        vectorstore.save_local(VECTOR_DB_PATH)

        main_placeholder.success("Vector database created successfully!")
        time.sleep(1)

# ---------------- RAG Chain ----------------
query = st.text_input("Question:")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

if query:
    if os.path.exists(VECTOR_DB_PATH):
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        vectorstore = FAISS.load_local(
            VECTOR_DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

        prompt = ChatPromptTemplate.from_template(
            """Answer the question using only the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{question}
"""
        )

        rag_chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        main_placeholder.text("Generating answer...")
        answer = rag_chain.invoke(query)

        st.header("Answer")
        st.write(answer)

    else:
        st.error("Please process URLs first.")
