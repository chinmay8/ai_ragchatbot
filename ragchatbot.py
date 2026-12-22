import pdfplumber
import streamlit as st
import yaml
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Load configuration
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

st.header('My First ChatBot')

with st.sidebar:
    st.title('Your Documents')
    file = st.file_uploader('Upload a PDF file and start asking questions', type='pdf')

# Extract contents from the PDF and chunk it
if file is not None:
    # extract text from file
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    # st.write(text)

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(text)
    # st.write(chunks)

    # Generating embeddings
    embeddings = OllamaEmbeddings(
        model=config['ollama_embedding_model']
    )

    # store embeddings in vector db
    vector_store = FAISS.from_texts(chunks, embeddings)

    # get user question
    user_question = st.text_input("Type your question here...")

    # generate answer
    # question -> embeddings -> similarity search -> results to LLM -> response (CHAIN)

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4}
    )


    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])


    # define LLM and prompts

    llm = ChatOllama(
        model=config['ollama_chat_model'],
        temperature=0,  # controls randomness in response of LLM.
        max_tokens=1000
    )

    # provide the prompts
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document.\n\n"
         "Guidelines:\n"
         "1. Provide complete, well-explained answers using the context below.\n"
         "2. Include relevant details, numbers, and explanations to give a thorough response.\n"
         "3. If the context mentions related information, include it to give fuller picture.\n"
         "4. Only use information from the provided context - do not use outside knowledge.\n"
         "5. Summarize long information, ideally in bullets where needed\n"
         "6. If the information is not in the context, say so politely.\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])

    chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    if user_question:
        response = chain.invoke(user_question)
        st.write(response)
