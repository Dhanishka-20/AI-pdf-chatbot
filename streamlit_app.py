import os
import streamlit as st
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import pdfplumber
import sqlite3
import time
from langchain_groq import ChatGroq
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
google_api_key = os.getenv("GOOGLE_API_KEY")

# Set Google API key in environment
if google_api_key:
    os.environ['GOOGLE_API_KEY'] = google_api_key
else:
    st.error("Google API key not found in .env file")
    st.stop()

# Ensure Groq API key is loaded
if not groq_api_key:
    st.error("Groq API key not found in .env file")
    st.stop()

st.title("Gemma Model Document Q&A")

# Initialize the language model
llm = ChatGroq(groq_api_key=groq_api_key, model_name="Gemma-7b-it")

# Define the prompt template
prompt = ChatPromptTemplate.from_template(
    """
Answer the questions based on the provided context only.
Please provide the most accurate response based on the question
<context>
{context}
<context>
Questions: {input}
"""
)

class Document:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata if metadata else {}

def download_pdf(url, save_path):
    try:
        response = requests.get(url)
        if response.headers['Content-Type'] == 'application/pdf':
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
        else:
            return False
    except Exception as e:
        st.error(f"Error downloading PDF {url}: {e}")
        return False

def extract_text_from_pdf(pdf_path):
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = ''
            for page in pdf.pages:
                text += page.extract_text() + '\n'
        return text
    except Exception as e:
        st.error(f"Error processing PDF {pdf_path}: {e}")
        return None

def store_text_in_db(text):
    conn = sqlite3.connect('pdf_data.db')
    cursor = conn.cursor()
    cursor.execute("INSERT INTO documents (text) VALUES (?)", (text,))
    conn.commit()
    conn.close()

def vector_embedding():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        conn = sqlite3.connect('pdf_data.db')
        cursor = conn.cursor()
        cursor.execute("SELECT text FROM documents")
        docs = cursor.fetchall()
        conn.close()
        
        # Extract texts from docs and create a list of Document objects
        docs = [Document(doc[0]) for doc in docs]
        
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        
        final_documents = []
        for doc in docs:
            chunks = st.session_state.text_splitter.split_text(doc.page_content)
            final_documents.extend([Document(chunk) for chunk in chunks])
        
        st.session_state.final_documents = final_documents
        
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)

def scrape_pdf_links(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    pdf_links = []
    for link in soup.find_all('a', href=True):
        href = link['href']
        if href.lower().endswith('.pdf'):
            pdf_links.append(href if href.startswith('http') else os.path.join(url, href))
    return pdf_links

# Enter URL to scrape PDFs from
url_to_scrape = st.text_input("Enter URL to scrape PDFs from:")

if url_to_scrape:
    pdf_urls = scrape_pdf_links(url_to_scrape)

    # Create a directory to save PDFs
    os.makedirs('pdfs', exist_ok=True)

    total_pdfs = len(pdf_urls)
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, pdf_url in enumerate(pdf_urls):
        try:
            pdf_path = os.path.join('pdfs', os.path.basename(pdf_url))
            if download_pdf(pdf_url, pdf_path):
                text = extract_text_from_pdf(pdf_path)
                if text:
                    store_text_in_db(text)
        except Exception as e:
            st.error(f"Error downloading or processing PDF {pdf_url}: {e}")
        
        # Update progress bar
        progress_bar.progress((i + 1) / total_pdfs)
        status_text.text(f"Processing {i + 1} of {total_pdfs} PDFs")

    st.success("All URLs have been scraped and processed!")

if st.button("Create Vector Store"):
    vector_embedding()
    st.write("Vector Store DB is ready")

prompt1 = st.text_input("What do you want to ask from the documents?")

if prompt1:
    if "vectors" not in st.session_state:
        st.error("Please create the vector store first by clicking the 'Create Vector Store' button.")
    else:
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        start = time.process_time()
        response = retrieval_chain.invoke({'input': prompt1})
        st.write(response['answer'])

        # With a Streamlit expander
        with st.expander("Document Similarity Search"):
            # Find the relevant chunks
            for i, doc in enumerate(response["context"]):
                st.write(doc.page_content)
                st.write("-----------------------------------")
