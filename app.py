import os
import requests
from urllib.parse import urljoin
from flask import Flask, render_template, request
from bs4 import BeautifulSoup
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import re
import sqlite3
from dotenv import load_dotenv
import logging

# Load environment variables
load_dotenv()

# Set up Flask app
app = Flask(__name__)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Set up logging
logging.basicConfig(level=logging.DEBUG)

# Define the path to your SQLite database
db_path = 'pdf_data.db'

def initialize_db():
    """Initialize the database and create tables if they do not exist."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY,
            url TEXT UNIQUE,
            text TEXT,
            embeddings BLOB,
            pdf BLOB
        )
    ''')
    conn.commit()
    conn.close()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/scrape', methods=['POST'])
def scrape():
    url = request.form['url']
    logging.debug(f"Scraping URL: {url}")
    
    try:
        response = requests.get(url)
        response.raise_for_status()  # Raise an HTTPError for bad responses
    except requests.RequestException as e:
        logging.error(f"Failed to retrieve the webpage. Error: {e}")
        return "Failed to retrieve the webpage. Please check the URL and try again."

    soup = BeautifulSoup(response.content, 'html.parser')

    # Extract all PDF URLs
    pdf_urls = set()
    for a in soup.find_all('a', href=True):
        href = a['href']
        if re.search(r'\.pdf$', href, re.IGNORECASE):
            pdf_url = urljoin(url, href)
            pdf_urls.add(pdf_url)
    
    logging.debug(f"Found PDF URLs: {pdf_urls}")

    # Download and process PDFs
    processed_pdfs = 0
    for i, pdf_url in enumerate(pdf_urls):
        try:
            logging.debug(f"Downloading PDF: {pdf_url}")
            pdf_response = requests.get(pdf_url)
            pdf_response.raise_for_status()

            if 'application/pdf' not in pdf_response.headers.get('Content-Type', ''):
                logging.warning(f"Skipping non-PDF content at URL: {pdf_url}")
                continue
            
            pdf_path = os.path.join('pdfs', f'document_{i}.pdf')
            with open(pdf_path, 'wb') as f:
                f.write(pdf_response.content)

            logging.debug(f"Saved PDF to: {pdf_path}")

            # Process PDF and store data in SQLite
            process_pdf(pdf_path, pdf_url)
            processed_pdfs += 1
        
        except Exception as e:
            logging.error(f"Error downloading or processing PDF {pdf_url}: {e}")

    return render_template('scraped.html', urls=pdf_urls, processed_pdfs=processed_pdfs, total_pdfs=len(pdf_urls))

def process_pdf(pdf_path, pdf_url):
    try:
        # Check if the file exists before opening
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"The file {pdf_path} does not exist.")
        
        # Extract text from PDF
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()

        logging.debug(f"Extracted text from {pdf_url}")

        # Embed and vectorize text
        embeddings = model.encode([text])

        # Read the PDF file content
        with open(pdf_path, 'rb') as f:
            pdf_content = f.read()

        # Connect to SQLite database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Check if URL already exists
        cursor.execute('SELECT id FROM documents WHERE url = ?', (pdf_url,))
        if cursor.fetchone() is not None:
            logging.info(f"URL already exists in the database: {pdf_url}")
            conn.close()
            return

        # Prepare data to store in SQLite
        cursor.execute('''
            INSERT INTO documents (url, text, embeddings, pdf)
            VALUES (?, ?, ?, ?)
        ''', (pdf_url, text, embeddings[0].tobytes(), pdf_content))

        # Commit and close the database connection
        conn.commit()
        conn.close()

    except Exception as e:
        logging.error(f"Error processing PDF {pdf_path}: {e}")

@app.route('/view_db')
def view_db():
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT * FROM documents")
        rows = cursor.fetchall()
    except sqlite3.OperationalError as e:
        logging.error(f"Database error: {e}")
        rows = []
    conn.close()

    if not rows:
        return "No documents found in the database."

    return render_template('view_db.html', rows=rows)

if __name__ == '__main__':
    os.makedirs('pdfs', exist_ok=True)
    initialize_db()  # Initialize database and create table if not exists
    app.run(debug=True)
