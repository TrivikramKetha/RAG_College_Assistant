🎓 RAG College Assistant

A chatbot that answers questions about college rules, attendance, exams and student information using only your college documents, and shows the file and page every answer came from.

Built with Streamlit, FAISS, Sentence-Transformers and Google Gemini as part of my training at Calibo AI Academy.

App screenshot

✨ Features
Answers grounded in the documents, with source citations (file, page and text snippet)
Choice of embedding model and Gemini model from the sidebar
Adjustable top-k retrieval and temperature
Upload extra documents (PDF, TXT, DOCX) while the app is running
Remembers the last 6 messages, so follow-up questions work
Suggested questions, streamed replies, clear chat and chat export
🧠 How it works

Workflow

Indexing (once per document set)

Read the college PDF and any uploaded files, keeping page numbers
Split the text into 500-character chunks with a 50-character overlap
Convert each chunk into a vector with a Sentence-Transformers model
Store the vectors in a FAISS IndexFlatL2 index

Answering (every question)

Convert the question into a vector with the same model
Find the top-k closest chunks in FAISS (L2 distance)
Build a prompt from the chunks, the last 6 messages and the question
Gemini answers using only that context
The answer is streamed to the chat along with its sources

Algorithms

🛠️ Tech stack
Part	Tool
UI	Streamlit
Document reading	pypdf (PDF), built-in parser (DOCX), plain text
Embeddings	all-MiniLM-L6-v2, BAAI/bge-small-en-v1.5
Vector search	FAISS (IndexFlatL2)
LLM	Google Gemini (google-genai)
Config	python-dotenv
🚀 Getting started
1. Clone the repository
bash
git clone https://github.com/TrivikramKetha/RAG_College_Assistant.git
cd RAG_College_Assistant
2. Create a virtual environment
bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
3. Install the dependencies
bash
pip install streamlit python-dotenv pypdf numpy faiss-cpu sentence-transformers google-genai
4. Add your Gemini API key

Create a file named .env in the same folder as app.py:

GEMINI_API_KEY=your_api_key_here

Get a key from Google AI Studio. Never commit this file.

5. Add the college document

The app looks for College_Regulations_and_Student_Data.pdf in the folder one level above app.py:

your-folder/
├── College_Regulations_and_Student_Data.pdf
└── RAG_College_Assistant/
    ├── app.py
    └── .env

You can also change DOCUMENT_PATH at the top of app.py, or upload your own files from the sidebar.

6. Run the app
bash
streamlit run app.py

Open http://localhost:8501 in your browser.

💬 Example questions
What is the minimum attendance required?
What are the exam fee payment deadlines?
How does the grading system work?
What are the hostel rules?
⚙️ Configuration
Setting	Where	Default
Embedding models	EMBEDDING_MODELS in app.py	MiniLM, BGE-small
Gemini models	LLM_MODELS in app.py	gemini-3.5-flash-lite, gemini-3.6-flash
Chunk size / overlap	_load_vector_store()	500 / 50 characters
Top-k	Sidebar slider	4
Temperature	Sidebar slider	0.2
⚠️ Limitations
The assistant only knows what is in the loaded documents. If the answer is missing, it says so.
Chunking is by character count, so a chunk can cut through a sentence. The overlap reduces this.
The first run downloads the embedding model, so it can take a minute.
Scanned PDFs without selectable text are not supported (no OCR).
🔮 Future improvements
Save the FAISS index to disk so it doesn't rebuild on each start
Add a re-ranker to improve retrieval quality
Use sentence-aware chunking
Support OCR for scanned documents
Deploy on Streamlit Community Cloud
👤 Author

Ketha Trivikram GitHub: @TrivikramKetha

If you found this useful, consider giving the repo a ⭐
