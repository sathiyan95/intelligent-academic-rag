# Intelligent Academic Knowledge Retrieval System 📚

A comprehensive full-stack Retrieval-Augmented Generation (RAG) project designed for academic document analysis. Built using Streamlit, LangChain, FAISS, and HuggingFace local embeddings.

## 🌟 Features

- **Document Ingestion**: Upload multiple PDF academic papers.
- **Local Embeddings**: Uses free, fast local embeddings via HuggingFace (`all-MiniLM-L6-v2`).
- **Vector Database**: Efficient semantic similarity search and storage using FAISS.
- **RAG Architecture**: Combines semantic retrieval with LLM generation to provide accurate answers.
- **Source Attribution**: Transparently displays the exact chunks of text retrieved for answers.
- **Modern UI**: Clean, responsive Streamlit chat interface with dashboard metrics.
- **Fallback Models**: Supports both free HuggingFace endpoints and OpenAI fallback.

## 🚀 Installation

1. **Clone the repository**:
   ```bash
   git clone <YOUR_GITHUB_REPO_URL>
   cd intelligent-academic-rag
   ```

2. **Create a virtual environment (Recommended)**:
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Copy the example environment file:
   ```bash
   cp .env.example .env
   ```
   *Edit the `.env` file and add your `HUGGINGFACEHUB_API_TOKEN` or `OPENAI_API_KEY`.*

## 💻 How to Run

Start the Streamlit application locally:
```bash
streamlit run app.py
```
This will open the web application in your default browser at `http://localhost:8501`.

## 📖 Example Usage

1. Open the web interface.
2. Use the left sidebar to upload academic PDF files.
3. Click **"Process PDFs"** to extract text and generate vector embeddings.
4. Once processed, type a question in the chat bar at the bottom.
5. The AI will retrieve the most relevant sections of your documents and generate a concise answer.
6. Click **"View Source Context"** to see exactly where the information came from.

## 📸 Screenshots

*(Replace these placeholders with actual screenshots for your final project submission)*

- **Dashboard UI**: `[Placeholder: Add image showing main interface and sidebar]`
- **Chat Interface**: `[Placeholder: Add image showing the bot answering a question]`
- **Source Context**: `[Placeholder: Add image showing the expandable source blocks]`

## 🔮 Future Enhancements

- Support for more file types (DOCX, TXT, CSV).
- Implementation of a fully local Open-Source LLM (e.g., Llama 3 via Ollama) to eliminate API dependencies.
- Advanced chunking strategies (Semantic Chunking).
- User authentication and persistent chat sessions.
