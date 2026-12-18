# AI Agent – Python, RAG & Tool Calling

An AI-powered assistant built with Python that combines LLM-based conversations, tool calling, Retrieval-Augmented Generation (RAG), and persistent chat history.

## Overview

This project explores how an AI agent can interact with external tools, retrieve relevant information from a knowledge base, and maintain conversation history.

The assistant uses a locally running Ollama model through an OpenAI-compatible API.

## Features

- **LLM Integration:** Connects to locally hosted language models through Ollama.
- **Tool Calling:** Allows the model to request Python functions to perform specific tasks.
- **RAG (Retrieval-Augmented Generation):** Retrieves relevant information from a custom knowledge base.
- **Vector Search:** Uses embeddings and ChromaDB to find relevant document chunks.
- **Persistent Chat History:** Saves and loads previous conversations.
- **Knowledge-Based Responses:** Uses retrieved company information to answer knowledge-base questions.

## Tech Stack

- Python
- Ollama
- OpenAI Python SDK
- ChromaDB
- Embeddings
- JSON
- python-dotenv

## Project Structure

```text
Simple AI Assistant/
│
├── knowledge_base/
├── Utilities/
├── chat_history/
├── chromaStorage/
│
├── tools.py
├── rag16.py
├── memory18.py
├── video_12.py
│
├── .env
└── .gitignore
```

*Note: Some folders and files are generated locally and should not be committed if they contain private data or local database files.*

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/AmanDev0808/AI-AGENT.git
cd AI-AGENT
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install openai python-dotenv chromadb
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
BASE_URL=http://127.0.0.1:11434/v1
API_KEY=ollama

MODEL=your_chat_model
EMBEDDING_MODEL=your_embedding_model

KB_FOLDER=knowledge_base
VECTOR_STORE_FILE=knowledge_base/vector_store.json
CHAT_FOLDER=chat_history
```

Replace the model placeholders with the actual model names available in your Ollama installation.

### 5. Start Ollama

Make sure Ollama is installed and running, and that the configured chat and embedding models are available.

### 6. Run the assistant

```bash
python video_12.py
```

## Learning Objectives

This project is also an exploration of:

- How LLMs interact with external tools.
- How function calling works.
- How embeddings represent text.
- How vector databases support semantic search.
- How RAG connects retrieved knowledge with LLM responses.
- How conversation history can be persisted.

## Future Improvements

- Improve agent execution and tool handling.
- Enhance document retrieval.
- Add more tools.
- Improve conversation management.
- Build a user interface.

## Author

**Aman Mishra**

GitHub: [AmanDev0808](https://github.com/AmanDev0808)

