# MediBot - AI-Powered Medical Chatbot

## Project Overview

MediBot is an AI-powered medical chatbot developed as a graduation project. It is designed to provide preliminary symptom assessment and answer general medical questions using Artificial Intelligence and Natural Language Processing technologies.

The system combines two main components:

1. **Symptom-Based Assessment:** An interactive assessment system that asks users relevant Yes/No questions to help narrow down possible health conditions.
2. **Medical Question Answering (RAG):** A Retrieval-Augmented Generation system that retrieves relevant information from a medical reference book to provide context-grounded answers to general medical questions.

MediBot is intended to support preliminary medical information and guidance. It is not a substitute for professional medical diagnosis or treatment.

## Key Features

- Interactive symptom-based assessment.
- Dynamic Yes/No diagnostic questions.
- Preliminary identification of possible health conditions.
- AI-powered medical question answering.
- Retrieval-Augmented Generation (RAG).
- Medical knowledge retrieval using FAISS.
- Emergency symptom detection and guidance.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| LangChain | LLM orchestration |
| Hugging Face | Language model integration |
| Llama 3 8B Instruct | Symptom assessment |
| Zephyr 7B Beta | Medical question answering |
| FAISS | Vector database |
| Sentence Transformers | Text embeddings |
| PyPDF | PDF document processing |

## AI Models

MediBot uses the following models:

- **Meta-Llama-3-8B-Instruct:** Used for symptom assessment and diagnostic interactions.
- **HuggingFaceH4/zephyr-7b-beta:** Used for medical question answering through the RAG pipeline.
- **sentence-transformers/all-MiniLM-L6-v2:** Used to generate text embeddings for semantic search.

## Project Structure

```text
MediBot/
│
├── Data/
│   └── Medical_book.pdf
│
├── src2/
│   ├── config.py
│   ├── llm_utils.py
│   ├── symptom_utils.py
│   ├── vector_store.py
│   └── __init__.py
│
├── vectorstore/
│   └── db_faiss_book/
│       ├── index.faiss
│       └── index.pkl
│
├── app.py
├── ingest.py
├── disease_symptoms_mapping.json
├── requirements.txt
├── .env.example
└── README.md



