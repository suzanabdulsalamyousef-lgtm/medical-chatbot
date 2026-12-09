# src/config.py
import os
from pathlib import Path

# المسارات
BASE_DIR = Path(__file__).parent.parent
METADATA_DIR = BASE_DIR / "metadata"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

# ملف JSON
JSON_PATH = BASE_DIR / "disease_symptoms_mapping.json"

# إعدادات vector store
VECTORSTORE_PATH = str(VECTORSTORE_DIR)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# إعدادات LLM
MAX_QUESTIONS = 8
HUGGINGFACE_REPO_ID = "HuggingFaceH4/zephyr-7b-beta"
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# إنشاء المجلدات إذا لم تكن موجودة
METADATA_DIR.mkdir(exist_ok=True)
VECTORSTORE_DIR.mkdir(exist_ok=True)