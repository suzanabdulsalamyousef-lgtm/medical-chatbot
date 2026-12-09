from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# =====================
# المسارات — كل قاعدة في مجلد منفصل
# =====================
BOOK_DB_PATH     = "vectorstore/db_faiss_book"      # ← الكتاب الطبي (PDF)
SYMPTOMS_DB_PATH = "vectorstore/db_faiss_symptoms"  # ← قاعدة الأعراض (JSON)


# =====================
# تحميل PDF
# =====================
def load_pdf_file(data_path):
    loader = DirectoryLoader(
        data_path,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    return loader.load()


# =====================
# تقسيم النصوص
# =====================
def text_split(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=20
    )
    return text_splitter.split_documents(extracted_data)


# =====================
# نموذج التضمين
# =====================
def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# =====================
# بناء وحفظ FAISS
# =====================
def build_faiss_db(text_chunks, embeddings_model, db_path):
    db = FAISS.from_documents(text_chunks, embeddings_model)
    db.save_local(db_path)
    print(f"✅ Saved vectorstore to: {db_path}")
    return db


def load_faiss_db(db_path, embeddings_model=None):
    if embeddings_model is None:
        embeddings_model = get_embedding_model()
    return FAISS.load_local(
        db_path,
        embeddings_model,
        allow_dangerous_deserialization=True
    )


# =====================
# تشغيل البناء
# =====================
if __name__ == "__main__":
    embeddings = get_embedding_model()

    print("📖 Loading medical book PDF...")
    documents   = load_pdf_file("data/")          # ضع ملفات PDF هنا
    chunks      = text_split(documents)
    print(f"   → {len(chunks)} chunks created")

    build_faiss_db(chunks, embeddings, BOOK_DB_PATH)
    print("🎉 Done! Book vectorstore is ready.")