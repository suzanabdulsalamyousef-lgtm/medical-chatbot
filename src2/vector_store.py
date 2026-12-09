# src/vector_store.py
import json
import os
import pickle
from typing import Tuple, Dict, Optional
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .config import JSON_PATH, VECTORSTORE_PATH, EMBEDDING_MODEL

class VectorStoreManager:
    """إدارة vector store - حفظ وتحميل وبناء"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vectorstore_path = VECTORSTORE_PATH
        self.json_path = JSON_PATH
    
    def save_vectorstore(self, vectorstore) -> bool:
        """حفظ vector store في ملف"""
        try:
            vectorstore.save_local(self.vectorstore_path)
            print(f"✅ Vector store saved to {self.vectorstore_path}")
            return True
        except Exception as e:
            print(f"❌ Error saving vector store: {e}")
            return False
    
    def load_vectorstore(self):
        """تحميل vector store من ملف"""
        try:
            # التحقق من وجود الملفات
            index_path = os.path.join(self.vectorstore_path, "index.faiss")
            if not os.path.exists(index_path):
                return None
            
            vectorstore = FAISS.load_local(
                self.vectorstore_path, 
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            print(f"✅ Vector store loaded from {self.vectorstore_path}")
            return vectorstore
        except Exception as e:
            print(f"⚠️ Could not load vector store: {e}")
            return None
    
    def build_from_json(self, json_path: str = None):
        """بناء vector store من ملف JSON"""
        if json_path is None:
            json_path = self.json_path
            
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                disease_data = json.load(f)
            
            print(f"📖 Building vector store from {len(disease_data)} diseases...")
            
            documents = []
            for disease_name, info in disease_data.items():
                # تحضير النص للبحث
                symptoms_text = ' '.join(info.get('symptoms', []))
                description = info.get('description', '')
                treatment = info.get('treatment', '')
                category = info.get('category', 'General')
                
                text = f"{disease_name}. Category: {category}. Symptoms: {symptoms_text}. Description: {description}. Treatment: {treatment}"
                
                doc = Document(
                    page_content=text,
                    metadata={
                        'disease_name': disease_name,
                        'symptoms': info.get('symptoms', []),
                        'category': category,
                        'description': description,
                        'treatment': treatment
                    }
                )
                documents.append(doc)
            
            # بناء vector store
            vectorstore = FAISS.from_documents(documents, self.embeddings)
            
            return vectorstore, disease_data
            
        except FileNotFoundError:
            print(f"❌ JSON file not found at: {json_path}")
            return None, None
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON format: {e}")
            return None, None
    
    def build_and_save(self):
        """بناء وحفظ vector store (للاستخدام مرة واحدة)"""
        print("🚀 Building vector store from JSON...")
        vectorstore, disease_data = self.build_from_json()
        
        if vectorstore:
            self.save_vectorstore(vectorstore)
            print(f"✅ Vector store built and saved successfully!")
            print(f"📊 Total diseases: {len(disease_data)}")
            return True
        else:
            print("❌ Failed to build vector store")
            return False
    
    def get_or_create(self):
        """محاولة تحميل vector store أو بنائه إذا لم يوجد (للاستخدام في app.py)"""
        
        # أولاً: حاول تحميل vector store المحفوظ
        vectorstore = self.load_vectorstore()
        
        if vectorstore:
            # إذا نجح التحميل، نحتاج لتحميل disease data من JSON
            try:
                with open(self.json_path, 'r', encoding='utf-8') as f:
                    disease_data = json.load(f)
                print(f"✅ Loaded {len(disease_data)} diseases from JSON")
                return vectorstore, disease_data
            except Exception as e:
                print(f"❌ Error loading JSON: {e}")
                return None, None
        
        # إذا لم يوجد vector store محفوظ، ابنه من JSON
        print("🔄 No saved vector store found. Building from JSON...")
        vectorstore, disease_data = self.build_from_json()
        
        if vectorstore:
            # حفظ للاستخدام المستقبلي
            self.save_vectorstore(vectorstore)
            return vectorstore, disease_data
        
        return None, None