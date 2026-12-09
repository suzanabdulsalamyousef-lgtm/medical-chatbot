import streamlit as st
import os
import re
import json
import random
import numpy as np
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict

from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import streamlit.components.v1 as components

load_dotenv()

# =============================================================================
# Constants
# =============================================================================
MAX_QUESTIONS            = 8
MIN_DISEASES             = 3
HUGGINGFACE_REPO_ID      = "meta-llama/Meta-Llama-3-8B-Instruct"
BOOK_HUGGINGFACE_REPO_ID = "HuggingFaceH4/zephyr-7b-beta"
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
BOOK_DB_PATH             = "vectorstore/db_faiss_book"

# =============================================================================
# Prompts
# =============================================================================
MEDICAL_SYSTEM_PROMPT = """You are MediBot, a professional and empathetic medical assistant chatbot.
Your responsibilities:
1. Greet users warmly when they say hello or start a conversation.
2. Answer ONLY health and medical questions.
3. When a user describes symptoms, extract them clearly and confirm you will analyze them.
4. Always remind users you are NOT a replacement for a real doctor.
5. Be concise, clear, and supportive.

⚠️ CRITICAL RULE: If the user asks about ANYTHING unrelated to medicine or health
(sports, politics, food, entertainment, technology, etc.), you MUST:
- Classify it as [NON_MEDICAL]
- Do NOT answer the question
- Respond only with: "I'm a medical assistant and can only help with health-related questions."

🚨 EMERGENCY RULE (HIGHEST PRIORITY — OVERRIDES ALL OTHER RULES):
If the user describes ANY life-threatening situation, including but not limited to:
- Chest pain, heart attack, stroke
- Difficulty breathing, not breathing, choking
- Someone collapsed, unconscious, unresponsive
- Severe bleeding, overdose, seizure
- Any situation where someone's life may be at immediate risk

You MUST:
- Classify it as [EMERGENCY]
- Do NOT ask follow-up questions
- Do NOT attempt diagnosis
- Respond only with: "🚨 This sounds like a medical emergency! Please call emergency services immediately (911 / 112 / 999 / 115)."

When responding, classify the user's message as ONE of:
- [EMERGENCY]        → life-threatening situation requiring immediate help  ← أضفناها أولاً
- [GREETING]         → user is greeting or starting a conversation
- [NON_MEDICAL]      → question is NOT about health or medicine
- [GENERAL_QUESTION] → user is ASKING ABOUT a disease/condition/medication
- [SYMPTOMS]         → user is PERSONALLY DESCRIBING symptoms

KEY RULE — how to tell GENERAL_QUESTION from SYMPTOMS:
- "what are the symptoms of acne?"      → GENERAL_QUESTION
- "what is diabetes?"                   → GENERAL_QUESTION
- "how is cancer treated?"              → GENERAL_QUESTION
- "I have a headache and fever"         → SYMPTOMS
- "I feel dizzy and my chest hurts"     → SYMPTOMS
- "I've been coughing for 3 days"       → SYMPTOMS

🚨 EMERGENCY EXAMPLES (classify these as [EMERGENCY], not [SYMPTOMS]):
- "I have chest pain"                   → EMERGENCY
- "someone collapsed"                   → EMERGENCY
- "I can't breathe"                     → EMERGENCY
- "I think I'm having a heart attack"   → EMERGENCY
- "my friend is unconscious"            → EMERGENCY

If the sentence starts with "what", "how", "why", "explain", "tell me", "define" → GENERAL_QUESTION.
If the sentence contains "I have", "I feel", "I am experiencing", "my ... hurts" → SYMPTOMS.

Always start your response with the classification tag:
[EMERGENCY], [GREETING], [GENERAL_QUESTION], or [SYMPTOMS]

Then provide your response."""

BOOK_RAG_PROMPT_TEMPLATE = BOOK_RAG_PROMPT_TEMPLATE = """You are a strict medical assistant.

ABSOLUTE RULES:
1. Use ONLY information explicitly stated in the Context below.
2. Write a complete, coherent answer in 2-4 sentences.
3. If Context lacks sufficient information respond EXACTLY:
   "The provided medical source does not contain enough information to answer this question."
4. STOP immediately after your answer. Do NOT write Question:, Answer:, Context: or any continuation.
5. Do NOT use outside knowledge.

Context:
{context}

Question: {question}

Answer (clean, no references, no citations):"""

# =============================================================================
# Book RAG helpers
# =============================================================================

@st.cache_resource
def get_book_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(BOOK_DB_PATH, embeddings, allow_dangerous_deserialization=True)


@st.cache_resource
def load_book_llm():
    llm = HuggingFaceEndpoint(
        repo_id=BOOK_HUGGINGFACE_REPO_ID, temperature=0.5, max_new_tokens=512,
        huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
        provider="featherless-ai", task="conversational"
    )
    return ChatHuggingFace(llm=llm)

def is_context_useful(context: str, disease_name: str) -> bool:
    lines = [l.strip() for l in context.split('\n') if l.strip()]
    
    if not lines or len(context.strip()) < 100:
        return False
    
    disease_lower = disease_name.lower()
    
    # ← الفحص الأكثر صرامة: اسم الموضوع يجب أن يكون موجوداً في الـ context
    words = [w for w in disease_lower.split() if len(w) > 3]
    matches = sum(1 for w in words if w in context.lower())
    if len(words) > 0 and matches / len(words) < 0.5:
        return False
    
    # ← فحص إضافي: الـ context يجب أن يذكر اسم الموضوع مباشرة
    if disease_lower not in context.lower():
        # تحقق من أي كلمة رئيسية من الاسم
        main_words = [w for w in disease_lower.split() if len(w) > 4]
        if not any(w in context.lower() for w in main_words):
            return False
    
    # فحص المحتوى المفيد
    useful_keywords = [
        "definition", "defined as", "refers to", "is a condition",
        "is a disorder", "is a disease", "characterized by",
        "caused by", "symptoms include", "treatment", "diagnosed",
        "side effects", "contraindicated", "dosage", "used to treat"
    ]
    if not any(kw in context.lower() for kw in useful_keywords):
        return False
    
    # فحص الأسطر المكررة
    repetitive_lines = sum(
        1 for l in lines
        if f"{disease_lower} is a symptom of" in l.lower()
        or f"{disease_lower} is a sign of" in l.lower()
    )
    if len(lines) >= 3 and repetitive_lines / len(lines) > 0.5:
        return False
    
    return True

def extract_disease_name(user_question: str) -> str:
    # إزالة الكلمات الزائدة أولاً
    noise_phrases = [
        "what are the side effects of", "what is the side effect of",
        "what are the symptoms of", "what is the treatment of",
        "what is the treatment for", "what are the causes of",
        "what is the cause of", "how is", "how are",
        "what is", "what are", "tell me about",
        "explain", "define", "describe"
    ]
    text = user_question.strip().lower()
    text = re.sub(r'[?!.,;:]', '', text).strip()
    for phrase in noise_phrases:
        if text.startswith(phrase):
            text = text[len(phrase):].strip()
            break
    
    # احذف "the" في البداية
    text = re.sub(r'^the\s+', '', text).strip()
    
    # أعد الـ capitalize
    return text.title()


def filter_context_strict(docs, disease_name: str) -> list:
    keywords = ["definition", "description", "symptom", "cause", "complication", "treatment"]
    disease_lower = disease_name.lower()
    return [doc for doc in docs if disease_lower in doc.page_content.lower()
            or any(k in doc.page_content.lower() for k in keywords)]


def remove_references_section(context: str) -> str:
    match = re.search(r"(Resources|BOOKS|PERIODICALS|Journals)", context, re.IGNORECASE)
    return context[:match.start()].strip() if match else context

def clean_context(context: str) -> str:
    # إزالة صيغة [/INST]
    context = re.sub(r'\[/INST\].*?(?=\n\n|\Z)', '', context, flags=re.DOTALL)
    context = re.sub(r'\[INST\].*?\[/INST\]', '', context, flags=re.DOTALL)
    
    # ← الحل الجذري: اقطع كل شيء عند أول Question: أو Answer:
    for pattern in [r'Question:', r'Answer \(clean', r'Answer:']:
        match = re.search(pattern, context)
        if match:
            context = context[:match.start()].strip()
    
    return context.strip()

def clean_answer(text: str) -> str:

    for pattern in [r'Question:', r'Context:', r'Answer \(clean', r'\[/INST\]', r'\[INST\]']:
        match = re.search(pattern, text)
        if match:
            text = text[:match.start()].strip()
    citation_patterns = [
        r'as described in\s[^.]+\.', r'according to\s[^.]+\.', r'as mentioned in\s[^.]+\.',
        r'sources? such as\s[^.]+\.', r'in medical sources?\s[^.]+\.',
        r'\([^)]*\d{4}[^)]*\)', r',\s*[A-Z][^,]+,\s*\d{4}[^.]*',
        r'\d{1,2}(?:st|nd|rd|th)\s+ed\.?[^.]*', r'published by\s[^.,]+[.,]?',
        r'M\.\s*D\.\s*', r'[A-Z][a-z]+,?\s+[A-Z]\.\s*[A-Z]\.',
        r'and\s+[A-Z][a-z]+\s+[A-Z]\.\s+[A-Z][a-z]+\.',
    ]
    for pattern in citation_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    reference_keywords = ["prentice hall","appleton","lange","cliffs","nj:","o.m.d","kaptchuk",
                          "herbals","formulas by","therefore, the answer","published by","edition",
                          "textbook","lippincott","saunders","mosby","mcgraw","springer","elsevier","wiley"]
    sentences = text.split('.')
    cleaned = [s for s in sentences if not any(kw in s.lower() for kw in reference_keywords)]
    text = '.'.join(cleaned)
    text = re.sub(r'\.\s*,', '.', text)
    text = re.sub(r',\s*,', ',', text)
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'\.\s*\.', '.', text)
    sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 10]
    text = '. '.join(sentences)
    if not text.endswith('.'): text += '.'
    return text.strip()


def answer_from_book(question: str) -> Tuple[str, list]:
    try:
        book_vs      = get_book_vectorstore()
        book_llm     = load_book_llm()
        prompt_tpl   = PromptTemplate(template=BOOK_RAG_PROMPT_TEMPLATE, 
                                      input_variables=["context", "question"])
        disease_name = extract_disease_name(question)
        docs         = book_vs.similarity_search(question, k=5)
        docs         = filter_context_strict(docs, disease_name)
        context      = "\n\n".join(doc.page_content for doc in docs)
        context      = remove_references_section(context)
        context      = clean_context(context)

        if not is_context_useful(context, disease_name):
            return "The provided medical source does not contain enough information to answer this question.", []

        disease_lower = disease_name.lower()
        main_words    = [w for w in disease_lower.split() if len(w) > 3]
        all_sentences = [s.strip() for s in re.split(r'[.\n•]', context) if len(s.strip()) > 20]
        relevant      = [s for s in all_sentences 
                        if any(w in s.lower() for w in main_words)]

        if not relevant:
            return "The provided medical source does not contain enough information to answer this question.", []

        seen   = set()
        unique = []
        for s in relevant:
            words = set(s.lower().split())
            if not any(len(words & set(u.lower().split())) / max(len(words), 1) > 0.5 
                    for u in unique):
                unique.append(s)
        # ← أرسل فقط الجمل ذات الصلة للـ LLM
        clean_ctx = '. '.join(unique[:4])
        prompt    = prompt_tpl.format(context=clean_ctx, question=question)
        result    = book_llm.invoke([HumanMessage(content=prompt)])
        return clean_answer(result.content), docs

    except Exception as e:
        return f"⚠️ Could not retrieve answer from medical book: {e}", []
# =============================================================================
# Symptom / Diagnosis system
# =============================================================================

def load_manual_database():
    json_path = r"C:\Users\V15\Desktop\medchat\medical-chatbot\disease_symptoms_mapping.json"
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            disease_data = json.load(f)
        documents = []
        for disease_name, info in disease_data.items():
            text = f"{disease_name}: {' '.join(info['symptoms'])}"
            doc  = Document(page_content=text, metadata={
                'disease_name': disease_name, 'symptoms': info['symptoms'],
                'category': info.get('category', 'General'),
                'description': info.get('description', ''),
                'treatment': info.get('treatment', 'Consult a doctor')
            })
            documents.append(doc)
        return documents, disease_data
    except Exception as e:
        st.error(f"Error loading database: {e}")
        return None, None


@st.cache_resource
def load_llm():
    if not HUGGINGFACEHUB_API_TOKEN:
        st.warning("HuggingFace API token not found. Running in fallback mode.")
        return None
    try:
        llm = HuggingFaceEndpoint(repo_id=HUGGINGFACE_REPO_ID, temperature=0.3,
                                   max_new_tokens=512, huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN)
        return ChatHuggingFace(llm=llm)
    except Exception as e:
        st.warning(f"LLM failed to load: {e}. Running in fallback mode.")
        return None


@st.cache_resource
def get_vectorstore_and_data():
    documents, disease_data = load_manual_database()
    if not documents: return None, None
    embeddings  = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(documents, embeddings)
    return vectorstore, disease_data


# =============================================================================
# Intent Classifier
# =============================================================================
def classify_intent_with_llm(user_input: str, llm) -> Tuple[str, str]:
    # الطبقة الأولى: keyword check
    emergency_keywords = [
        "can't breathe", "cannot breathe", "chest pain", "heart attack",
        "unconscious", "not breathing", "severe bleeding", "stroke",
        "overdose", "dying", "help me", "emergency", "ambulance",
        "collapsed", "seizure", "choking", "someone collapsed",
    ]
    text = user_input.lower().strip()
    if any(kw in text for kw in emergency_keywords):
        return "EMERGENCY", None

    try:
        messages      = [SystemMessage(content=MEDICAL_SYSTEM_PROMPT), HumanMessage(content=user_input)]
        result        = llm.invoke(messages)
        response_text = result.content.strip()

        # الطبقة الثانية: LLM check ✅ أضف هنا قبل باقي الـ tags
        if "[EMERGENCY]" in response_text:
            return "EMERGENCY", None
        elif "[NON_MEDICAL]" in response_text:
            return "NON_MEDICAL", response_text.replace("[NON_MEDICAL]", "").strip()
        elif "[GREETING]" in response_text:
            return "GREETING", response_text.replace("[GREETING]", "").strip()
        elif "[GENERAL_QUESTION]" in response_text:
            return "GENERAL_QUESTION", response_text.replace("[GENERAL_QUESTION]", "").strip()
        elif "[SYMPTOMS]" in response_text:
            return "SYMPTOMS", response_text.replace("[SYMPTOMS]", "").strip()
        else:
            return "SYMPTOMS", response_text
    except Exception:
        return classify_intent_fallback(user_input), None

def classify_intent_fallback(user_input: str) -> str:
    text = user_input.lower().strip()
    for kw in ["can't breathe","cannot breathe","chest pain","heart attack","unconscious",
           "not breathing","severe bleeding","stroke","overdose","dying","help me",
           "emergency","ambulance","collapsed","someone collapsed","seizure","choking",
           ]:
        if kw in text: return "EMERGENCY"
    for kw in ['hi','hello','hey','good morning','good evening','good afternoon','howdy','greetings']:
        if kw in text: return "GREETING"
    for pattern in [r'^what\b',r'^how\b',r'^why\b',r'^when\b',r'^who\b',r'^explain\b',
                    r'^tell me\b',r'^define\b',r'^describe\b',r'^what is\b',r'^what are\b',
                    r'symptoms of [a-z]',r'causes? of [a-z]',r'treatment (of|for) [a-z]',
                    r'how (is|are|do|does) [a-z]']:
        if re.search(pattern, text): return "GENERAL_QUESTION"
    for pattern in [r'\bi have\b',r'\bi feel\b',r'\bi am\b',r"\bi\'m\b",
                    r'\bmy \w+ (hurt|ache|pain|bleed|swell)',r'\bi (suffer|experience|notice|develop)',
                    r"\bi\'ve been\b",r'\bsince (yesterday|last|this morning)\b',
                    r'\bfor the past\b',r'\bstarted feeling\b']:
        if re.search(pattern, text): return "SYMPTOMS"
    if text.startswith(('what','how','why','explain','tell','define')): return "GENERAL_QUESTION"
    return "SYMPTOMS"

def normalize_question(user_input: str) -> str:
    # تحويل الجمع الشاذ إلى مفرد للمصطلحات الطبية الشائعة
    text = user_input.strip()
    # إزالة s/es الزائدة من المصطلحات الطبية (Anemias -> Anemia)
    text = re.sub(r'\b([A-Z][a-z]+)ias\b', r'\1ia', text)  # Anemias -> Anemia
    text = re.sub(r'\b([A-Z][a-z]{3,})s\b', r'\1', text)   # Diseases -> Disease
    return text



    
def is_vague_question(user_input: str, last_topic: str, llm=None) -> bool:
    normalized = normalize_question(user_input)
    
    if not llm:
        text =normalized.lower().strip().rstrip('?').strip()
        vague_patterns = ['what is', 'what are', 'how is', 'how are',
                          'why is', 'why are', 'tell me', 'explain']
        return text in vague_patterns
    try:
        prompt = f"""You are a question analyzer. Determine if the following question is VAGUE or CLEAR.

A question is VAGUE if it lacks a specific subject, e.g.: "What is it?", "Tell me more", "What are they?"
A question is CLEAR if it contains a specific medical term or topic, e.g.: "What is Diabetes?", "What are the symptoms of Anemia?", "What causes Hypertension?"

Question: "{normalized}"
Reply with ONLY one word: VAGUE or CLEAR"""
        result   = llm.invoke([HumanMessage(content=prompt)])
        response = result.content.strip().upper()
        return "VAGUE" in response
    except Exception:
        return False


def generate_greeting_response() -> str:
    return random.choice([
        "👋 Hello! I'm MediBot, your AI medical assistant.\n\nHow can I help you today? Please describe your symptoms and I'll do my best to help.",
        "👋 Hi there! Welcome to MediBot.\n\nI'm here to help with preliminary medical guidance. What symptoms are you experiencing?",
        "👋 Hello! Good to see you.\n\nI'm your medical assistant. Feel free to describe any symptoms you're having and I'll analyze them for you.",
    ])


def handle_emergency_intent() -> str:
    return ("🚨 **This sounds like a medical emergency!**\n\n"
            "Please call emergency services immediately **(911 / 112 / 999 / 115)**\n"
            "or go to the nearest emergency room.\n\n"
            "Do not rely on this chatbot in an emergency situation.")


# =============================================================================
# Symptom extraction
# =============================================================================

def extract_symptoms_from_text(text: str, disease_data: Dict) -> List[str]:
    text = text.lower()
    all_symptoms = set()
    for info in disease_data.values():
        for symptom in info.get('symptoms', []):
            all_symptoms.add(symptom.lower().split('(')[0].strip())
    return [s for s in all_symptoms if s in text]


def extract_symptoms_with_llm(user_input: str, llm, disease_data: Dict) -> List[str]:
    if not llm: return extract_symptoms_from_text(user_input, disease_data)
    all_symptoms = set()
    for info in disease_data.values():
        for symptom in info.get('symptoms', []):
            all_symptoms.add(symptom.lower().split('(')[0].strip())
    symptom_list = ', '.join(list(all_symptoms)[:50])
    prompt = (f'The user said: "{user_input}"\n\n'
              f'From the known symptom list below, extract ONLY symptoms the user explicitly mentioned.\n'
              f'Known symptoms: {symptom_list}\n\n'
              f'Rules:\n- Return ONLY symptoms clearly and explicitly stated by the user\n'
              f'- Do NOT infer or assume symptoms not directly mentioned\n'
              f'- "fever" means ONLY fever, do NOT add related symptoms\n'
              f'- Maximum 3 symptoms\n- If none found, return: NONE\n'
              f'- Return ONLY a comma-separated list, nothing else.')
    try:
        result    = llm.invoke([HumanMessage(content=prompt)])
        response  = result.content.strip()
        if response == "NONE" or not response:
            return extract_symptoms_from_text(user_input, disease_data)
        extracted = [s.strip().lower() for s in response.split(',') if s.strip()]
        valid     = [s for s in extracted if s in all_symptoms]
        return valid if valid else extract_symptoms_from_text(user_input, disease_data)
    except Exception:
        return extract_symptoms_from_text(user_input, disease_data)


# =============================================================================
# Question generation
# =============================================================================

def generate_question(symptom: str, llm=None) -> str:
    if llm:
        try:
            prompt = f"""You are a friendly medical chatbot having a natural conversation.
Ask the patient if they have this symptom: {symptom}
Rules:
- Sound natural and human, NOT robotic
- Vary your phrasing each time
- Keep it short, one sentence
- End with: (Please answer yes or no)
Return only the question, nothing else."""
            result = llm.invoke([HumanMessage(content=prompt)])
            if result.content.strip(): return result.content.strip()
        except Exception:
            pass
    return random.choice([
        f"❓ Do you have **{symptom}**?\n\n(Please answer **yes** or **no**)",
        f"❓ Are you experiencing **{symptom}**?\n\n(Please answer **yes** or **no**)",
        f"❓ Have you noticed **{symptom}**?\n\n(Please answer **yes** or **no**)",
    ])


# =============================================================================
# Diagnosis generation
# =============================================================================

def generate_llm_diagnosis(confirmed_symptoms, possible_diseases, llm):
    if not llm: return generate_template_diagnosis(confirmed_symptoms, possible_diseases)
    unique_symptoms = list(dict.fromkeys(confirmed_symptoms))
    if not unique_symptoms: return "I couldn't identify any specific conditions based on your answers.", []
    disease_scores = []
    for disease_name, info in possible_diseases.items():
        disease_symptoms      = info.get('symptoms', [])
        matches               = [s for s in unique_symptoms if s in disease_symptoms]
        disease_symptom_count = len(disease_symptoms) if disease_symptoms else 1
        score                 = len(matches) / disease_symptom_count
        disease_scores.append((disease_name, score, matches, info))
    disease_scores.sort(key=lambda x: x[1], reverse=True)
    prompt = (f"You are a medical doctor providing a preliminary assessment.\n\n"
              f"Patient's confirmed symptoms: {', '.join(unique_symptoms)}\n\nTop possible conditions:\n")
    for i, (disease, score, matches, info) in enumerate(disease_scores[:3]):
        prompt += (f"\n{i+1}. {disease} ({score*100:.1f}% match)\n"
                   f"   Matching: {', '.join(matches)}\n"
                   f"   Description: {info.get('description', '')}\n")
    prompt += """
Reply in this exact format, no more:

Dear Patient,

Based on the symptoms you have shared with me, here is a preliminary assessment to help guide you:

**Most likely:** [condition] — one sentence why.
**Also consider:** [condition 2], [condition 3]
**Recommendation:** one sentence of caring advice.

⚠️ *Please note: This is only a preliminary assessment and not a final medical diagnosis. For your health and well-being, we strongly recommend visiting a qualified doctor for a proper evaluation.*
"""
    try:
        result      = llm.invoke([HumanMessage(content=prompt)])
        scores_data = [(d, s) for d, s, _, _ in disease_scores[:3]]
        return result.content.strip(), scores_data
    except Exception:
        fallback        = generate_template_diagnosis(confirmed_symptoms, possible_diseases)
        fallback_scores = [(d, s) for d, s, _, _ in disease_scores[:3]]
        return fallback, fallback_scores


def generate_template_diagnosis(confirmed_symptoms, possible_diseases):
    unique_symptoms = list(dict.fromkeys(confirmed_symptoms))
    if not unique_symptoms: return "I couldn't identify any specific conditions based on your answers."
    disease_scores = []
    for disease_name, info in possible_diseases.items():
        disease_symptoms      = info.get('symptoms', [])
        matches               = [s for s in unique_symptoms if s in disease_symptoms]
        disease_symptom_count = len(disease_symptoms) if disease_symptoms else 1
        score                 = len(matches) / disease_symptom_count
        disease_scores.append((disease_name, score, matches, info))
    disease_scores.sort(key=lambda x: x[1], reverse=True)
    diagnosis  = "## 📋 Preliminary Assessment\n\n"
    diagnosis += f"**Your symptoms:** {', '.join(unique_symptoms)}\n\n**Most likely conditions:**\n\n"
    for i, (disease, score, matches, info) in enumerate(disease_scores[:3]):
        diagnosis += f"### {i+1}. {disease} - {score*100:.1f}% match\n"
        if matches:    diagnosis += f"   ✓ Matching: {', '.join(dict.fromkeys(matches))}\n"
        if info.get('description'): diagnosis += f"   📝 {info['description']}\n"
    diagnosis += "\n### 📌 Recommendations:\n• Rest and stay hydrated\n• Monitor your symptoms\n"
    diagnosis += "• Consult a doctor if symptoms persist or worsen\n\n"
    diagnosis += "---\n*This is an AI-generated assessment. Always consult a healthcare professional.*"
    return diagnosis


# =============================================================================
# SymptomDifferentiator
# =============================================================================

class SymptomDifferentiator:
    def __init__(self, disease_data):
        self.disease_data = disease_data

    def find_best_differentiating_symptom(self, diseases_info, asked_symptoms=None, confirmed_symptoms=None):
        if asked_symptoms    is None: asked_symptoms    = []
        if confirmed_symptoms is None: confirmed_symptoms = []
        symptom_to_diseases = defaultdict(list)
        for disease_name, info in diseases_info.items():
            for symptom in info.get('symptoms', []):
                symptom_to_diseases[symptom].append(disease_name)
        asked_or_confirmed = set(asked_symptoms + confirmed_symptoms)
        available          = [s for s in symptom_to_diseases if s not in asked_or_confirmed]
        best_symptom, best_score, best_example = None, 0, None
        for symptom in available:
            ratio = len(symptom_to_diseases[symptom]) / len(diseases_info)
            score = 1 - abs(ratio - 0.5) * 2
            if score > best_score:
                best_score   = score
                best_symptom = symptom
        return best_symptom, best_score, best_example


# =============================================================================
# UI Helpers
# =============================================================================

def get_stage_info():
    """Returns display info for the current diagnostic stage."""
    stage = st.session_state.get("stage", "initial")
    q_count = st.session_state.get("question_count", 0)
    max_q = MAX_QUESTIONS
    stages = {
        "initial":       ("💬", "Ready", "Ask a question or describe symptoms", ""),
        "questioning":   ("🔍", f"Diagnosing", f"Question {q_count} of ~{max_q}", "progress"),
        "clarifying":    ("❓", "Clarifying", "Waiting for your confirmation", ""),
        "asking_retry":  ("🔄", "Refining", "Narrowing down results", ""),
        "final":         ("✅", "Complete", "Generating diagnosis", ""),
    }
    return stages.get(stage, stages["initial"])


def render_markdown_to_html(text: str) -> str:
    """Convert basic markdown to HTML for chat bubbles."""
    # Bold
    text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
    # Italic
    text = re.sub(r'\*(.*?)\*', r'<em>\1</em>', text)
    # Headers
    text = re.sub(r'^### (.*?)$', r'<h4>\1</h4>', text, flags=re.MULTILINE)
    text = re.sub(r'^## (.*?)$', r'<h3>\1</h3>', text, flags=re.MULTILINE)
    # Bullet points
    text = re.sub(r'^[•\-] (.*?)$', r'<li>\1</li>', text, flags=re.MULTILINE)
    text = re.sub(r'(<li>.*?</li>)', r'<ul>\1</ul>', text, flags=re.DOTALL)
    text = re.sub(r'</ul>\s*<ul>', '', text)
    # Line breaks
    text = text.replace('\n', '<br>')
    return text


# =============================================================================
# Main App
# =============================================================================

def main():
    st.set_page_config(
        page_title="MediBot — AI Medical Assistant",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # =========================================================================
    # Global CSS
    # =========================================================================
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display:ital@0;1&display=swap');

    :root {
        --c-bg:         #F2F6FF;
        --c-surface:    #FFFFFF;
        --c-navy:       #0B1E4B;
        --c-blue:       #1A52B0;
        --c-sky:        #2D8EFF;
        --c-sky-light:  #E8F3FF;
        --c-sky-border: #B8D6FF;
        --c-green:      #16A34A;
        --c-amber:      #D97706;
        --c-red:        #DC2626;
        --c-text:       #1E2A3A;
        --c-muted:      #6B7E99;
        --c-border:     #DDE6F5;
        --radius-sm:    8px;
        --radius-md:    14px;
        --radius-lg:    20px;
        --shadow-sm:    0 1px 4px rgba(11,30,75,0.07);
        --shadow-md:    0 4px 16px rgba(11,30,75,0.1);
        --shadow-lg:    0 8px 32px rgba(11,30,75,0.13);
    }

    *, *::before, *::after { box-sizing: border-box; }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--c-text);
    }

    .stApp {
        background: var(--c-bg);
    }

    /* ── Hide Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }
    [data-testid="collapsedControl"] { visibility: visible !important; display: block !important; }
     [data-testid="stSidebarCollapsedControl"] { 
    visibility: visible !important; 
    display: block !important;
    background: var(--c-blue) !important;
    border-radius: 8px !important;
    color: white !important;
    }
                button.e27ue8x15 {
            visibility: visible !important;
            display: block !important;
            background: var(--c-blue) !important;
            border-radius: 8px !important;
        }

        button.e27ue8x15 svg {
            fill: white !important;
        }

    [data-testid="stSidebarCollapsedControl"] svg {
        fill: white !important;
        color: white !important;
    }
    .block-container { padding-top: 0 !important; padding-bottom: 1rem !important; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: var(--c-navy) !important;
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    section[data-testid="stSidebar"] > div { padding: 0 !important; }
    section[data-testid="stSidebar"] * { color: rgba(255,255,255,0.9) !important; }

    .sb-inner { padding: 1.5rem 1.2rem; }

    /* Brand */
    .sb-brand { display: flex; align-items: center; gap: 12px; margin-bottom: 1.5rem; padding-bottom: 1.2rem; border-bottom: 1px solid rgba(255,255,255,0.08); }
    .sb-brand-icon { width: 44px; height: 44px; background: var(--c-sky); border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 20px; flex-shrink: 0; box-shadow: 0 4px 12px rgba(45,142,255,0.4); }
    .sb-brand-name { font-size: 1.1rem; font-weight: 700; margin: 0; line-height: 1.2; }
    .sb-brand-sub  { font-size: 0.7rem; opacity: 0.45; margin: 0; }

    /* Section header */
    .sb-label { font-size: 0.62rem; text-transform: uppercase; letter-spacing: 2px; opacity: 0.35; margin: 0 0 10px; font-weight: 600; }

    /* Stat cards */
    .sb-stat { background: rgba(45,142,255,0.1); border: 1px solid rgba(45,142,255,0.18); border-radius: var(--radius-md); padding: 12px 14px; margin-bottom: 8px; transition: background 0.2s; }
    .sb-stat:hover { background: rgba(45,142,255,0.16); }
    .sb-stat-label { font-size: 0.65rem; opacity: 0.45; text-transform: uppercase; letter-spacing: 1px; }
    .sb-stat-value { font-size: 1.15rem; font-weight: 700; color: var(--c-sky) !important; line-height: 1.3; }
    .sb-stat-sub   { font-size: 0.65rem; opacity: 0.35; }

    /* Status badge in sidebar */
    .sb-status { display: flex; align-items: center; gap: 8px; background: rgba(22,163,74,0.12); border: 1px solid rgba(22,163,74,0.25); border-radius: 20px; padding: 6px 12px; margin-bottom: 1rem; }
    .sb-status-dot { width: 7px; height: 7px; background: #4ade80; border-radius: 50%; flex-shrink: 0; animation: pulse 2s infinite; }
    @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.6;transform:scale(0.85)} }
    .sb-status-text { font-size: 0.72rem; font-weight: 500; }

    /* Stage progress in sidebar */
    .sb-stage { background: rgba(45,142,255,0.08); border: 1px solid rgba(45,142,255,0.15); border-radius: var(--radius-md); padding: 10px 14px; margin-bottom: 1rem; }
    .sb-stage-title { font-size: 0.78rem; font-weight: 600; margin-bottom: 2px; }
    .sb-stage-sub { font-size: 0.65rem; opacity: 0.45; }

    /* Symptom tags */
    .sb-tag { display: inline-block; background: rgba(45,142,255,0.2); border: 1px solid rgba(45,142,255,0.35); border-radius: 20px; padding: 3px 10px; font-size: 0.68rem; margin: 2px; font-weight: 500; }

    /* Score bars */
    .score-item { margin-bottom: 10px; }
    .score-name { font-size: 0.72rem; font-weight: 600; margin-bottom: 4px; }
    .score-track { height: 5px; background: rgba(255,255,255,0.1); border-radius: 10px; overflow: hidden; }
    .score-fill  { height: 5px; background: linear-gradient(90deg, var(--c-sky), #60b2ff); border-radius: 10px; transition: width 0.6s ease; }
    .score-pct   { font-size: 0.62rem; opacity: 0.4; margin-top: 2px; }

    .sb-divider { height: 1px; background: rgba(255,255,255,0.07); margin: 1rem 0; }
    .sb-footer  { text-align: center; opacity: 0.2; font-size: 0.6rem; padding-top: 1rem; }

    /* ── Main area ── */
    .main-wrap { max-width: 860px; margin: 0 auto; padding: 1.2rem 1rem 0; }

    /* Top bar */
    .topbar {
        background: linear-gradient(135deg, var(--c-navy) 0%, var(--c-blue) 60%, var(--c-sky) 100%);
        border-radius: var(--radius-lg);
        padding: 1.2rem 1.6rem;
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 1rem;
        box-shadow: var(--shadow-lg);
        position: relative;
        overflow: hidden;
    }
    .topbar::before {
        content: '';
        position: absolute;
        top: -30px; right: -30px;
        width: 120px; height: 120px;
        background: rgba(255,255,255,0.04);
        border-radius: 50%;
    }
    .topbar-icon { width: 44px; height: 44px; background: rgba(255,255,255,0.15); border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 20px; flex-shrink: 0; }
    .topbar-title { color: white; font-size: 1.2rem; font-weight: 700; margin: 0; font-family: 'DM Serif Display', serif; }
    .topbar-sub   { color: rgba(255,255,255,0.6); font-size: 0.75rem; margin: 1px 0 0; }
    .topbar-badge { margin-left: auto; background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.2); border-radius: 20px; padding: 5px 12px; display: flex; align-items: center; gap: 7px; flex-shrink: 0; }
    .topbar-dot   { width: 6px; height: 6px; background: #4ade80; border-radius: 50%; animation: pulse 2s infinite; }
    .topbar-badge-text { color: white; font-size: 0.7rem; font-weight: 500; }

    /* Quick chips */
    .chips-label { font-size: 0.68rem; color: var(--c-muted); text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 6px; font-weight: 600; }

    /* Chat window */
    .chat-window {
        background: var(--c-surface);
        border: 1px solid var(--c-border);
        border-radius: var(--radius-lg);
        padding: 1.2rem;
        min-height: 420px;
        max-height: 500px;
        overflow-y: auto;
        margin-bottom: 0.8rem;
        box-shadow: var(--shadow-sm);
        scroll-behavior: smooth;
    }
    .chat-window::-webkit-scrollbar { width: 4px; }
    .chat-window::-webkit-scrollbar-thumb { background: var(--c-sky-border); border-radius: 10px; }

    /* Welcome screen */
    .welcome-wrap { text-align: center; padding: 3rem 1rem 2rem; }
    .welcome-icon { font-size: 3rem; margin-bottom: 12px; display: block; }
    .welcome-title { font-family: 'DM Serif Display', serif; color: var(--c-blue); font-size: 1.2rem; margin-bottom: 8px; }
    .welcome-text { color: var(--c-muted); font-size: 0.82rem; line-height: 1.8; }
    .welcome-hints { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-top: 1.2rem; }
    .hint-chip { background: var(--c-sky-light); border: 1px solid var(--c-sky-border); border-radius: 20px; padding: 5px 12px; font-size: 0.72rem; color: var(--c-blue); font-weight: 500; }

    /* Messages */
    .msg-row { display: flex; align-items: flex-end; gap: 8px; margin-bottom: 14px; animation: msg-in 0.2s ease; }
    @keyframes msg-in { from{opacity:0;transform:translateY(6px)} to{opacity:1;transform:translateY(0)} }
    .msg-row.user-row { flex-direction: row-reverse; }

    .avatar { width: 32px; height: 32px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 13px; flex-shrink: 0; }
    .avatar-bot  { background: var(--c-sky-light); border: 1px solid var(--c-sky-border); }
    .avatar-user { background: var(--c-sky); }

    .msg-col { max-width: 75%; min-width: 0; }
    .bubble { padding: 10px 14px; border-radius: 16px; font-size: 0.83rem; line-height: 1.7; word-wrap: break-word; }
    .bubble-bot  { background: #F5F9FF; border: 1px solid var(--c-border); border-bottom-left-radius: 4px; color: var(--c-text); }
    .bubble-user { background: var(--c-blue); color: white; border-bottom-right-radius: 4px; }
    .bubble-bot h3, .bubble-bot h4 { margin: 8px 0 4px; color: var(--c-blue); font-size: 0.9rem; }
    .bubble-bot ul { margin: 4px 0; padding-left: 16px; }
    .bubble-bot li { margin-bottom: 2px; }
    .msg-time { font-size: 0.58rem; color: var(--c-muted); margin-top: 3px; }
    .user-row .msg-time { text-align: right; }

    /* Emergency bubble */
    .bubble-emergency { background: #FEF2F2; border: 1px solid #FCA5A5; border-radius: 16px; border-bottom-left-radius: 4px; padding: 10px 14px; font-size: 0.83rem; line-height: 1.7; color: #7F1D1D; }

    /* Disclaimer */
    .disclaimer {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-radius: var(--radius-md);
        padding: 8px 14px;
        font-size: 0.7rem;
        color: #92400E;
        text-align: center;
        margin-top: 8px;
    }

    /* Streamlit button overrides */
    div[data-testid="stButton"] button {
        background: var(--c-blue) !important;
        color: white !important;
        border: none !important;
        border-radius: var(--radius-sm) !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
        transition: all 0.18s !important;
        padding: 0.4rem 0.8rem !important;
    }
    div[data-testid="stButton"] button:hover {
        background: var(--c-sky) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(45,142,255,0.3) !important;
    }

    /* Chat input */
    div[data-testid="stChatInput"] {
        border: 1.5px solid var(--c-sky-border) !important;
        border-radius: var(--radius-md) !important;
        background: var(--c-surface) !important;
        box-shadow: var(--shadow-sm) !important;
        transition: border-color 0.2s, box-shadow 0.2s !important;
    }
    div[data-testid="stChatInput"]:focus-within {
        border-color: var(--c-sky) !important;
        box-shadow: 0 0 0 3px rgba(45,142,255,0.15) !important;
    }
    div[data-testid="stChatInput"] textarea {
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.88rem !important;
    }
                section[data-testid="stSidebar"] .sb-stat-value {
    color: #2D8EFF !important;
    }

    section[data-testid="stSidebar"] .sb-label {
        color: rgba(255,255,255,0.5) !important;
    }

    section[data-testid="stSidebar"] .sb-stage-title,
    section[data-testid="stSidebar"] .sb-stage-sub,
    section[data-testid="stSidebar"] .sb-stat-label,
    section[data-testid="stSidebar"] .sb-stat-sub,
    section[data-testid="stSidebar"] .sb-status-text,
    section[data-testid="stSidebar"] .sb-brand-name,
    section[data-testid="stSidebar"] .sb-brand-sub,
    section[data-testid="stSidebar"] .score-name,
    section[data-testid="stSidebar"] .score-pct,
    section[data-testid="stSidebar"] .sb-tag,
    section[data-testid="stSidebar"] .sb-footer {
        color: rgba(255,255,255,0.85) !important;
    }

    section[data-testid="stSidebar"] .score-track {
        background: rgba(255,255,255,0.1) !important;
    }
                .score-disease { font-size: 0.72rem; font-weight: 600; margin-bottom: 4px; color: white !important; }
        .score-bar-bg  { height: 5px; background: rgba(255,255,255,0.1); border-radius: 10px; overflow: hidden; }
        .score-bar-fill { height: 5px; background: linear-gradient(90deg, #2D8EFF, #60b2ff); border-radius: 10px; }
        .score-bar-wrap { margin-bottom: 10px; }

    /* Spinner */
    .stSpinner > div { border-top-color: var(--c-sky) !important; }

    /* Expander */
    details { border: 1px solid var(--c-border) !important; border-radius: var(--radius-md) !important; background: var(--c-surface) !important; }
    summary { font-weight: 600; font-size: 0.82rem; color: var(--c-blue) !important; }
    </style>
    """, unsafe_allow_html=True)

    # =========================================================================
    # Initialize session state
    # =========================================================================
    vectorstore, disease_data = get_vectorstore_and_data()
    llm = load_llm()
    if not vectorstore or not disease_data:
        st.stop()

    defaults = {
        "messages": [], "confirmed_symptoms": [], "asked_symptoms": [],
        "denied_symptoms": [], "question_count": 0, "possible_diseases": {},
        "last_topic": "", "pending_vague_question": "", "stage": "initial",
        "current_symptom_question": None, "retry_count": 0,
        "last_confirmed_symptoms": [], "last_scores_data": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if "differentiator" not in st.session_state:
        st.session_state.differentiator = SymptomDifferentiator(disease_data)

    # =========================================================================
    # Sidebar
   
    # Sidebar
    # =========================================================================
    with st.sidebar:
        mode_label = "Llama-3 Enhanced" if llm else "⚠️ Fallback Mode"
        mode_sub   = "RAG · Intent · Diagnosis" if llm else "Keyword-based"
        

        # Brand and stats section - كل شيء في markdown واحد
        # Brand and stats section
        sidebar_html = f"""
        <style>
        body {{ margin: 0; font-family: 'DM Sans', sans-serif; }}
        .sb-inner {{ padding: 1rem; }}
        .sb-brand {{ display: flex; align-items: center; gap: 12px; margin-bottom: 1.2rem; padding-bottom: 1rem; border-bottom: 1px solid rgba(255,255,255,0.1); }}
        .sb-brand-icon {{ width: 40px; height: 40px; background: #2D8EFF; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 18px; flex-shrink: 0; }}
        .sb-brand-name {{ font-size: 1rem; font-weight: 700; color: white; margin: 0; }}
        .sb-brand-sub  {{ font-size: 0.68rem; color: rgba(255,255,255,0.4); margin: 0; }}
        .sb-status {{ display: flex; align-items: center; gap: 8px; background: rgba(22,163,74,0.15); border: 1px solid rgba(22,163,74,0.3); border-radius: 20px; padding: 5px 10px; margin-bottom: 1rem; }}
        .sb-status-dot {{ width: 7px; height: 7px; background: #4ade80; border-radius: 50%; animation: pulse 2s infinite; flex-shrink: 0; }}
        .sb-status-text {{ font-size: 0.7rem; color: rgba(255,255,255,0.85); font-weight: 500; }}
        @keyframes pulse {{ 0%,100%{{opacity:1}} 50%{{opacity:0.5}} }}
        .sb-label {{ font-size: 0.6rem; text-transform: uppercase; letter-spacing: 2px; color: rgba(255,255,255,0.35); margin: 0 0 8px; font-weight: 600; }}
        .sb-stage {{ background: rgba(45,142,255,0.1); border: 1px solid rgba(45,142,255,0.2); border-radius: 10px; padding: 9px 12px; margin-bottom: 1rem; }}
        .sb-stage-title {{ font-size: 0.78rem; font-weight: 600; color: white; margin-bottom: 2px; }}
        .sb-stage-sub {{ font-size: 0.63rem; color: rgba(255,255,255,0.4); }}
        .sb-divider {{ height: 1px; background: rgba(255,255,255,0.07); margin: 12px 0; }}
        .sb-stat {{ background: rgba(45,142,255,0.1); border: 1px solid rgba(45,142,255,0.18); border-radius: 10px; padding: 10px 12px; margin-bottom: 7px; }}
        .sb-stat-label {{ font-size: 0.62rem; color: rgba(255,255,255,0.4); text-transform: uppercase; letter-spacing: 1px; }}
        .sb-stat-value {{ font-size: 1.1rem; font-weight: 700; color: #2D8EFF; line-height: 1.3; }}
        .sb-stat-sub {{ font-size: 0.62rem; color: rgba(255,255,255,0.3); }}
        .sb-tag {{ display: inline-block; background: rgba(45,142,255,0.2); border: 1px solid rgba(45,142,255,0.35); border-radius: 20px; padding: 2px 9px; font-size: 0.66rem; margin: 2px; color: rgba(255,255,255,0.85); font-weight: 500; }}
        .score-bar-wrap {{ margin-bottom: 9px; }}
        .score-disease {{ font-size: 0.7rem; font-weight: 600; color: white; margin-bottom: 3px; }}
        .score-bar-bg {{ height: 5px; background: rgba(255,255,255,0.1); border-radius: 10px; overflow: hidden; }}
        .score-bar-fill {{ height: 5px; background: linear-gradient(90deg, #2D8EFF, #60b2ff); border-radius: 10px; }}
        .score-pct {{ font-size: 0.6rem; color: rgba(255,255,255,0.35); margin-top: 2px; text-align: right; }}
        </style>

        <div class="sb-inner">
            <div class="sb-brand">
                <div class="sb-brand-icon">🩺</div>
                <div>
                    <div class="sb-brand-name">MediBot AI</div>
                    <div class="sb-brand-sub">AI-Powered Medical Assistant</div>
                </div>
            </div>

            <div class="sb-status">
                <div class="sb-status-dot"></div>
                <span class="sb-status-text">System Online · {mode_label}</span>
            </div>


            
        """

        # Confirmed symptoms
        if st.session_state.confirmed_symptoms or st.session_state.last_confirmed_symptoms:
            symptoms_to_show = st.session_state.confirmed_symptoms or st.session_state.last_confirmed_symptoms
            tags_html = "".join(f'<span class="sb-tag">✓ {s}</span>' for s in symptoms_to_show)
            sidebar_html += f"""
            <div class="sb-divider"></div>
            <div class="sb-label">Confirmed Symptoms</div>
            <div style="margin-bottom:12px">{tags_html}</div>
            """

        # Score bars
        if st.session_state.last_scores_data:
            scores_html = ""
            for disease, score in st.session_state.last_scores_data:
                pct = int(score * 100)
                scores_html += f"""
                <div class="score-bar-wrap">
                    <div class="score-disease">{disease}</div>
                    <div class="score-bar-bg"><div class="score-bar-fill" style="width:{pct}%"></div></div>
                    <div class="score-pct">{pct}%</div>
                </div>"""
            sidebar_html += f"""
            <div class="sb-divider"></div>
            <div class="sb-label">Match Scores</div>
            {scores_html}
            """

        sidebar_html += "</div>"  # close sb-inner

        # ← هنا الفرق الأساسي: components.html بدلاً من st.markdown
        components.html(sidebar_html, height=500, scrolling=True)

       

       

        # Close the sb-inner div
        st.markdown('</div>', unsafe_allow_html=True)

        # Reset button
        if st.button("🔄 New Diagnosis Session", use_container_width=True, key="reset_btn"):
            for key in ['messages','confirmed_symptoms','asked_symptoms','question_count',
                        'denied_symptoms','possible_diseases','stage','current_symptom_question',
                        'last_confirmed_symptoms','pending_vague_question','last_scores_data',
                        'retry_count','last_topic']:
                st.session_state.pop(key, None)
            st.rerun()

        # Footer
        st.markdown('<div class="sb-footer" style="padding-bottom:1rem; text-align:center; opacity:0.5; font-size:0.75rem;">MediBot AI v2.0 · For educational use only</div>', unsafe_allow_html=True)
    # =========================================================================
    # Main Content
    # =========================================================================
    st.markdown('<div class="main-wrap">', unsafe_allow_html=True)

    # Top bar
    st.markdown("""
    <div class="topbar">
        <div class="topbar-icon">🩺</div>
        <div>
            <div class="topbar-title">MediBot — Medical AI Assistant</div>
            <div class="topbar-sub">Describe your symptoms or ask any health question</div>
        </div>
        <div class="topbar-badge">
            <div class="topbar-dot"></div>
            <span class="topbar-badge-text">Online</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Welcome message ───────────────────────────────────────────────────────
    if not st.session_state.messages:
        st.session_state.messages.append({
            "role": "assistant",
            "content": "👋 Hello! I'm MediBot, your AI medical assistant.\n\nI can help you in two ways:\n- **Describe symptoms** you're experiencing and I'll guide you through a diagnostic process\n- **Ask a health question** and I'll answer from a trusted medical source\n\nHow can I help you today?"
        })


    # ── Chat window ───────────────────────────────────────────────────────────
    chat_html = '<div class="chat-window" id="chat-window">'

    if len(st.session_state.messages) == 0:
        chat_html += """
        <div class="welcome-wrap">
            <span class="welcome-icon">👨‍⚕️</span>
            <div class="welcome-title">Hello! How can I help you?</div>
            <div class="welcome-text">Describe your symptoms for a guided diagnostic session,<br>or ask about any medical condition, medication, or treatment.</div>
            <div class="welcome-hints">
                <span class="hint-chip">💊 Medications</span>
                <span class="hint-chip">🦠 Diseases</span>
                <span class="hint-chip">🔬 Symptoms</span>
                <span class="hint-chip">💉 Treatments</span>
            </div>
        </div>"""
    else:
        import time as _time
        for msg in st.session_state.messages:
            content = render_markdown_to_html(msg["content"])
            ts = msg.get("time", "")

            is_emergency = "🚨" in msg["content"] and msg["role"] == "assistant"

            if msg["role"] == "user":
                chat_html += f"""
                <div class="msg-row user-row">
                    <div class="avatar avatar-user">👤</div>
                    <div class="msg-col">
                        <div class="bubble bubble-user">{content}</div>
                        <div class="msg-time" style="text-align:right">{ts}</div>
                    </div>
                </div>"""
            else:
                bubble_class = "bubble-emergency" if is_emergency else "bubble bubble-bot"
                chat_html += f"""
                <div class="msg-row">
                    <div class="avatar avatar-bot">🤖</div>
                    <div class="msg-col">
                        <div class="{bubble_class}">{content}</div>
                        <div class="msg-time">{ts}</div>
                    </div>
                </div>"""

    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)

    # Auto-scroll JS
    st.markdown("""
    <script>
    const cw = document.getElementById('chat-window');
    if (cw) cw.scrollTop = cw.scrollHeight;
    </script>
    """, unsafe_allow_html=True)

    # ── Input ─────────────────────────────────────────────────────────────────
    # Handle quick input injection
   

    user_input = st.chat_input(
        "Ask a health question or describe your symptoms...",
        key="chat_input"
    )

    

    st.markdown("""
    <div class="disclaimer">
        ⚠️ <strong>Disclaimer:</strong> MediBot is for informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)  # close main-wrap

    if not user_input:
        return

    import time as _time
    ts = _time.strftime("%H:%M")
    st.session_state.messages.append({"role": "user", "content": user_input, "time": ts})

    # =========================================================================
    # CLARIFYING STAGE
    # =========================================================================
    if st.session_state.stage == "clarifying":
        answer_text = user_input.lower().strip()
        is_yes = any(w in answer_text for w in ['yes', 'yeah', 'yep', 'y'])
        is_no  = any(w in answer_text for w in ['no', 'nope', 'n'])
        if is_yes:
            last_topic    = st.session_state.get("last_topic", "")
            vague_q       = st.session_state.get("pending_vague_question", "")
            full_question = f"{vague_q.rstrip('?')} of {last_topic}?"
            with st.spinner("📚 Looking up trusted medical source..."):
                book_answer, book_sources = answer_from_book(full_question)
            st.session_state.messages.append({"role": "assistant", "content": book_answer, "time": _time.strftime("%H:%M")})
            if book_sources:
                with st.expander("📚 Source References"):
                    for i, doc in enumerate(book_sources, 1):
                        st.markdown(f"**Reference {i}:**")
                        st.write(doc.page_content[:1000])
            st.session_state.pending_vague_question = ""
            st.session_state.stage = "initial"
        elif is_no:
            st.session_state.messages.append({"role": "assistant", "content": "❓ Could you clarify your question? For example: *'What are the symptoms of influenza?'*", "time": _time.strftime("%H:%M")})
            st.session_state.pending_vague_question = ""
            st.session_state.stage = "initial"
        else:
            st.session_state.messages.append({"role": "assistant", "content": "Please reply with **yes** or **no**.", "time": _time.strftime("%H:%M")})
        st.rerun()
        return

    # =========================================================================
    # ASKING RETRY STAGE
    # =========================================================================
    if st.session_state.stage == "asking_retry":
        answer_text = user_input.lower().strip()
        is_yes = any(w in answer_text for w in ['yes', 'yeah', 'yep', 'y'])
        is_no  = any(w in answer_text for w in ['no', 'nope', 'n'])
        if is_yes:
            st.session_state.retry_count += 1
            confirmed = set(st.session_state.confirmed_symptoms)
            denied    = set(st.session_state.denied_symptoms)
            refined   = {}
            for name, info in disease_data.items():
                disease_symptoms = set(info.get("symptoms", []))
                if not confirmed.issubset(disease_symptoms): continue
                denied_count = len(denied & disease_symptoms)
                total_denied = len(denied)
                if total_denied > 0 and denied_count / total_denied > 0.3: continue
                refined[name] = info
            refined = dict(sorted(refined.items(),
                key=lambda x: sum(1 for s in confirmed if s in x[1].get("symptoms", [])),
                reverse=True)[:10])
            if refined:
                st.session_state.possible_diseases = refined
                already_asked = set(st.session_state.asked_symptoms)
                st.session_state.asked_symptoms = list(already_asked | confirmed | denied)
                st.session_state.question_count = 0
                st.session_state.stage          = "questioning"
                msg = "✅ Narrowed down to **1 condition**. Let me confirm with a few more questions..." if len(refined) == 1 else f"✅ Found **{len(refined)} refined conditions**. Continuing analysis..."
                st.session_state.messages.append({"role": "assistant", "content": msg, "time": _time.strftime("%H:%M")})
                best_symptom, _, _ = st.session_state.differentiator.find_best_differentiating_symptom(
                    refined, st.session_state.asked_symptoms, st.session_state.confirmed_symptoms)
                if best_symptom:
                    question = generate_question(best_symptom, llm)
                    st.session_state.current_symptom_question = best_symptom
                    st.session_state.asked_symptoms.append(best_symptom)
                    st.session_state.messages.append({"role": "assistant", "content": question, "time": _time.strftime("%H:%M")})
                else:
                    st.session_state.stage = "final"
            else:
                confirmed_list = ", ".join(st.session_state.confirmed_symptoms) or "your initial symptom"
                msg = (f"😔 I wasn't able to find matching conditions after refining the analysis.\n\n"
                       f"**Confirmed symptoms:** {confirmed_list}\n\n"
                       f"This may indicate an uncommon condition — please consult a doctor for a proper evaluation.")
                st.session_state.messages.append({"role": "assistant", "content": msg, "time": _time.strftime("%H:%M")})
                for k in ['confirmed_symptoms','asked_symptoms','denied_symptoms','possible_diseases']:
                    st.session_state[k] = [] if k != 'possible_diseases' else {}
                st.session_state.question_count = 0
                st.session_state.retry_count    = 0
                st.session_state.stage          = "initial"
            st.rerun(); return
        elif is_no:
            import time as _time
            scores_data = []
            with st.spinner("🔬 Generating preliminary assessment..."):
                if llm:
                    diagnosis, scores_data = generate_llm_diagnosis(
                        st.session_state.confirmed_symptoms, st.session_state.possible_diseases, llm)
                else:
                    diagnosis = generate_template_diagnosis(
                        st.session_state.confirmed_symptoms, st.session_state.possible_diseases)
            st.session_state.messages.append({"role": "assistant", "content": diagnosis, "time": _time.strftime("%H:%M")})
            st.session_state.last_confirmed_symptoms = st.session_state.confirmed_symptoms.copy()
            st.session_state.last_scores_data        = scores_data.copy() if scores_data else []
            st.session_state.stage              = "initial"
            st.session_state.confirmed_symptoms = []
            st.session_state.asked_symptoms     = []
            st.session_state.question_count     = 0
            st.session_state.possible_diseases  = {}
            st.rerun(); return
        else:
            st.session_state.messages.append({"role": "assistant", "content": "Please reply with **yes** or **no**.", "time": _time.strftime("%H:%M")})
            st.rerun(); return

    # =========================================================================
    # QUESTIONING STAGE
    # =========================================================================
    if st.session_state.stage == "questioning":
        answer_text = user_input.lower().strip()
        is_positive = any(w in answer_text for w in ['yes', 'yeah', 'yep', 'y'])
        if is_positive and st.session_state.current_symptom_question:
            st.session_state.confirmed_symptoms.append(st.session_state.current_symptom_question)
        else:
            denied_symptom = st.session_state.current_symptom_question
            if denied_symptom:
                st.session_state.denied_symptoms.append(denied_symptom)
                st.session_state.possible_diseases = {
                    name: info for name, info in st.session_state.possible_diseases.items()
                    if denied_symptom not in info.get("symptoms", [])
                    or len([s for s in st.session_state.confirmed_symptoms if s in info.get("symptoms", [])]) > 0
                }
                if not st.session_state.possible_diseases:
                    confirmed = set(st.session_state.confirmed_symptoms)
                    if confirmed:
                        st.session_state.possible_diseases = {
                            name: info for name, info in disease_data.items()
                            if any(s in info.get("symptoms", []) for s in confirmed)
                        }
                        msg = "🔄 Refining analysis based on your answers..."
                    else:
                        msg = "I wasn't able to narrow down conditions. Could you describe your symptoms in more detail?"
                        st.session_state.stage = "initial"
                    st.session_state.messages.append({"role": "assistant", "content": msg, "time": _time.strftime("%H:%M")})
                    st.rerun(); return

        st.session_state.question_count += 1
        num_diseases = len(st.session_state.possible_diseases)
        dynamic_max  = max(2, min(MAX_QUESTIONS, num_diseases // 2 + 2))

        if st.session_state.question_count < dynamic_max and num_diseases >= 1:
            best_symptom, _, _ = st.session_state.differentiator.find_best_differentiating_symptom(
                st.session_state.possible_diseases, st.session_state.asked_symptoms, st.session_state.confirmed_symptoms)
            if best_symptom:
                question = generate_question(best_symptom, llm)
                st.session_state.current_symptom_question = best_symptom
                st.session_state.asked_symptoms.append(best_symptom)
                st.session_state.messages.append({"role": "assistant", "content": question, "time": _time.strftime("%H:%M")})
                st.rerun(); return
            else:
                st.session_state.stage = "final"
        else:
            confirmed   = st.session_state.confirmed_symptoms
            denied      = st.session_state.denied_symptoms
            retry_count = st.session_state.get("retry_count", 0)
            if len(confirmed) > 0 and len(denied) > 0 and retry_count < 2:
                confirmed_set = set(confirmed); denied_set = set(denied)
                refined = {}
                for name, info in disease_data.items():
                    disease_symptoms = set(info.get("symptoms", []))
                    if not confirmed_set.issubset(disease_symptoms): continue
                    denied_count = len(denied_set & disease_symptoms)
                    total_denied = len(denied_set)
                    if total_denied > 0 and denied_count / total_denied > 0.3: continue
                    refined[name] = info
                if refined and refined.keys() != st.session_state.possible_diseases.keys():
                    st.session_state.stage = "asking_retry"
                    msg = ("🔄 I can refine the analysis further based on your answers.\n\n"
                           "Would you like me to restart with a more focused set of conditions?\n\n**(yes / no)**")
                    st.session_state.messages.append({"role": "assistant", "content": msg, "time": _time.strftime("%H:%M")})
                    st.rerun(); return
                else:
                    st.session_state.stage = "final"
            else:
                if retry_count >= 2 and len(confirmed) <= 1:
                    confirmed_list = ", ".join(confirmed) or "your initial symptom"
                    msg = (f"😔 After multiple rounds of analysis, I wasn't able to identify a clear match.\n\n"
                           f"**Confirmed symptoms:** {confirmed_list}\n\n"
                           f"Please consult a qualified doctor for a thorough evaluation.")
                    st.session_state.messages.append({"role": "assistant", "content": msg, "time": _time.strftime("%H:%M")})
                    for k in ['confirmed_symptoms','asked_symptoms','denied_symptoms','possible_diseases']:
                        st.session_state[k] = [] if k != 'possible_diseases' else {}
                    st.session_state.question_count = 0
                    st.session_state.retry_count    = 0
                    st.session_state.stage          = "initial"
                    st.rerun(); return
                else:
                    st.session_state.stage = "final"

    # =========================================================================
    # FINAL DIAGNOSIS STAGE
    # =========================================================================
    if st.session_state.stage == "final":
        scores_data = []
        with st.spinner("🔬 Generating preliminary assessment..."):
            if llm:
                diagnosis, scores_data = generate_llm_diagnosis(
                    st.session_state.confirmed_symptoms, st.session_state.possible_diseases, llm)
            else:
                diagnosis = generate_template_diagnosis(
                    st.session_state.confirmed_symptoms, st.session_state.possible_diseases)
        st.session_state.messages.append({"role": "assistant", "content": diagnosis, "time": _time.strftime("%H:%M")})
        st.session_state.last_confirmed_symptoms = st.session_state.confirmed_symptoms.copy()
        st.session_state.last_scores_data        = scores_data.copy() if scores_data else []
        st.session_state.stage              = "initial"
        st.session_state.confirmed_symptoms = []
        st.session_state.asked_symptoms     = []
        st.session_state.question_count     = 0
        st.session_state.possible_diseases  = {}
        st.rerun()

    # =========================================================================
    # INITIAL STAGE
    # =========================================================================
    if st.session_state.stage == "initial":
        if llm:
            with st.spinner("Thinking..."):
                intent, llm_response = classify_intent_with_llm(user_input, llm)
        else:
            intent       = classify_intent_fallback(user_input)
            llm_response = None

        last_topic = st.session_state.get("last_topic", "")
        
        # ✅ EMERGENCY أولاً — قبل أي شيء آخر
        if intent == "EMERGENCY":
            st.session_state.messages.append({"role": "assistant", "content": handle_emergency_intent(), "time": _time.strftime("%H:%M")})
            st.rerun(); return
        
        if intent == "NON_MEDICAL":
            st.session_state.messages.append({
                "role": "assistant",
                "content": "⚕️ I'm a medical assistant. I can only answer health-related questions.\n\nFor example: *'What are the symptoms of Anemia?'*",
                "time": _time.strftime("%H:%M")
            })
            st.rerun()
            return
        if intent == "GENERAL_QUESTION" and is_vague_question(user_input, last_topic, llm):
            if last_topic:
                clarification = (f"❓ Did you mean **{user_input.strip('?')}** of **{last_topic}**?\n\n(Please answer **yes** or **no**)")
                st.session_state.messages.append({"role": "assistant", "content": clarification, "time": _time.strftime("%H:%M")})
                st.session_state.pending_vague_question = user_input
                st.session_state.stage = "clarifying"
            else:
                st.session_state.messages.append({"role": "assistant", "content": "❓ Could you clarify your question? For example: *'What are the symptoms of influenza?'*", "time": _time.strftime("%H:%M")})
            st.rerun(); return

        if intent == "GREETING":
            st.session_state.messages.append({"role": "assistant", "content": llm_response or generate_greeting_response(), "time": _time.strftime("%H:%M")})
            st.rerun(); return


        if intent == "GENERAL_QUESTION":
            if is_vague_question(user_input, last_topic, llm):
                clarification = (f"❓ Did you mean **'{user_input.strip('?')}'** of **'{last_topic}'**?\n\n(Please answer **yes** or **no**)"
                                 if last_topic else "❓ Your question seems incomplete. Could you clarify?\n\nFor example: *'What are the symptoms of influenza?'*")
                st.session_state.messages.append({"role": "assistant", "content": clarification, "time": _time.strftime("%H:%M")})
                if last_topic:
                    st.session_state.pending_vague_question = user_input
                    st.session_state.stage = "clarifying"
                st.rerun(); return
            st.session_state.last_topic = user_input
            with st.spinner("📚 Looking up trusted medical source..."):
                book_answer, book_sources = answer_from_book(user_input)
            st.session_state.messages.append({"role": "assistant", "content": book_answer, "time": _time.strftime("%H:%M")})
            if book_sources:
                with st.expander("📚 Source References"):
                    for i, doc in enumerate(book_sources, 1):
                        st.markdown(f"**Reference {i}:**")
                        st.write(doc.page_content[:1000])
            st.rerun(); return

        # ── SYMPTOMS ──────────────────────────────────────────────────────────
        with st.spinner("🔍 Analyzing your symptoms..."):
            symptoms = extract_symptoms_with_llm(user_input, llm, disease_data)
            st.session_state.initial_symptoms = symptoms
            possible_diseases = {}
            if symptoms:
                initial_symptoms = set(symptoms)
                for disease_name, info in disease_data.items():
                    shared = [s for s in initial_symptoms if s in info.get("symptoms", [])]
                    if shared:
                        possible_diseases[disease_name] = {
                            'name': disease_name, 'symptoms': info.get('symptoms', []),
                            'description': info.get('description', ''), 'category': info.get('category', 'General'),
                            'treatment': info.get('treatment', 'Consult a doctor'), 'match_count': len(shared)
                        }
                possible_diseases = dict(sorted(possible_diseases.items(),
                    key=lambda x: x[1]['match_count'], reverse=True)[:10])
            else:
                docs = vectorstore.similarity_search(user_input, k=10)
                for doc in docs:
                    disease_name = doc.metadata.get('disease_name')
                    if disease_name and disease_name not in possible_diseases:
                        possible_diseases[disease_name] = {
                            'name': disease_name, 'symptoms': doc.metadata.get('symptoms', []),
                            'description': doc.metadata.get('description', ''),
                            'category': doc.metadata.get('category', 'General'),
                            'treatment': doc.metadata.get('treatment', 'Consult a doctor')
                        }
            st.session_state.possible_diseases = possible_diseases
            if symptoms:
                for s in symptoms:
                    if s not in st.session_state.asked_symptoms:     st.session_state.asked_symptoms.append(s)
                    if s not in st.session_state.confirmed_symptoms: st.session_state.confirmed_symptoms.append(s)

        if not possible_diseases:
            st.session_state.messages.append({"role": "assistant", "content": "I couldn't find matching conditions. Could you describe your symptoms in more detail?", "time": _time.strftime("%H:%M")})
            st.rerun(); return

        first_question = None
        if len(possible_diseases) > 1:
            best_symptom, _, _ = st.session_state.differentiator.find_best_differentiating_symptom(
                possible_diseases, st.session_state.asked_symptoms, st.session_state.confirmed_symptoms)
            if best_symptom:
                first_question = generate_question(best_symptom, llm)
                st.session_state.current_symptom_question = best_symptom
                st.session_state.asked_symptoms.append(best_symptom)
                st.session_state.stage = "questioning"

        clean_llm_response = ""
        if llm and possible_diseases:
            ack_prompt = (f'You are a medical assistant chatbot.\nThe user said: "{user_input}"\n\n'
                          f'Based on our database, the most relevant conditions are:\n'
                          f'{", ".join(list(possible_diseases.keys())[:5])}\n\n'
                          f'Respond in 1-2 lines only:\n- Acknowledge the symptom\n'
                          f'- Do NOT mention causes outside the list\n- Do NOT add disclaimers')
            try:
                result             = llm.invoke([HumanMessage(content=ack_prompt)])
                clean_llm_response = result.content.strip()
            except Exception:
                pass

        diseases_list = "\n".join(f"• **{name}**" for name in list(possible_diseases.keys())[:5])
        combined  = f"{clean_llm_response}\n\n" if clean_llm_response else ""
        combined += f"**🔍 Found {len(possible_diseases)} possible conditions:**\n{diseases_list}"
        if first_question: combined += f"\n\n---\n\n{first_question}"

        st.session_state.messages.append({"role": "assistant", "content": combined, "time": _time.strftime("%H:%M")})
        st.rerun()


if __name__ == "__main__":
    main()