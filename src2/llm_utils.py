# src/llm_utils.py
import random
from typing import List, Dict
import streamlit as st

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import HumanMessage

from .config import HUGGINGFACE_REPO_ID, HUGGINGFACEHUB_API_TOKEN

@st.cache_resource
def load_llm():
    """تحميل نموذج LLM من HuggingFace"""
    if not HUGGINGFACEHUB_API_TOKEN:
        st.warning("HuggingFace API token not found. LLM features will be disabled.")
        return None
    
    llm = HuggingFaceEndpoint(
        repo_id=HUGGINGFACE_REPO_ID,
        temperature=0.3,
        max_new_tokens=256,
        huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    )
    return ChatHuggingFace(llm=llm)


def generate_llm_question(symptom: str, context_diseases: List[str], llm) -> str:
    """توليد سؤال قصير وطبيعي"""
    
    if not llm:
        return generate_template_question(symptom)
    
    prompt = f"""
    Generate ONE short, conversational question about '{symptom}' for a patient.
    Keep it under 15 words. Be direct but friendly.
    
    Examples:
    - "Have you had any {symptom} lately?"
    - "Are you experiencing {symptom}?"
    - "How has your {symptom} been?"
    
    Question:
    """
    
    try:
        result = llm.invoke([HumanMessage(content=prompt)])
        question = result.content.strip()
        if not question.endswith('?'):
            question += '?'
        return f"❓ {question}\n\n(Please answer **yes** or **no**)"
    except:
        return generate_template_question(symptom)


def generate_template_question(symptom: str) -> str:
    """توليد سؤال من القالب"""
    questions = [
        f"❓ Do you have **{symptom}**?",
        f"❓ Are you experiencing **{symptom}**?",
        f"❓ Do you suffer from **{symptom}**?",
    ]
    
    question = random.choice(questions)
    question += "\n\n(Please answer **yes** or **no**)"
    return question


def generate_llm_diagnosis(confirmed_symptoms: List[str], 
                          possible_diseases: Dict[str, Dict], 
                          llm) -> str:
    """توليد تشخيص مفصل باستخدام LLM"""
    
    if not llm:
        return generate_template_diagnosis(confirmed_symptoms, possible_diseases)
    
    # إزالة التكرار من الأعراض
    unique_symptoms = []
    for s in confirmed_symptoms:
        if s not in unique_symptoms:
            unique_symptoms.append(s)
    
    if not unique_symptoms:
        return "I couldn't identify any specific conditions based on your answers."
    
    # حساب التطابق الأساسي
    disease_scores = []
    for disease_name, info in possible_diseases.items():
        disease_symptoms = info.get('symptoms', [])
        matches = [s for s in unique_symptoms if s in disease_symptoms]
        score = len(matches) / len(unique_symptoms) if unique_symptoms else 0
        disease_scores.append((disease_name, score, matches, info))
    
    disease_scores.sort(key=lambda x: x[1], reverse=True)
    
    # إعداد prompt لـ LLM
    prompt = f"""
    You are a medical doctor providing a preliminary assessment based on symptoms.
    
    Patient's confirmed symptoms: {', '.join(unique_symptoms)}
    
    Top possible conditions with match scores:
    """
    
    for i, (disease, score, matches, info) in enumerate(disease_scores[:3]):
        prompt += f"""
    {i+1}. {disease} ({score*100:.1f}% match)
       - Matching symptoms: {', '.join(matches)}
       - Description: {info.get('description', 'No description')}
       - Category: {info.get('category', 'General')}
    """
    
    prompt += """
    Please provide a preliminary assessment that includes:
    1. A disclaimer that this is not a medical diagnosis
    2. The most likely condition with explanation
    3. Other possibilities to consider
    4. General recommendations
    
    Keep the response professional but empathetic.
    """
    
    try:
        result = llm.invoke([HumanMessage(content=prompt)])
        diagnosis = result.content.strip()
        
        # Add disclaimer if not present
        if "disclaimer" not in diagnosis.lower():
            diagnosis += "\n\n---\n*This is an AI-generated preliminary assessment. Always consult a healthcare professional for accurate medical advice.*"
        
        return diagnosis
    except:
        return generate_template_diagnosis(confirmed_symptoms, possible_diseases)


def generate_template_diagnosis(confirmed_symptoms: List[str], possible_diseases: Dict[str, Dict]) -> str:
    """توليد تشخيص من القالب"""
    unique_symptoms = []
    for s in confirmed_symptoms:
        if s not in unique_symptoms:
            unique_symptoms.append(s)
    
    if not unique_symptoms:
        return "I couldn't identify any specific conditions based on your answers."
    
    disease_scores = []
    for disease_name, info in possible_diseases.items():
        disease_symptoms = info.get('symptoms', [])
        matches = [s for s in unique_symptoms if s in disease_symptoms]
        score = len(matches) / len(unique_symptoms) if unique_symptoms else 0
        disease_scores.append((disease_name, score, matches, info))
    
    disease_scores.sort(key=lambda x: x[1], reverse=True)
    
    diagnosis = "## 📋 Preliminary Assessment\n\n"
    
    if unique_symptoms:
        diagnosis += f"**Your symptoms:** {', '.join(unique_symptoms)}\n\n"
    
    diagnosis += "**Most likely conditions:**\n\n"
    
    for i, (disease, score, matches, info) in enumerate(disease_scores[:3]):
        diagnosis += f"### {i+1}. {disease} - {score*100:.1f}% match\n"
        if matches:
            unique_matches = []
            for m in matches:
                if m not in unique_matches:
                    unique_matches.append(m)
            diagnosis += f"   ✓ Matching: {', '.join(unique_matches)}\n"
        if info.get('description'):
            diagnosis += f"   📝 {info['description']}\n"
        if info.get('treatment'):
            diagnosis += f"   💊 Treatment: {info['treatment']}\n"
    
    diagnosis += "\n"
    diagnosis += "### 📌 General Recommendations:\n"
    diagnosis += "• Rest and stay hydrated\n"
    diagnosis += "• Monitor your symptoms\n"
    diagnosis += "• Consult a doctor if symptoms persist or worsen\n\n"
    
    diagnosis += "---\n"
    diagnosis += "*This is an AI-generated assessment. Always consult a healthcare professional.*"
    
    return diagnosis