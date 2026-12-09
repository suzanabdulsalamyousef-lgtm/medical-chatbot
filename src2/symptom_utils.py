# src/symptom_utils.py
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import streamlit as st

def extract_symptoms_from_text(text: str, disease_data: Dict = None) -> List[str]:
    """استخراج الأعراض من النص باستخدام قاعدة البيانات"""
    text = text.lower()
    
    # إذا كانت قاعدة البيانات متوفرة، استخدم كل الأعراض منها
    if disease_data:
        all_symptoms = set()
        for disease_name, info in disease_data.items():
            for symptom in info.get('symptoms', []):
                # تنظيف الأعراض
                clean_symptom = symptom.lower().split('(')[0].strip()
                all_symptoms.add(clean_symptom)
        
        # البحث في النص
        found = []
        for symptom in all_symptoms:
            if symptom in text and symptom not in found:
                found.append(symptom)
        return found
    
    # إذا لم تكن قاعدة البيانات متوفرة، استخدم القائمة الافتراضية
    common_symptoms = [
        'fever', 'cough', 'headache', 'fatigue', 'nausea', 'vomiting',
        'diarrhea', 'pain', 'rash', 'dizziness', 'chills', 'sore throat',
        'runny nose', 'chest pain', 'shortness of breath', 'muscle aches',
        'joint pain', 'back pain', 'stomach pain', 'loss of appetite',
        'weight loss', 'night sweats', 'weakness', 'numbness'
    ]
    
    found = []
    for symptom in common_symptoms:
        if symptom in text and symptom not in found:
            found.append(symptom)
    
    return found


class SymptomDifferentiator:
    """التفريق بين الأمراض بناءً على الأعراض"""
    
    def __init__(self, disease_data):
        self.disease_data = disease_data
        
    def find_best_differentiating_symptom(self, 
                                         diseases_info: Dict[str, Dict], 
                                         asked_symptoms: List[str] = None,
                                         confirmed_symptoms: List[str] = None) -> Tuple[Optional[str], float, Optional[str]]:
        """إيجاد أفضل سؤال لطرحه على المستخدم"""
        if asked_symptoms is None:
            asked_symptoms = []
        if confirmed_symptoms is None:
            confirmed_symptoms = []
        
        all_symptoms = set()
        symptom_to_diseases = defaultdict(list)
        
        for disease_name, info in diseases_info.items():
            for symptom in info.get('symptoms', []):
                all_symptoms.add(symptom)
                symptom_to_diseases[symptom].append(disease_name)
        
        # استبعاد الأعراض التي تم سؤالها أو تأكيدها
        asked_or_confirmed = set(asked_symptoms + confirmed_symptoms)
        available_symptoms = [
            s for s in all_symptoms 
            if s not in asked_or_confirmed
        ]
        
        if not available_symptoms:
            return None, 0, None
        
        best_symptom = None
        best_score = 0
        best_example = None
        
        for symptom in available_symptoms:
            diseases_with = len(symptom_to_diseases[symptom])
            total_diseases = len(diseases_info)
            
            if total_diseases == 0:
                continue
            
            ratio = diseases_with / total_diseases
            score = 1 - abs(ratio - 0.5) * 2
            
            if score > best_score:
                best_score = score
                best_symptom = symptom
                
                if len(symptom_to_diseases[symptom]) >= 2:
                    best_example = f" (helps distinguish between {symptom_to_diseases[symptom][0]} and {symptom_to_diseases[symptom][1]})"
        
        return best_symptom, best_score, best_example
    
    def filter_diseases_by_answer(self, 
                                  diseases_info: Dict[str, Dict], 
                                  symptom: str, 
                                  answer: bool) -> Dict[str, Dict]:
        """تصفية الأمراض بناءً على الإجابة"""
        filtered = {}
        
        for disease_name, info in diseases_info.items():
            disease_symptoms = info.get('symptoms', [])
            has_symptom = symptom in disease_symptoms
            
            if (answer and has_symptom) or (not answer and not has_symptom):
                filtered[disease_name] = info
        
        return filtered