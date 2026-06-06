import re
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import urllib.parse  

# File processing libraries
from pypdf import PdfReader
from docx import Document

# ----------------------------------------------------
# 1. Premium Page Configuration
# ----------------------------------------------------
st.set_page_config(
    page_title="TalentInsight AI | Enterprise Resume Analytics",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------
# 2. Text Extraction & Cleaning Helper Functions
# ----------------------------------------------------
def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = text.lower()
    return text

def extract_text_from_pdf(file_file):
    try:
        reader = PdfReader(file_file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text: text += page_text + " "
        return text
    except: return ""

def extract_text_from_docx(file_file):
    try:
        doc = Document(file_file)
        return " ".join([para.text for para in doc.paragraphs])
    except: return ""

# ----------------------------------------------------
# 3. Advanced Feature Extractor Engine
# ----------------------------------------------------
def analyze_resume_depth(text, domain):
    text_lower = text.lower()
    
    domain_skills = {
        "Data Science": ["python", "sql", "machine learning", "ml", "deep learning", "tableau", "power bi", "scikit-learn", "tensorflow", "pytorch", "pandas", "numpy"],
        "Web Designing": ["html", "css", "javascript", "react", "angular", "vue", "node.js", "django", "flask", "ui/ux", "figma"],
        "Java Developer": ["java", "spring boot", "hibernate", "microservices", "maven", "api", "sql", "android", "kotlin", "git", "docker"],
        "INFORMATION-TECHNOLOGY": ["networking", "cybersecurity", "cloud", "aws", "linux", "sql", "git", "python", "devops", "agile", "management"]
    }
    
    lookup_domain = "INFORMATION-TECHNOLOGY" if domain.upper() in ["INFORMATION-TECHNOLOGY", "IT"] else domain
    target_pool = domain_skills.get(lookup_domain, ["communication", "management", "agile", "git", "sql", "linux", "python"])
    
    found_skills = [skill for skill in target_pool if skill in text_lower]
    missing_skills = [skill for skill in target_pool if skill not in text_lower]
    
    specific_role = f"Junior {domain} Specialist"
    if "DATA" in domain.upper():
        if any(x in text_lower for x in ["power bi", "tableau", "excel"]): specific_role = "Data Analyst"
        elif any(x in text_lower for x in ["deep learning", "tensorflow", "pytorch"]): specific_role = "Machine Learning Engineer"
        else: specific_role = "Data Scientist"
    elif "WEB" in domain.upper() or "DESIGN" in domain.upper():
        if any(x in text_lower for x in ["node.js", "django", "express"]): specific_role = "Full Stack Developer"
        elif any(x in text_lower for x in ["react", "angular", "html"]): specific_role = "Frontend Developer"
    elif "JAVA" in domain.upper():
        if "android" in text_lower: specific_role = "Android App Developer"
        elif "spring boot" in text_lower: specific_role = "Backend Java Engineer"
    elif "INFORMATION" in domain.upper() or "IT" in domain.upper():
        if any(x in text_lower for x in ["aws", "azure", "cloud"]): specific_role = "Cloud Support Engineer"
        elif any(x in text_lower for x in ["cybersecurity", "security", "firewall"]): specific_role = "Information Security Analyst"
        else: specific_role = "IT Systems Administrator"

    base_score = 45
    if len(target_pool) > 0:
        base_score += min(int((len(found_skills) / len(target_pool)) * 40), 40)
    if len(text.split()) >= 150: base_score += 10   
    if any(x in text_lower for x in ["experience", "history", "work", "internship"]): base_score += 5
    ats_score = min(base_score, 100)
    
    return {
        "role": specific_role,
        "found": found_skills,
        "missing": missing_skills,
        "score": ats_score
    }

# ----------------------------------------------------
# 4. Cached ML Model Pipeline
# ----------------------------------------------------
@st.cache_resource
def load_and_train_model():
    try:
        data = pd.read_csv("Resume.csv")
        data.columns = data.columns.str.strip()
        data['Resume_str'] = data['Resume_str'].apply(clean_text)
        
        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform(data['Resume_str'])
        y = data['Category']
        
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
        model = MultinomialNB()
        model.fit(X_train, y_train)
        return vectorizer, model, None
    except Exception as e:
        return None, None, str(e)

vectorizer, model, error_msg = load_and_train_model()

# ----------------------------------------------------
# 5. Fixed Pure-Black CSS Layout Customization
# ----------------------------------------------------
st.markdown("""
    <style>
    /* Force absolute pitch black canvas across app layers */
    .stApp, [data-testid="stSidebar"], [data-testid="stHeader"] { 
        background-color: #000000 !important; 
    }
    
    /* Input element styling styling */
    [data-testid="stFileUploadDropzone"] {
        background-color: #09090B !important;
        border: 1px dashed #27272A !important;
    }
    
    /* Dynamic Text element rendering colors */
    h1, h2, h3, p, span, label, [data-testid="stMarkdownContainer"] p { 
        color: #FFFFFF !important; 
    }
    
    .header-banner {
        background: linear-gradient(135deg, #09090B 0%, #18181B 100%);
        border: 1px solid #27272A;
        padding: 30px;
        border-radius: 14px;
        margin-bottom: 25px;
    }
    
    /* Clean, non-nesting custom cards */
    .pro-card {
        background-color: #09090B;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #27272A;
        margin-top: 5px;
        margin-bottom: 5px;
    }
    
    .metric-label { 
        font-size: 11px; 
        color: #A1A1AA !important; 
        text-transform: uppercase; 
        font-weight: 700; 
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    
    .metric-value { 
        font-size: 22px; 
        font-weight: 800; 
    }
    
    .skill-badge {
        display: inline-block;
        background-color: rgba(14, 165, 233, 0.15);
        color: #38BDF8 !important;
        padding: 5px 12px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
        margin: 4px;
        border: 1px solid rgba(14, 165, 233, 0.3);
    }
    .missing-badge {
        display: inline-block;
        background-color: rgba(239, 68, 68, 0.12);
        color: #FCA5A5 !important;
        padding: 5px 12px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
        margin: 4px;
        border: 1px solid rgba(239, 68, 68, 0.25);
    }
    
    .portal-link {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 10px 18px;
        margin-right: 8px;
        margin-bottom: 5px;
        border-radius: 6px;
        text-decoration: none !important;
        color: white !important;
        font-weight: 600;
        font-size: 13px;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 6. Sidebar Layout
# ----------------------------------------------------
with st.sidebar:
    st.markdown("<h2 style='color:#FFFFFF; font-weight:800;'>TalentInsight AI</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#71717A !important; margin-top:-10px;'>Enterprise Platform v2.4</p>", unsafe_allow_html=True)
    st.markdown("---")
    app_mode = st.selectbox("Workspace Environment", ["Dashboard & Screener", "Model Architecture Specifications"])

# ----------------------------------------------------
# WORKSPACE: SCREENER DASHBOARD
# ----------------------------------------------------
if app_mode == "Dashboard & Screener":
    
    st.markdown("""
        <div class="header-banner">
            <span style="text-transform: uppercase; font-size:11px; font-weight:700; letter-spacing:0.1em; color:#38BDF8 !important;">Cognitive Human Capital Management</span>
            <h1 style="color:white; margin-top:5px; margin-bottom:5px; font-weight:800; font-size:26px;">Intelligent Recruitment Analysis Dashboard</h1>
            <p style="margin:0; color:#A1A1AA !important; font-size:14px;">Upload applicant portfolio models to verify industrial sector weights, compute profile index integrity, and view direct vacancies.</p>
        </div>
    """, unsafe_allow_html=True)

    layout_left, layout_right = st.columns([2, 3], gap="large")

    with layout_left:
        st.markdown("<p style='color:#FFFFFF; font-size:16px; font-weight:700; margin-bottom:8px;'>Ingestion Hub</p>", unsafe_allow_html=True)
        with st.container(border=True):
            uploaded_file = st.file_uploader("Drop candidate files here (Supported Formats: PDF, DOCX)", type=["pdf", "docx"])
            run_diagnostics = st.button("⚡ Process Profile Portfolio", type="primary", use_container_width=True)

    with layout_right:
        st.markdown("<p style='color:#FFFFFF; font-size:16px; font-weight:700; margin-bottom:8px;'>Real-time Analytical Stream</p>", unsafe_allow_html=True)
        
        if uploaded_file is not None:
            with st.spinner("Extracting structural features..."):
                raw_content = ""
                if uploaded_file.name.endswith('.pdf'): raw_content = extract_text_from_pdf(uploaded_file)
                elif uploaded_file.name.endswith('.docx'): raw_content = extract_text_from_docx(uploaded_file)
                
                if not raw_content.strip():
                    st.error("Engine failure parsing textual characteristics.")
                else:
                    cleaned_str = clean_text(raw_content)
                    vectorized_features = vectorizer.transform([cleaned_str])
                    predicted_domain = model.predict(vectorized_features)[0]
                    analytics = analyze_resume_depth(raw_content, predicted_domain)
                    
                    # Row 1: Side-by-side metric layout block
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown(f'<div class="pro-card" style="border-left: 4px solid #3B82F6;"><div class="metric-label">Industry Sector</div><div class="metric-value" style="color:#3B82F6 !important;">{predicted_domain}</div></div>', unsafe_allow_html=True)
                    with c2:
                        st.markdown(f'<div class="pro-card" style="border-left: 4px solid #10B981;"><div class="metric-label">Target Role</div><div class="metric-value" style="color:#10B981 !important;">{analytics["role"]}</div></div>', unsafe_allow_html=True)
                    
                    # Row 2: ATS Progress Block
                    with st.container():
                        st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
                        st.markdown("<div class='metric-label'>Estimated Internal ATS Integrity Score</div>", unsafe_allow_html=True)
                        score_color = "#EF4444" if analytics['score'] < 50 else "#F59E0B" if analytics['score'] < 75 else "#10B981"
                        st.markdown(f"<div class='metric-value' style='color:{score_color} !important; margin-bottom:8px;'>{analytics['score']} / 100</div>", unsafe_allow_html=True)
                        st.progress(analytics['score'] / 100)
                        st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Row 3: Skill Analysis Profiling Block
                    with st.container():
                        st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
                        st.markdown("<div class='metric-label' style='margin-bottom:8px;'>Extracted Match Matrix Profile</div>", unsafe_allow_html=True)
                        
                        st.markdown("<p style='font-size:13px; font-weight:700; color:#E4E4E7 !important; margin-bottom:2px;'>Identified Technical Strengths</p>", unsafe_allow_html=True)
                        if analytics['found']:
                            badges_html = "".join([f"<span class='skill-badge'>✓ {sk.upper()}</span>" for sk in analytics['found']])
                            st.markdown(f"<div>{badges_html}</div>", unsafe_allow_html=True)
                        else:
                            st.markdown("<p style='font-size:12px; color:#71717A !important; font-style:italic; margin-bottom:10px;'>No explicit tech signatures matched.</p>", unsafe_allow_html=True)
                            
                        st.markdown("<p style='font-size:13px; font-weight:700; color:#E4E4E7 !important; margin-bottom:2px;'>Recommended Optimization Deficit Areas</p>", unsafe_allow_html=True)
                        if analytics['missing']:
                            missing_html = "".join([f"<span class='missing-badge'>+ {sk.upper()}</span>" for sk in analytics['missing']])
                            st.markdown(f"<div>{missing_html}</div>", unsafe_allow_html=True)
                        else:
                            st.markdown("<p style='font-size:12px; color:#10B981 !important; font-weight:600;'>Maximum alignment achieved.</p>", unsafe_allow_html=True)
                        st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Row 4: Job Application Portal Links Block
                    with st.container():
                        st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
                        st.markdown("<div class='metric-label' style='margin-bottom:10px;'>Target Application Portals</div>", unsafe_allow_html=True)
                        
                        url_query = urllib.parse.quote(analytics['role'])
                        lk_url = f"https://www.linkedin.com/jobs/search/?keywords={url_query}"
                        id_url = f"https://www.indeed.com/jobs?q={url_query}"
                        nk_url = f"https://www.naukri.com/{url_query.replace('%20', '-')}-jobs"
                        
                        st.markdown(f"""
                            <a href="{lk_url}" target="_blank" class="portal-link" style="background-color: #0A66C2;">LinkedIn</a>
                            <a href="{id_url}" target="_blank" class="portal-link" style="background-color: #2557A7;">Indeed</a>
                            <a href="{nk_url}" target="_blank" class="portal-link" style="background-color: #4A3B9B;">Naukri</a>
                        """, unsafe_allow_html=True)
                        st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("👋 System standing by. Upload a resume document to initialize recruitment telemetry analysis metrics streams.")

# ----------------------------------------------------
# WORKSPACE: MODEL SPECIFICATIONS
# ----------------------------------------------------
elif app_mode == "Model Architecture Specifications":
    st.markdown("<h2 style='color:#FFFFFF; font-weight:700;'>📐 Production Model Specifications</h2>", unsafe_allow_html=True)
    st.markdown("---")
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        with st.container(border=True):
            st.markdown("### 📊 Vector Space Pipeline Transformation")
            st.write("Processed via **Term Frequency-Inverse Document Frequency (TF-IDF)** matrices.")
            st.code("vectorizer = TfidfVectorizer(sublinear_tf=True, norm='l2')", language="python")
    with col_t2:
        with st.container(border=True):
            st.markdown("### 🧠 Mathematical Classification Matrix")
            st.write("Classification relies on **Multinomial Naive Bayes networks**.")
            st.latex(r"P(c|x) = \frac{P(x|c)P(c)}{P(x)}")