import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import PyPDF2
import io

st.set_page_config(page_title="Resume Screener", page_icon="📄", layout="centered")

st.title("📄 Resume Screener")
st.markdown("Upload your resume or paste text, then enter a job description to get a match score.")
st.divider()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def extract_pdf_text(pdf_file):
    pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf_file.read()))
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def screen_resume(job_description, resume):
    clean_jd = clean_text(job_description)
    clean_resume = clean_text(resume)
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform([clean_jd, clean_resume])
    score = round(cosine_similarity(vectors[0], vectors[1])[0][0] * 100, 2)
    jd_words = set(clean_jd.split())
    resume_words = set(clean_resume.split())
    missing = [w for w in jd_words - resume_words if len(w) > 3]
    if score >= 70:
        rating = "Strong Match"
    elif score >= 50:
        rating = "Good Match"
    elif score >= 30:
        rating = "Weak Match"
    else:
        rating = "Poor Match"
    return score, rating, missing

# Job Description input
st.subheader("Job Description")
jd = st.text_area("Paste job description here", height=200)

st.divider()

# Resume input — PDF or text
st.subheader("Your Resume")
input_method = st.radio("Input method", ["Upload PDF", "Paste Text"])

resume_text = ""
if input_method == "Upload PDF":
    pdf_file = st.file_uploader("Upload your resume PDF", type=["pdf"])
    if pdf_file:
        resume_text = extract_pdf_text(pdf_file)
        st.success("PDF uploaded and extracted successfully")
else:
    resume_text = st.text_area("Paste your resume here", height=200)

st.divider()

if st.button("Screen Resume", use_container_width=True):
    if jd and resume_text:
        score, rating, missing = screen_resume(jd, resume_text)
        c1, c2 = st.columns(2)
        c1.metric("Match Score", str(score) + "%")
        c2.metric("Rating", rating)
        st.progress(score / 100)
        if score >= 70:
            st.success("Strong match. Apply confidently.")
        elif score >= 50:
            st.info("Good match. Minor improvements needed.")
        elif score >= 30:
            st.warning("Weak match. Add missing keywords.")
        else:
            st.error("Poor match. Significant gaps found.")
        if missing:
            st.divider()
            st.subheader("Missing Keywords")
            st.write(", ".join(sorted(missing)[:20]))
    else:
        st.error("Please provide both job description and resume.")

st.divider()
st.caption("Built with Python, Scikit-learn, and Streamlit")