# 📄 Resume Screener

An NLP-powered web app that matches your resume against a job 
description and gives you a match score with missing keywords.

## 🔗 Live Demo
[Click here to try the app](https://resume-screener-ml-kc6u2zufe4v8vnnmjuu6cn.streamlit.app/)

## 🧠 How It Works
1. Paste a job description
2. Upload your resume as PDF or paste as text
3. Get a match score, rating, and missing keywords instantly

## ⚙️ Tech Stack
- Python
- Scikit-learn (TF-IDF + Cosine Similarity)
- PyPDF2
- Streamlit

## 📊 Algorithm
- **TF-IDF** converts resume and job description text into numerical vectors
- **Cosine Similarity** measures the angle between vectors to calculate match percentage
- **Keyword extraction** identifies terms present in JD but missing from resume

