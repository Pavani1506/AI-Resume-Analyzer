import streamlit as st
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import string

nltk.download('punkt')

def extract_text_from_pdf(uploaded_file):
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

st.title("AI Resume Analyzer")
st.write("Upload your resume and compare it with a job description.")

uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")
job_description = st.text_area("Paste Job Description")

if st.button("Analyze"):
    if uploaded_file is not None and job_description != "":
        
        resume_text = extract_text_from_pdf(uploaded_file)
        
        resume_clean = clean_text(resume_text)
        jd_clean = clean_text(job_description)

        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([resume_clean, jd_clean])

        similarity = cosine_similarity(vectors[0:1], vectors[1:2])
        match_percentage = round(similarity[0][0] * 100, 2)

        st.subheader("Match Result")
        st.success(f"Match Score: {match_percentage}%")

        feature_names = vectorizer.get_feature_names_out()
        resume_vector = vectors[0].toarray()[0]
        jd_vector = vectors[1].toarray()[0]

        common_words = []
        missing_words = []

        for i in range(len(feature_names)):
            if resume_vector[i] > 0 and jd_vector[i] > 0:
                common_words.append(feature_names[i])
            if resume_vector[i] == 0 and jd_vector[i] > 0:
                missing_words.append(feature_names[i])

        st.subheader("Top Matching Keywords")
        st.write(common_words[:10])

        st.subheader("Missing Keywords (Consider Adding)")
        st.write(missing_words[:10])

    else:
        st.warning("Please upload resume and paste job description.")
