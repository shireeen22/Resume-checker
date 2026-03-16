import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from utils import extract_text

model = SentenceTransformer('all-MiniLM-L6-v2')
st.title("Welcome to our AI Resume Reader👤📄")
uploaded_files= st.file_uploader("Upload Resumes📄",type=['pdf','docx'],accept_multiple_files=True)
skills = st.text_area("Enter the required skills💡")

if uploaded_files and skills:
    texts = [extract_text(f) for f in uploaded_files]
    resume_embeds = model.encode(texts)
    skill_embed = model.encode([skills])

    scores = cosine_similarity(skill_embed,resume_embeds)[0]
    ranked = sorted(zip(uploaded_files,scores),key = lambda x:x[1],reverse=True)
    st.subheader("Ranked Resumes")
    for file, score in ranked:
        if score > 0.3:
            st.write(f"📄 {file.name} → Match: {round(score*100, 2)}%")