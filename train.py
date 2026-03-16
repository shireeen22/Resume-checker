from utils import load_training_resumes
texts, labels, names = load_training_resumes('data')
print('Total resumes:',len(texts))
print("Roles:",set(labels))

from sentence_transformers import SentenceTransformer
import numpy as np
from utils import load_training_resumes

texts,labels,names = load_training_resumes("data")

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts,show_progress_bar=True)

np.save("resume_embeddings.npy",embeddings)
np.save("resume_labels.npy",labels)
np.save("resume_names.npy",names)

from sklearn.metrics.pairwise import cosine_similarity

resume_embeddings = np.load("resume_embeddings.npy")
resume_names = np.load("resume_names.npy",allow_pickle=True)

def rank_resumes_by_skills(skill_text, uploaded_resume_texts):
    upload_embeds = model.encode(uploaded_resume_texts)
    skill_embed = model.encode([skill_text])

    scores = cosine_similarity(skill_embed, upload_embeds)[0]
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return ranked