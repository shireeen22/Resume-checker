# Pipeline of the whole project---
# PDF Resume ➝ Text ➝ TF-IDF / Embeddings ➝ Similarity Model ➝ Relevant Resume Output

import os # used for file and folder operations
import fitz # to open and read pdfs
import docx # for docx(word) files
import tempfile # to create temprory files (streamlit uploads files in memory not saved)


# This function (extract_text) extracts raw text from resumes in PDF format, 
# supporting both local file paths for training and in-memory file uploads from Streamlit-----
def extract_text(file): # takes an input (file path) resume
    # file is a Streamlit UploadedFile OR a file path
    name = file.name if hasattr(file, "name") else file  # This ensures 'name' is always a string filename

    if name.lower().endswith(".pdf"): # Converts filename to lowercase and check the pdf format
        #So your app supports:
        # resume1.pdf
        # Resume.PDF
        # RESUME.pdf
        if hasattr(file, "read"):  # Streamlit uploaded file
            bytes_data = file.read() # Now Reads uploaded PDF into binary format (raw bytes)
            doc = fitz.open(stream=bytes_data, filetype="pdf") # Opens PDF from memory (bytes) instead of disk
            # the correct way to read PDFs uploaded in Streamlit
        else:  # file path from disk
            doc = fitz.open(file) # You load resumes from folders for training

        text = ""   # Creates an empty string to store resume text
        for page in doc:  # Loops through each page in the PDF
            text += page.get_text() # Extracts text from each page and appends it to text
        return text  # Returns full resume content

    elif name.lower().endswith(".docx"):
        # Because python-docx can only read files from disk, not memory.
        # that's why Creates a temporary .docx file on your system.
        if hasattr(file, "read"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp: # Creates a temporary .docx file
                tmp.write(file.read()) # Writes uploaded resume content into the temporary file.
                tmp_path = tmp.name # Saves the temp file’s path
            d = docx.Document(tmp_path) # Loads Word resume using python-docx
        else:
            d = docx.Document(file) # Just open it directly. if already resume on disk

        return "\n".join([p.text for p in d.paragraphs])# Loops through each paragraph in resume
        # Extract text
        # join everything in a one big string

    return ""   # If file is NOT pdf or docx, return empty string

def load_training_resumes(base_path = 'data'): # it will look for resumes inside a folder called data
    # Creates three empty lists
    texts, labels, names = [], [], [] # labels will store the role/category (like Engineering, Healthcare, etc.)
    # names will store file names of resumes
    for role in os.listdir(base_path):
        role_path = os.path.join(base_path,role) # Builds the full folder path like data/Engineering

        if os.path.isdir(role_path): # avoids errors if some random file exists and check Is data/Engineering actually a folder?
            for file in os.listdir(role_path):  # Loops through each resume file inside that role folder
                if file.lower().endswith((".pdf", ".docx")): # check and Converts filename to lowercase, allow only pdfs and docx.
                    path = os.path.join(role_path, file) # Creates full file path like data/Engineering/resume1.pdf
                    texts.append(extract_text(path))  # Extracts text from the resume and append
                    labels.append(role)     # Stores the folder name as the label Engineering, Healthcare, etc.
                    names.append(file) # Saves the file name

    return texts,labels,names

