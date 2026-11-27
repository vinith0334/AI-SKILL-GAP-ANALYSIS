# Explainable AI-Based Skill Gap Analysis

A beginner-friendly, modular Python & Streamlit mini-project that compares a candidate's **PDF resume** against a **job description**, identifies matched, missing, and related skills, computes a **Skill Coverage Score** and **TF-IDF Cosine Similarity**, and provides transparent, explainable reasoning plus personalized beginner learning recommendations.

---

## Transparency & Design Philosophy
- **No black-box AI claims:** This project uses **rule-based dictionary matching** (`data/skills.csv`) and **TF-IDF + Cosine Similarity** (`scikit-learn`), not a trained deep learning model or paid LLM API.
- **No job-probability claims:** The **Skill Coverage Score** is calculated strictly as:

  `Skill Coverage (%) = (Number of Matched Required Skills / Total Required Skills) × 100`

  It indicates keyword/skill coverage against the job description, **not** the probability of getting hired.

---

## Project Structure

```text
Skill_Gap_Analysis/
├── app.py                        # Streamlit web interface & interactive dashboard
├── requirements.txt              # Required Python libraries
├── README.md                     # Documentation & setup instructions
├── data/
│   ├── skills.csv                # Predefined technical & soft skills dictionary
│   ├── sample_resume.pdf         # Sample student resume PDF for instant testing
│   └── sample_job_description.txt# Sample job description for testing
└── modules/
    ├── __init__.py
    ├── resume_parser.py          # Module 1: PDF text extraction using PyMuPDF
    ├── skill_extractor.py        # Module 3: NLP preprocessing & dictionary skill matching
    ├── similarity_engine.py      # Module 4: TF-IDF Vectorizer & Cosine Similarity
    ├── gap_analyzer.py           # Modules 5 & 6: Skill gap classification & Explainable AI
    └── recommendation_engine.py  # Module 7: Personalized beginner learning roadmap
```

---

## Installation Instructions

1. Open a terminal inside the `Skill_Gap_Analysis` folder:
   ```bash
   cd Skill_Gap_Analysis
   ```

2. *(Optional but recommended)* Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Application

Run the Streamlit app from inside the `Skill_Gap_Analysis` folder:

```bash
streamlit run app.py
```

Your default browser will open automatically (usually at `http://localhost:8501`).

---

## How to Test with Sample Data

1. Open the app in your browser.
2. In the left sidebar, click **"Load Sample Resume & JD"** (or manually upload `data/sample_resume.pdf` and click **"Load Sample Job Description"**).
3. Click **"Analyze Skill Gap"**.
4. Explore the dashboard:
   - Skill Coverage Score & TF-IDF Cosine Similarity
   - Matched Skills (Green), Missing Skills (Red), and Related Skills (Blue)
   - Plotly Donut & Category Bar Charts
   - Explainable AI table with exact evidence snippets from the resume
   - Personalized beginner learning topics and practice tips
