"""
Module 4: Similarity Engine (TF-IDF + Cosine Similarity)
--------------------------------------------------------
Uses Scikit-learn's TfidfVectorizer and cosine_similarity to measure
how closely a resume matches a job description in terms of both:
1. Full text similarity (word & phrase overlap)
2. Extracted skill similarity
Also surfaces top overlapping keywords to keep the score explainable.
"""

import re
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def preprocess_for_tfidf(text: str) -> str:
    """
    Basic NLP text preprocessing before TF-IDF vectorization:
    - Convert to lowercase
    - Keep letters, numbers, '+', '#', '.' (for skills like C++, C#, Node.js)
    - Collapse extra whitespace
    """
    if not text:
        return ""

    text = text.lower()
    text = re.sub(r"[^a-z0-9\+\#\.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_text_similarity(resume_text: str, jd_text: str) -> Dict[str, Any]:
    """
    Compute TF-IDF Cosine Similarity between the full resume text and job description.

    Returns:
        {
            "similarity_score": float,          # percentage from 0.0 to 100.0
            "top_shared_keywords": List[dict],  # top contributing shared TF-IDF terms
            "top_jd_keywords": List[str],       # top weighted terms in the JD
        }
    """
    clean_resume = preprocess_for_tfidf(resume_text)
    clean_jd = preprocess_for_tfidf(jd_text)

    if not clean_resume or not clean_jd:
        return {
            "similarity_score": 0.0,
            "top_shared_keywords": [],
            "top_jd_keywords": [],
        }

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z0-9\+\#][a-zA-Z0-9\+\#\.]*\b",
        )
        tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])
        similarity = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        similarity_pct = round(max(0.0, min(100.0, similarity * 100.0)), 2)

        feature_names = vectorizer.get_feature_names_out()
        resume_vec = tfidf_matrix[0].toarray().flatten()
        jd_vec = tfidf_matrix[1].toarray().flatten()

        # Contribution of each term to cosine similarity = resume_weight * jd_weight
        shared_contributions = []
        for idx, term in enumerate(feature_names):
            if resume_vec[idx] > 0 and jd_vec[idx] > 0:
                contribution = float(resume_vec[idx] * jd_vec[idx])
                shared_contributions.append(
                    {
                        "keyword": term,
                        "resume_tfidf": round(float(resume_vec[idx]), 4),
                        "jd_tfidf": round(float(jd_vec[idx]), 4),
                        "contribution": round(contribution, 4),
                    }
                )

        shared_contributions.sort(key=lambda x: x["contribution"], reverse=True)

        # Also get top important keywords from the Job Description
        jd_ranked = sorted(
            [
                (feature_names[idx], float(jd_vec[idx]))
                for idx in range(len(feature_names))
                if jd_vec[idx] > 0
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        top_jd_keywords = [term for term, _ in jd_ranked[:12]]

        return {
            "similarity_score": similarity_pct,
            "top_shared_keywords": shared_contributions[:10],
            "top_jd_keywords": top_jd_keywords,
        }

    except ValueError:
        return {
            "similarity_score": 0.0,
            "top_shared_keywords": [],
            "top_jd_keywords": [],
        }


def compute_skill_similarity(resume_skills: List[str], jd_skills: List[str]) -> float:
    """
    Compute TF-IDF Cosine Similarity specifically on the extracted skill lists.
    Each skill is treated as a single token so multi-word skills like
    'Machine Learning' are compared cleanly.
    """
    if not resume_skills or not jd_skills:
        return 0.0

    resume_doc = "|".join(s.lower().strip() for s in resume_skills)
    jd_doc = "|".join(s.lower().strip() for s in jd_skills)

    try:
        vectorizer = TfidfVectorizer(tokenizer=lambda s: s.split("|"), lowercase=False, token_pattern=None)
        tfidf_matrix = vectorizer.fit_transform([resume_doc, jd_doc])
        similarity = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        return round(max(0.0, min(100.0, similarity * 100.0)), 2)
    except ValueError:
        return 0.0
