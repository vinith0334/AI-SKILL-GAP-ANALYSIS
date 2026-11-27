"""
skill_matcher.py
----------------
Module for comparing Resume and Job Description skills, computing matching
scores, calculating TF-IDF text similarity using Scikit-learn, and generating
transparent Explainable AI (XAI) reasons for matched and missing skills.
"""

from typing import Dict, List, Any, Set
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skill_extractor import get_skill_recommendation, SKILLS_DATABASE


def get_skill_category(skill_name: str) -> str:
    """Finds which category a skill belongs to in the database."""
    for category, skills in SKILLS_DATABASE.items():
        if skill_name in skills:
            return category
    return "Other / General"


def compute_skill_gap(resume_data: Dict[str, Any], jd_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compares the skills extracted from the Resume and Job Description.
    
    Parameters:
        resume_data: Output dict from skill_extractor for the resume.
        jd_data: Output dict from skill_extractor for the job description.
        
    Returns:
        dict containing matched_skills, missing_skills, additional_skills,
        match_percentage, and breakdown statistics.
    """
    resume_skills: Set[str] = set(resume_data.get("skills", []))
    jd_skills: Set[str] = set(jd_data.get("skills", []))

    # Calculate set intersections and differences
    matched_skills = sorted(list(resume_skills.intersection(jd_skills)))
    missing_skills = sorted(list(jd_skills.difference(resume_skills)))
    additional_skills = sorted(list(resume_skills.difference(jd_skills)))

    total_jd_skills = len(jd_skills)
    total_matched = len(matched_skills)

    # Calculate Skill Matching Percentage
    if total_jd_skills > 0:
        match_percentage = round((total_matched / total_jd_skills) * 100, 2)
    else:
        match_percentage = 0.0

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "additional_skills": additional_skills,
        "total_jd_skills": total_jd_skills,
        "total_resume_skills": len(resume_skills),
        "total_matched": total_matched,
        "match_percentage": match_percentage
    }


def compute_tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """
    Calculates overall semantic content similarity using Scikit-Learn's
    TfidfVectorizer and Cosine Similarity.
    
    Parameters:
        resume_text (str): Extracted resume text.
        jd_text (str): Job description text.
        
    Returns:
        float: Cosine similarity score as a percentage (0.0 to 100.0).
    """
    if not resume_text.strip() or not jd_text.strip():
        return 0.0

    try:
        # Create TF-IDF vectorizer (unigrams and bigrams, removing english stopwords)
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])

        # Compute cosine similarity between vector 0 (resume) and vector 1 (job description)
        sim_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return round(float(sim_score) * 100, 2)
    except Exception as e:
        print(f"Error computing TF-IDF similarity: {e}")
        return 0.0


def generate_explainable_ai_report(
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
    gap_results: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Generates transparent, human-readable Explainable AI (XAI) explanations
    for each matched and missing skill, including evidence snippets,
    impact on matching score, and targeted learning recommendations.
    
    Parameters:
        resume_data: Skill extractor output for resume.
        jd_data: Skill extractor output for job description.
        gap_results: Output of compute_skill_gap().
        
    Returns:
        dict: Structured XAI breakdown for matched and missing skills.
    """
    matched_skills = gap_results["matched_skills"]
    missing_skills = gap_results["missing_skills"]
    total_jd = gap_results["total_jd_skills"]

    # Calculate weight per skill in percentage
    skill_weight = round(100.0 / total_jd, 2) if total_jd > 0 else 0.0

    matched_explanations = []
    for skill in matched_skills:
        category = get_skill_category(skill)
        resume_count = resume_data["skill_counts"].get(skill, 1)
        jd_count = jd_data["skill_counts"].get(skill, 1)
        snippets = resume_data["skill_snippets"].get(skill, [])

        matched_explanations.append({
            "skill": skill,
            "category": category,
            "resume_frequency": resume_count,
            "jd_frequency": jd_count,
            "score_contribution": f"+{skill_weight}%",
            "status": "Matched",
            "reason": (
                f"Candidate demonstrates proficiency in '{skill}'. "
                f"It is referenced {resume_count} time(s) in the resume and satisfies "
                f"the job description requirement (mentioned {jd_count} time(s))."
            ),
            "evidence_snippets": snippets
        })

    missing_explanations = []
    for skill in missing_skills:
        category = get_skill_category(skill)
        jd_count = jd_data["skill_counts"].get(skill, 1)
        recommendation = get_skill_recommendation(skill)

        # Suggested resume section based on category
        if category in ["Programming Languages", "Web & App Development", "Database Systems"]:
            suggested_section = "Technical Skills or Projects section (build a demo application)"
        elif category in ["Data Science & AI", "Cloud & DevOps"]:
            suggested_section = "Projects / Certifications section (include GitHub link)"
        else:
            suggested_section = "Work Experience or Extracurricular Achievements section"

        missing_explanations.append({
            "skill": skill,
            "category": category,
            "jd_frequency": jd_count,
            "score_penalty": f"-{skill_weight}%",
            "status": "Missing",
            "reason": (
                f"The job description explicitly emphasizes '{skill}' (mentioned {jd_count} time(s)), "
                f"but this skill was not detected anywhere in your resume text."
            ),
            "suggested_section": suggested_section,
            "learning_topics": recommendation["topics"],
            "suggested_project": recommendation["project"],
            "learning_resource": recommendation["resource"]
        })

    # Summary level XAI assessment
    match_pct = gap_results["match_percentage"]
    if match_pct >= 80:
        verdict = "Excellent Match! Your resume strongly aligns with the core requirements of this role."
    elif match_pct >= 55:
        verdict = "Moderate Match. You have good foundational skills, but addressing key missing skills will significantly boost your profile."
    else:
        verdict = "Low Match. There is a noticeable skill gap. Focus on the high-priority missing skills highlighted below."

    return {
        "verdict": verdict,
        "skill_weight": skill_weight,
        "matched": matched_explanations,
        "missing": missing_explanations
    }


def get_category_comparison_data(
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any]
) -> pd.DataFrame:
    """
    Creates a clean Pandas DataFrame comparing required skills vs acquired skills
    per category, perfect for Plotly charting.
    """
    records = []
    all_categories = list(SKILLS_DATABASE.keys())

    for cat in all_categories:
        jd_cat_skills = [s for s in jd_data.get("skills", []) if get_skill_category(s) == cat]
        resume_cat_skills = [s for s in resume_data.get("skills", []) if get_skill_category(s) == cat]
        
        # Only include category if either JD or Resume mentions it
        if jd_cat_skills or resume_cat_skills:
            matched_in_cat = [s for s in resume_cat_skills if s in jd_cat_skills]
            records.append({
                "Category": cat,
                "Required by Job": len(jd_cat_skills),
                "Matched in Resume": len(matched_in_cat),
                "Missing": len(jd_cat_skills) - len(matched_in_cat)
            })

    if not records:
        return pd.DataFrame(columns=["Category", "Required by Job", "Matched in Resume", "Missing"])

    return pd.DataFrame(records)
