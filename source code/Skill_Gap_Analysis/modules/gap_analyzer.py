"""
Module 5 & Module 6: Skill Gap Analyzer + Explainable AI
---------------------------------------------------------
Compares resume skills with job description skills, categorizes them into
Matched, Missing, and Related Skills, calculates the exact Skill Coverage
Percentage, and builds plain-English Explainable AI justifications for every
decision.
"""

from typing import Any, Dict, List

import pandas as pd


SCORE_DISCLAIMER = (
    "Note: Skill Coverage (%) only measures what percentage of the job description's "
    "identified skills appear in your resume. It is NOT a probability of getting a job "
    "or passing an interview."
)


def analyze_skill_gap(
    resume_extraction: Dict[str, Any],
    jd_extraction: Dict[str, Any],
    skills_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Perform Skill Gap Analysis and generate Explainable AI reasoning.
    """
    resume_skills_set = set(resume_extraction.get("skills", []))
    jd_skills_set = set(jd_extraction.get("skills", []))

    resume_details = resume_extraction.get("details", {})
    jd_details = jd_extraction.get("details", {})

    # Build quick lookup of skill metadata from skills.csv
    skill_meta: Dict[str, Dict[str, Any]] = {}
    for _, row in skills_df.iterrows():
        name = str(row["skill"]).strip()
        related_list = [
            s.strip() for s in str(row.get("related_skills", "")).split("|") if s.strip()
        ]
        skill_meta[name] = {
            "category": str(row.get("category", "")).strip(),
            "subcategory": str(row.get("subcategory", "")).strip(),
            "related_skills": related_list,
        }

    matched_skills = sorted(resume_skills_set.intersection(jd_skills_set))
    missing_skills = sorted(jd_skills_set.difference(resume_skills_set))
    extra_resume_skills = sorted(resume_skills_set.difference(jd_skills_set))

    total_required = len(jd_skills_set)
    matched_count = len(matched_skills)
    missing_count = len(missing_skills)

    # Exact formula: Skill Coverage = (Number of Matched Required Skills / Total Required Skills) * 100
    if total_required > 0:
        skill_coverage = round((matched_count / total_required) * 100.0, 2)
    else:
        skill_coverage = 0.0

    # Identify Related Skills from the candidate's extra resume skills
    related_skills: List[str] = []
    related_explanations: List[Dict[str, Any]] = []
    other_resume_skills: List[str] = []

    for r_skill in extra_resume_skills:
        r_info = resume_details.get(r_skill, {})
        r_meta = skill_meta.get(r_skill, {})
        r_related = set(r_meta.get("related_skills", []))
        r_subcat = r_meta.get("subcategory", "")

        connected_to_missing = []
        connected_to_jd = []

        for m_skill in missing_skills:
            m_related = set(skill_meta.get(m_skill, {}).get("related_skills", []))
            m_subcat = skill_meta.get(m_skill, {}).get("subcategory", "")
            if (m_skill in r_related) or (r_skill in m_related) or (r_subcat and r_subcat == m_subcat):
                connected_to_missing.append(m_skill)

        for j_skill in matched_skills:
            j_related = set(skill_meta.get(j_skill, {}).get("related_skills", []))
            j_subcat = skill_meta.get(j_skill, {}).get("subcategory", "")
            if (j_skill in r_related) or (r_skill in j_related) or (r_subcat and r_subcat == j_subcat):
                connected_to_jd.append(j_skill)

        if connected_to_missing or connected_to_jd:
            related_skills.append(r_skill)
            if connected_to_missing:
                reason = (
                    f"Present in your resume and closely related to missing required skill(s): "
                    f"{', '.join(connected_to_missing)}. This gives you a helpful starting foundation."
                )
            else:
                reason = (
                    f"Present in your resume and complements matched JD skill(s): "
                    f"{', '.join(connected_to_jd)}."
                )

            snippets = r_info.get("snippets", [])
            related_explanations.append(
                {
                    "skill": r_skill,
                    "category": r_info.get("category", "Technical"),
                    "subcategory": r_subcat,
                    "status": "Related",
                    "connected_missing_skills": connected_to_missing,
                    "connected_jd_skills": connected_to_jd,
                    "reason": reason,
                    "resume_evidence": snippets[0] if snippets else "Detected in resume text.",
                }
            )
        else:
            other_resume_skills.append(r_skill)

    # Module 6: Explainable AI justifications for Matched Skills
    matched_explanations: List[Dict[str, Any]] = []
    for skill in matched_skills:
        r_info = resume_details.get(skill, {})
        j_info = jd_details.get(skill, {})

        r_terms = r_info.get("matched_terms", [skill.lower()])
        r_snippets = r_info.get("snippets", [])
        j_snippets = j_info.get("snippets", [])

        resume_quote = r_snippets[0] if r_snippets else "Mentioned in resume."
        jd_quote = j_snippets[0] if j_snippets else "Mentioned in job description."

        explanation = (
            f"Matched because '{', '.join(r_terms)}' was found "
            f"{r_info.get('count', 1)} time(s) in your resume and is required by the job description."
        )

        matched_explanations.append(
            {
                "skill": skill,
                "category": j_info.get("category", "Technical"),
                "subcategory": j_info.get("subcategory", ""),
                "status": "Matched",
                "matched_terms": r_terms,
                "resume_count": r_info.get("count", 1),
                "resume_evidence": resume_quote,
                "jd_evidence": jd_quote,
                "explanation": explanation,
            }
        )

    # Module 6: Explainable AI justifications for Missing Skills
    missing_explanations: List[Dict[str, Any]] = []
    for skill in missing_skills:
        j_info = jd_details.get(skill, {})
        j_terms = j_info.get("matched_terms", [skill.lower()])
        j_snippets = j_info.get("snippets", [])
        jd_quote = j_snippets[0] if j_snippets else "Mentioned in job description."

        skill_related_set = set(skill_meta.get(skill, {}).get("related_skills", []))
        candidate_bridges = sorted(
            [
                r_skill
                for r_skill in resume_skills_set
                if (r_skill in skill_related_set)
                or (skill in set(skill_meta.get(r_skill, {}).get("related_skills", [])))
            ]
        )

        if candidate_bridges:
            bridge_note = (
                f" However, you already have related skill(s): {', '.join(candidate_bridges)}, "
                f"which will make learning {skill} faster."
            )
        else:
            bridge_note = " No closely related prerequisite skill was detected in your resume."

        explanation = (
            f"Missing because the job description asks for '{skill}' "
            f"(matched via '{', '.join(j_terms)}'), but neither '{skill}' nor its known aliases "
            f"appeared in your resume text.{bridge_note}"
        )

        missing_explanations.append(
            {
                "skill": skill,
                "category": j_info.get("category", "Technical"),
                "subcategory": j_info.get("subcategory", ""),
                "status": "Missing",
                "jd_terms": j_terms,
                "jd_count": j_info.get("count", 1),
                "jd_evidence": jd_quote,
                "related_resume_skills": candidate_bridges,
                "explanation": explanation,
            }
        )

    # Category-level breakdown for charts
    category_breakdown: List[Dict[str, Any]] = []
    subcats = sorted(
        set(jd_details[s].get("subcategory", "Other") for s in jd_skills_set)
    )
    for subcat in subcats:
        req_in_sub = [s for s in jd_skills_set if jd_details[s].get("subcategory", "Other") == subcat]
        matched_in_sub = [s for s in req_in_sub if s in resume_skills_set]
        missing_in_sub = [s for s in req_in_sub if s not in resume_skills_set]
        category_breakdown.append(
            {
                "Subcategory": subcat,
                "Required": len(req_in_sub),
                "Matched": len(matched_in_sub),
                "Missing": len(missing_in_sub),
            }
        )

    return {
        "total_required_skills": total_required,
        "matched_count": matched_count,
        "missing_count": missing_count,
        "related_count": len(related_skills),
        "skill_coverage": skill_coverage,
        "score_disclaimer": SCORE_DISCLAIMER,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "related_skills": sorted(related_skills),
        "other_resume_skills": other_resume_skills,
        "matched_explanations": matched_explanations,
        "missing_explanations": missing_explanations,
        "related_explanations": related_explanations,
        "category_breakdown": category_breakdown,
    }
