"""
Module 7: Personalized Recommendation Engine
--------------------------------------------
Generates beginner-friendly learning plans, topic checklists, and practical
advice for each missing skill based on the job description and the candidate's
existing strengths.
"""

from typing import Any, Dict, List

import pandas as pd


def _detect_jd_focus(jd_extraction: Dict[str, Any]) -> str:
    """
    Identify the main theme of the job description based on the subcategories
    of skills requested.
    """
    details = jd_extraction.get("details", {})
    if not details:
        return "General Software & Engineering"

    subcategory_counts: Dict[str, int] = {}
    for info in details.values():
        subcat = info.get("subcategory", "")
        if subcat and info.get("category", "") == "Technical":
            subcategory_counts[subcat] = subcategory_counts.get(subcat, 0) + 1

    if not subcategory_counts:
        return "General / Soft-Skills Focused Role"

    top_subcat = max(subcategory_counts, key=subcategory_counts.get)
    return top_subcat


def generate_recommendations(
    gap_result: Dict[str, Any],
    jd_extraction: Dict[str, Any],
    skills_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Create personalized, beginner-level skill improvement recommendations.
    """
    missing_explanations = gap_result.get("missing_explanations", [])
    matched_skills = gap_result.get("matched_skills", [])
    related_skills = gap_result.get("related_skills", [])
    role_focus = _detect_jd_focus(jd_extraction)

    # Build quick lookup from skills.csv for topics & tips
    topics_lookup: Dict[str, Dict[str, Any]] = {}
    for _, row in skills_df.iterrows():
        name = str(row["skill"]).strip()
        topics = [
            t.strip() for t in str(row.get("beginner_topics", "")).split(";") if t.strip()
        ]
        tip = str(row.get("learning_tip", "")).strip()
        topics_lookup[name] = {
            "beginner_topics": topics,
            "learning_tip": tip,
        }

    skill_recommendations: List[Dict[str, Any]] = []

    for item in missing_explanations:
        skill = item["skill"]
        category = item.get("category", "Technical")
        jd_count = item.get("jd_count", 1)
        bridges = item.get("related_resume_skills", [])

        skill_info = topics_lookup.get(skill, {})
        beginner_topics = skill_info.get(
            "beginner_topics",
            [f"Core concepts of {skill}", f"Hands-on beginner exercises in {skill}"],
        )
        learning_tip = skill_info.get(
            "learning_tip",
            f"Practice {skill} by building a small beginner-level mini-project.",
        )

        # Simple, explainable priority rule
        if category == "Technical" and jd_count >= 2:
            priority = "High Priority"
            priority_reason = f"Mentioned {jd_count} times in the job description as a core technical skill."
        elif category == "Technical" and bridges:
            priority = "Quick Win"
            priority_reason = (
                f"You already know {', '.join(bridges)}, so picking up {skill} will be easier."
            )
        elif category == "Technical":
            priority = "Recommended"
            priority_reason = "Required technical skill missing from your resume."
        else:
            priority = "Soft Skill Focus"
            priority_reason = (
                "Important workplace skill mentioned in the job description; "
                "highlight it through project examples on your resume."
            )

        if bridges:
            personalized_note = (
                f"Start by connecting {skill} with your existing knowledge of {', '.join(bridges)}."
            )
        else:
            personalized_note = (
                f"Begin with foundational tutorials for {skill} and add a small project to your resume once learned."
            )

        skill_recommendations.append(
            {
                "skill": skill,
                "category": category,
                "priority": priority,
                "priority_reason": priority_reason,
                "beginner_topics": beginner_topics,
                "learning_tip": learning_tip,
                "personalized_note": personalized_note,
            }
        )

    priority_order = {
        "High Priority": 0,
        "Quick Win": 1,
        "Recommended": 2,
        "Soft Skill Focus": 3,
    }
    skill_recommendations.sort(key=lambda r: priority_order.get(r["priority"], 9))

    summary_advice: List[str] = []

    if not missing_explanations:
        if gap_result.get("total_required_skills", 0) == 0:
            summary_advice.append(
                "No predefined skills were detected in the job description. "
                "Try pasting a more detailed job description listing technical and soft skills."
            )
        else:
            summary_advice.append(
                "Great job! All required skills detected in the job description were found in your resume."
            )
            summary_advice.append(
                "Next step: strengthen your resume with measurable project outcomes, GitHub links, "
                "and practice explaining your projects clearly for interviews."
            )
    else:
        summary_advice.append(
            f"Primary role focus detected from the job description: **{role_focus}**."
        )
        if matched_skills:
            summary_advice.append(
                f"Your current strengths matching this role: **{', '.join(matched_skills)}**. "
                "Keep these clearly highlighted in your resume's Skills and Projects sections."
            )
        if related_skills:
            summary_advice.append(
                f"You also have helpful related skills (**{', '.join(related_skills)}**). "
                "Use these as stepping stones to learn the missing requirements faster."
            )

        top_targets = [rec["skill"] for rec in skill_recommendations[:3]]
        summary_advice.append(
            f"Suggested top skills to learn first: **{', '.join(top_targets)}**. "
            "Focus on 1-2 skills at a time and build a small college mini-project for each."
        )
        summary_advice.append(
            "Resume Tip: Only list skills you can confidently explain in an interview, and show "
            "where you used them inside project bullet points."
        )

    return {
        "role_focus": role_focus,
        "summary_advice": summary_advice,
        "skill_recommendations": skill_recommendations,
    }
