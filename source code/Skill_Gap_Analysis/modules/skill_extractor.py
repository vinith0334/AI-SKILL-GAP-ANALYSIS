"""
Module 3 (and Module 2 Helper): Skill & Requirement Extractor
-------------------------------------------------------------
Loads the predefined skill dictionary from data/skills.csv and uses
simple, transparent rule-based NLP (text normalization + regex word-boundary
matching) to identify technical skills, soft skills, and key job requirements.
"""

import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd


# Default path to the skill dictionary relative to this file
DEFAULT_SKILLS_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "skills.csv",
)


def load_skill_dictionary(csv_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load the predefined skill dictionary CSV into a Pandas DataFrame.
    """
    path = csv_path or DEFAULT_SKILLS_CSV
    if not os.path.exists(path):
        raise FileNotFoundError(f"Skill dictionary not found at: {path}")

    df = pd.read_csv(path).fillna("")
    return df


def split_into_sentences_or_lines(text: str) -> List[str]:
    """
    Split text into readable lines/sentences so we can show exact evidence
    snippets for Explainable AI.
    """
    if not text:
        return []

    raw_lines = text.splitlines()
    segments: List[str] = []

    for line in raw_lines:
        cleaned = line.strip(" \t•-*▪◦")
        if not cleaned:
            continue
        # Further split long lines at sentence endings (keeping abbreviations like Node.js intact)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
        for part in parts:
            part_clean = part.strip()
            if part_clean:
                segments.append(part_clean)

    return segments


def _compile_alias_pattern(alias: str) -> re.Pattern:
    """
    Create a safe case-insensitive regex pattern with word boundaries.
    Handles special programming names like 'C', 'C++', and 'Node.js'.
    """
    escaped = re.escape(alias.strip().lower())

    # Allow flexible whitespace for multi-word aliases (e.g., "machine   learning")
    escaped = escaped.replace(r"\ ", r"\s+")

    # Use custom alphanumeric boundaries so symbols like '+' in 'c++' work properly
    # and 'c' does not accidentally match 'c++' or 'css', nor 'java' match 'javascript'.
    pattern = rf"(?<![a-z0-9_]){escaped}(?![a-z0-9_+#])"
    return re.compile(pattern, flags=re.IGNORECASE)


def _split_pipe_field(value: str) -> List[str]:
    """Split pipe-separated fields like 'Python|SQL|Pandas' into a clean list."""
    if not value:
        return []
    return [item.strip() for item in str(value).split("|") if item.strip()]


def _split_semicolon_field(value: str) -> List[str]:
    """Split semicolon-separated topics into a clean list."""
    if not value:
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def extract_skills(text: str, skills_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Identify technical and soft skills present in the input text.

    Returns a dictionary:
        {
            "skills": [...],            # sorted list of matched canonical skill names
            "technical_skills": [...],  # matched technical skills
            "soft_skills": [...],       # matched soft skills
            "details": {
                "<Skill Name>": {
                    "skill": str,
                    "category": str,
                    "subcategory": str,
                    "matched_terms": [...],
                    "count": int,
                    "snippets": [...],
                    "related_skills": [...],
                    "beginner_topics": [...],
                    "learning_tip": str,
                }
            }
        }
    """
    if skills_df is None:
        skills_df = load_skill_dictionary()

    if not text or not text.strip():
        return {
            "skills": [],
            "technical_skills": [],
            "soft_skills": [],
            "details": {},
        }

    segments = split_into_sentences_or_lines(text)
    details: Dict[str, Dict[str, Any]] = {}

    for _, row in skills_df.iterrows():
        skill_name = str(row["skill"]).strip()
        category = str(row["category"]).strip()
        subcategory = str(row["subcategory"]).strip()
        aliases = _split_pipe_field(row["aliases"])

        # Always include the canonical skill name itself in search terms
        search_terms = list(dict.fromkeys([skill_name.lower()] + [a.lower() for a in aliases]))

        matched_terms: List[str] = []
        total_matches = 0
        snippets: List[str] = []

        for term in search_terms:
            pattern = _compile_alias_pattern(term)
            matches = pattern.findall(text)
            if matches:
                # Extra guard for standalone 'c': require uppercase 'C'
                if term == "c":
                    uppercase_c_matches = [m for m in matches if m == "C"]
                    if not uppercase_c_matches:
                        continue
                    total_matches += len(uppercase_c_matches)
                    matched_terms.append("C")
                else:
                    total_matches += len(matches)
                    matched_terms.append(term)

                # Collect up to 2 short evidence snippets where the term appears
                for segment in segments:
                    if len(snippets) >= 2:
                        break
                    if term == "c":
                        if re.search(r"(?<![A-Za-z0-9_])C(?![A-Za-z0-9_+#])", segment):
                            if segment not in snippets:
                                snippets.append(segment)
                    elif pattern.search(segment):
                        if segment not in snippets:
                            snippets.append(segment)

        if total_matches > 0:
            details[skill_name] = {
                "skill": skill_name,
                "category": category,
                "subcategory": subcategory,
                "matched_terms": list(dict.fromkeys(matched_terms)),
                "count": total_matches,
                "snippets": snippets,
                "related_skills": _split_pipe_field(row.get("related_skills", "")),
                "beginner_topics": _split_semicolon_field(row.get("beginner_topics", "")),
                "learning_tip": str(row.get("learning_tip", "")).strip(),
            }

    matched_skills = sorted(details.keys())
    technical_skills = sorted(
        [name for name, info in details.items() if info["category"].lower() == "technical"]
    )
    soft_skills = sorted(
        [name for name, info in details.items() if info["category"].lower() != "technical"]
    )

    return {
        "skills": matched_skills,
        "technical_skills": technical_skills,
        "soft_skills": soft_skills,
        "details": details,
    }


def extract_jd_requirements(
    jd_text: str, skills_df: Optional[pd.DataFrame] = None
) -> List[Dict[str, Any]]:
    """
    Extract important requirement lines from the job description along with
    the skills mentioned in each requirement.
    """
    if not jd_text or not jd_text.strip():
        return []

    if skills_df is None:
        skills_df = load_skill_dictionary()

    requirement_cues = (
        "require",
        "must",
        "need",
        "looking for",
        "proficient",
        "experience",
        "knowledge",
        "familiar",
        "skills",
        "ability",
        "strong",
        "responsibilit",
        "qualificat",
        "good understanding",
    )

    segments = split_into_sentences_or_lines(jd_text)
    requirements: List[Dict[str, Any]] = []

    for segment in segments:
        segment_lower = segment.lower()
        seg_skills = extract_skills(segment, skills_df)["skills"]
        has_cue = any(cue in segment_lower for cue in requirement_cues)

        if seg_skills or (has_cue and len(segment.split()) >= 4):
            requirements.append(
                {
                    "requirement": segment,
                    "skills_mentioned": seg_skills,
                }
            )

    return requirements
