"""
app.py
------
Explainable AI-Based Skill Gap Analysis
College Academic Project for Engineering Students

A transparent, beginner-friendly Streamlit web application that:
1. Extracts text from PDF resumes using PyMuPDF.
2. Identifies skills from resumes and job descriptions using rule-based extraction.
3. Computes matching percentages and TF-IDF text similarity using Scikit-Learn.
4. Provides transparent Explainable AI (XAI) reasoning for matched & missing skills.
5. Recommends targeted learning topics, project ideas, and documentation.
6. Visualizes insights with interactive Plotly charts.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Import our custom modular modules
from resume_parser import extract_text_from_pdf, clean_text
from skill_extractor import extract_skills
from skill_matcher import (
    compute_skill_gap,
    compute_tfidf_similarity,
    generate_explainable_ai_report,
    get_category_comparison_data
)

# ============================================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Explainable AI - Skill Gap Analysis",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    /* Metric Card Styling */
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
        border-left: 5px solid #2563eb;
        margin-bottom: 12px;
    }
    .metric-title {
        font-size: 0.85rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1e293b;
    }
    
    /* Skill Badge Styling */
    .badge-matched {
        display: inline-block;
        background-color: #dcfce7;
        color: #15803d;
        border: 1px solid #86efac;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 3px;
    }
    .badge-missing {
        display: inline-block;
        background-color: #fee2e2;
        color: #b91c1c;
        border: 1px solid #fca5a5;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 3px;
    }
    .badge-bonus {
        display: inline-block;
        background-color: #e0f2fe;
        color: #0369a1;
        border: 1px solid #7dd3fc;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 3px;
    }
    
    /* XAI Reason Box */
    .xai-box {
        background-color: #f1f5f9;
        border-left: 4px solid #3b82f6;
        padding: 12px 16px;
        border-radius: 6px;
        margin-top: 8px;
        font-size: 0.92rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SAMPLE JOB DESCRIPTIONS FOR EASY TESTING
# ============================================================================
SAMPLE_JDS = {
    "Select a Sample Job Description": "",
    "Junior Python Developer": (
        "We are looking for a Junior Python Developer. "
        "Required skills: Python, Django or Flask, REST API, Git, GitHub, SQL, MySQL, and Data Structures. "
        "Experience with Docker, HTML, CSS, JavaScript, and Agile methodology is a plus. "
        "Candidate should have strong Problem Solving and Communication skills."
    ),
    "Data Analyst / Data Scientist Intern": (
        "Seeking an enthusiastic Data Analyst Intern. "
        "Key requirements: Python, Pandas, NumPy, SQL, Data Analysis, Matplotlib, Seaborn, and Tableau or Power BI. "
        "Familiarity with Machine Learning, Scikit-learn, Statistics, and Data Visualization is required. "
        "Candidate must demonstrate analytical thinking and Teamwork."
    ),
    "Full-Stack Web Developer": (
        "Opening for a Full-Stack Web Developer. "
        "Core stack: HTML, CSS, JavaScript, React, Node.js, Express, and MongoDB. "
        "Must be proficient with Git, GitHub, REST API, and responsive UI design with Tailwind CSS. "
        "Knowledge of Docker, AWS, and Unit Testing will be advantageous."
    ),
    "Machine Learning Engineer": (
        "Looking for a Machine Learning Engineer. "
        "Must have hands-on experience in Python, Machine Learning, Deep Learning, NLP, Scikit-learn, TensorFlow, and PyTorch. "
        "Proficiency in Data Structures, Algorithms, SQL, Docker, and AWS is required. "
        "Strong mathematical foundation in Statistics and Linear Algebra."
    )
}


# ============================================================================
# SIDEBAR NAVIGATION & INFO
# ============================================================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=70)
    st.title("🎯 XAI Skill Gap Analyzer")
    st.caption("College Engineering Project | Explainable AI")

    st.markdown("---")
    st.subheader("💡 What is Explainable AI here?")
    st.write(
        "Unlike black-box models, this application provides **transparent reasoning** "
        "for why a candidate is or isn't a fit. It highlights exact textual evidence from the resume "
        "and shows the mathematical impact of each missing skill on the match percentage."
    )

    st.markdown("---")
    st.subheader("⚡ Quick Load Sample JD")
    selected_sample = st.selectbox("Choose a pre-built Job Description:", list(SAMPLE_JDS.keys()))

    st.markdown("---")
    st.markdown("""
    **Technologies Used:**
    - 🐍 Python 3
    - 🎈 Streamlit
    - 📄 PyMuPDF
    - 📊 Scikit-Learn & Pandas
    - 📈 Plotly Express
    """)


# ============================================================================
# MAIN APPLICATION INTERFACE
# ============================================================================
st.title("🎯 Explainable AI-Based Skill Gap Analysis")
st.markdown(
    "Bridge the gap between your resume and your dream job. "
    "Upload your PDF resume, paste a target job description, and receive "
    "an **explainable gap breakdown** with tailored learning roadmaps."
)
st.write("")

# Layout: Two input columns
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("1. 📄 Upload Your Resume (PDF)")
    uploaded_file = st.file_uploader("Upload resume file in PDF format", type=["pdf"])

    resume_text = ""
    if uploaded_file is not None:
        with st.spinner("Extracting text from PDF resume..."):
            resume_text = extract_text_from_pdf(uploaded_file)
            if resume_text:
                st.success(f"✅ Successfully extracted text from `{uploaded_file.name}` ({len(resume_text)} characters).")
            else:
                st.error("⚠️ Could not extract text from this PDF. Please ensure it is not a scanned image.")

with col_right:
    st.subheader("2. 📋 Target Job Description")
    # Set default text if a sample was selected from sidebar
    default_jd_text = SAMPLE_JDS.get(selected_sample, "")
    jd_input_text = st.text_area(
        "Paste the Job Description here:",
        value=default_jd_text,
        height=200,
        placeholder="e.g. Seeking Python Developer with experience in Django, SQL, Git, and Docker..."
    )

st.write("")
analyze_button = st.button("🚀 Analyze Skill Gap & Explain Results", type="primary", use_container_width=True)

# ============================================================================
# EXECUTION & RESULTS PRESENTATION
# ============================================================================
if analyze_button:
    if not resume_text:
        st.warning("⚠️ Please upload a valid PDF resume first.")
    elif not jd_input_text.strip():
        st.warning("⚠️ Please provide a Job Description.")
    else:
        with st.spinner("Analyzing skills, matching profiles, and generating XAI explanations..."):
            # Step 1: Clean texts
            clean_res_text = clean_text(resume_text)
            clean_jd = clean_text(jd_input_text)

            # Step 2: Extract skills using predefined Python dictionary
            resume_extracted = extract_skills(clean_res_text)
            jd_extracted = extract_skills(clean_jd)

            # Step 3: Compute Skill Gap & Metrics
            gap_results = compute_skill_gap(resume_extracted, jd_extracted)

            # Step 4: Compute TF-IDF Cosine Similarity using Scikit-Learn
            tfidf_sim = compute_tfidf_similarity(clean_res_text, clean_jd)

            # Step 5: Generate Explainable AI Report
            xai_report = generate_explainable_ai_report(resume_extracted, jd_extracted, gap_results)

        st.markdown("---")
        st.header("📊 Skill Gap Analysis Results")

        # Top KPI Metrics Row
        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

        with kpi1:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #2563eb;">
                <div class="metric-title">Skill Match Score</div>
                <div class="metric-val">{gap_results['match_percentage']}%</div>
            </div>
            """, unsafe_allow_html=True)

        with kpi2:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #10b981;">
                <div class="metric-title">Matched Skills</div>
                <div class="metric-val">{gap_results['total_matched']}</div>
            </div>
            """, unsafe_allow_html=True)

        with kpi3:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #ef4444;">
                <div class="metric-title">Missing Skills</div>
                <div class="metric-val">{len(gap_results['missing_skills'])}</div>
            </div>
            """, unsafe_allow_html=True)

        with kpi4:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #f59e0b;">
                <div class="metric-title">Required JD Skills</div>
                <div class="metric-val">{gap_results['total_jd_skills']}</div>
            </div>
            """, unsafe_allow_html=True)

        with kpi5:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #8b5cf6;">
                <div class="metric-title">TF-IDF Similarity</div>
                <div class="metric-val">{tfidf_sim}%</div>
            </div>
            """, unsafe_allow_html=True)

        # XAI Verdict Banner
        st.info(f"🤖 **Explainable AI Assessment:** {xai_report['verdict']}")

        st.write("")

        # Visual Skill Badges Section
        st.subheader("🏷️ Skills Summary Overview")
        b_col1, b_col2, b_col3 = st.columns(3)

        with b_col1:
            st.markdown("**✅ Matched Skills (Found in both):**")
            if gap_results["matched_skills"]:
                badges_html = "".join([f'<span class="badge-matched">{s}</span>' for s in gap_results["matched_skills"]])
                st.markdown(badges_html, unsafe_allow_html=True)
            else:
                st.write("_No skills directly matched._")

        with b_col2:
            st.markdown("**❌ Missing Skills (Required by JD):**")
            if gap_results["missing_skills"]:
                badges_html = "".join([f'<span class="badge-missing">{s}</span>' for s in gap_results["missing_skills"]])
                st.markdown(badges_html, unsafe_allow_html=True)
            else:
                st.write("_Great! No required skills are missing._")

        with b_col3:
            st.markdown("**🌟 Additional Skills (Bonus in Resume):**")
            if gap_results["additional_skills"]:
                badges_html = "".join([f'<span class="badge-bonus">{s}</span>' for s in gap_results["additional_skills"]])
                st.markdown(badges_html, unsafe_allow_html=True)
            else:
                st.write("_No extra skills detected outside the JD._")

        st.markdown("---")

        # ====================================================================
        # CHARTS SECTION (Plotly Visualizations)
        # ====================================================================
        st.subheader("📈 Visual Skill Gap Breakdown")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            # Donut Chart for Skill Gap
            matched_count = gap_results["total_matched"]
            missing_count = len(gap_results["missing_skills"])

            if matched_count == 0 and missing_count == 0:
                st.info("No skills detected in the job description to plot.")
            else:
                fig_donut = go.Figure(data=[go.Pie(
                    labels=["Matched Skills", "Missing Skills"],
                    values=[matched_count, missing_count],
                    hole=0.6,
                    marker=dict(colors=["#22c55e", "#ef4444"]),
                    hoverinfo="label+percent+value",
                    textinfo="label+value"
                )])
                fig_donut.update_layout(
                    title_text="Skill Gap Ratio (Matched vs Missing)",
                    margin=dict(t=40, b=20, l=20, r=20),
                    showlegend=False,
                    height=320
                )
                st.plotly_chart(fig_donut, use_container_width=True)

        with chart_col2:
            # Category Comparison Chart
            df_cat = get_category_comparison_data(resume_extracted, jd_extracted)
            if not df_cat.empty:
                fig_bar = px.bar(
                    df_cat,
                    x="Category",
                    y=["Matched in Resume", "Missing"],
                    title="Skills Distribution by Technical Domain",
                    barmode="stack",
                    color_discrete_map={"Matched in Resume": "#22c55e", "Missing": "#ef4444"},
                    labels={"value": "Number of Skills", "variable": "Status"}
                )
                fig_bar.update_layout(
                    margin=dict(t=40, b=20, l=20, r=20),
                    height=320,
                    xaxis_tickangle=-25
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.info("No categorized skills detected to display in the domain chart.")

        st.markdown("---")

        # ====================================================================
        # TABS: XAI DETAILS, LEARNING ROADMAP, RAW DATA
        # ====================================================================
        tab_xai, tab_learn, tab_text = st.tabs([
            "🔍 Explainable AI (XAI) Transparency",
            "📚 Learning Topics & Roadmap",
            "📄 Extracted Text Inspector"
        ])

        # TAB 1: EXPLAINABLE AI REPORT
        with tab_xai:
            st.subheader("🔍 Explainable AI Skill Breakdown")
            st.write(
                "In traditional screening systems, candidates receive an arbitrary rejection. "
                "Below is the **exact reasoning and textual evidence** explaining how the match percentage was determined."
            )

            # Matched Skills Explanations
            st.markdown("### ✅ Verified Skills (Why They Matched)")
            if xai_report["matched"]:
                for item in xai_report["matched"]:
                    with st.expander(f"Skill: **{item['skill']}** ({item['category']}) — Contribution: {item['score_contribution']}"):
                        st.write(f"**Explanation:** {item['reason']}")
                        st.write(f"**Resume Occurrences:** {item['resume_frequency']} | **Job Description Occurrences:** {item['jd_frequency']}")
                        st.markdown("**Resume Context Snippet(s):**")
                        for snippet in item["evidence_snippets"]:
                            st.markdown(f"> *\"{snippet}\"*")
            else:
                st.write("No matched skills to explain.")

            st.write("")

            # Missing Skills Explanations
            st.markdown("### ❌ Skill Gaps (Why They Are Missing)")
            if xai_report["missing"]:
                for item in xai_report["missing"]:
                    with st.expander(f"Missing: **{item['skill']}** ({item['category']}) — Penalty: {item['score_penalty']}"):
                        st.write(f"**Diagnostic Reason:** {item['reason']}")
                        st.write(f"**Where to add this on your resume:** {item['suggested_section']}")
                        st.markdown(f"**Score Impact:** Resolving this gap will increase your match score by **{item['score_penalty'].replace('-', '+')}**.")
            else:
                st.success("🎉 You have met all the required skills specified in the job description!")

        # TAB 2: LEARNING ROADMAP FOR MISSING SKILLS
        with tab_learn:
            st.subheader("📚 Recommended Learning Topics for Missing Skills")
            st.write("Targeted topics, recommended projects, and free learning documentation to help you close your skill gap:")

            if xai_report["missing"]:
                for item in xai_report["missing"]:
                    st.markdown(f"#### 🎯 {item['skill']} (`{item['category']}`)")
                    st.markdown("**Key Topics to Master:**")
                    for topic in item["learning_topics"]:
                        st.markdown(f"- {topic}")
                    st.markdown(f"**💡 Hands-on Project Idea:** {item['suggested_project']}")
                    st.markdown(f"**🔗 Recommended Documentation / Resource:** [{item['learning_resource']}]({item['learning_resource']})")
                    st.markdown("---")
            else:
                st.success("No missing skills! You're ready to apply.")

        # TAB 3: EXTRACTED TEXT INSPECTOR
        with tab_text:
            st.subheader("📄 Raw Extracted Text Inspection")
            st.write("Review the raw parsed text extracted from your PDF resume and the cleaned Job Description:")

            t_col1, t_col2 = st.columns(2)
            with t_col1:
                st.markdown("**Extracted Resume Text:**")
                st.text_area("Resume Text", clean_res_text, height=250, disabled=True)
            with t_col2:
                st.markdown("**Cleaned Job Description Text:**")
                st.text_area("JD Text", clean_jd, height=250, disabled=True)
