"""
skill_extractor.py
------------------
Module for detecting technical and professional skills from text
using a predefined Python dictionary and rule-based keyword extraction.
Provides snippet extraction for transparent Explainable AI evidence.
"""

import re
from typing import Dict, List, Any

# ============================================================================
# 1. PREDEFINED SKILLS DATABASE (Grouped by Category)
# ============================================================================
SKILLS_DATABASE: Dict[str, List[str]] = {
    "Programming Languages": [
        "Python", "Java", "C++", "C", "C#", "JavaScript", "TypeScript",
        "Go", "Ruby", "PHP", "Swift", "Kotlin", "Rust", "R", "Dart", "Scala"
    ],
    "Web & App Development": [
        "HTML", "CSS", "React", "Angular", "Vue", "Node.js", "Express",
        "Django", "Flask", "FastAPI", "Spring Boot", "Next.js", "Bootstrap",
        "Tailwind CSS", "REST API", "GraphQL"
    ],
    "Data Science & AI": [
        "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
        "Data Analysis", "Pandas", "NumPy", "Scikit-learn", "TensorFlow",
        "PyTorch", "Matplotlib", "Seaborn", "Tableau", "Power BI",
        "Data Visualization", "Statistics", "Data Mining", "Big Data"
    ],
    "Database Systems": [
        "SQL", "MySQL", "PostgreSQL", "MongoDB", "SQLite", "Redis",
        "Oracle", "Firebase", "Cassandra"
    ],
    "Cloud & DevOps": [
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Git", "GitHub",
        "GitLab", "CI/CD", "Linux", "Jenkins", "Terraform", "Ansible"
    ],
    "Core CS & Methodologies": [
        "Data Structures", "Algorithms", "OOP", "System Design",
        "Agile", "Scrum", "Jira", "Unit Testing", "Debugging"
    ],
    "Professional & Soft Skills": [
        "Communication", "Leadership", "Problem Solving", "Teamwork",
        "Critical Thinking", "Time Management", "Adaptability", "Collaboration"
    ]
}

# ============================================================================
# 2. LEARNING RECOMMENDATIONS & TOPICS FOR SKILLS
# ============================================================================
SKILL_LEARNING_GUIDE: Dict[str, Dict[str, Any]] = {
    "Python": {
        "topics": ["Variables, Data Types, and Loops", "OOP Concepts (Classes, Objects, Inheritance)", "Virtual Environments & Package Management", "File I/O and Exception Handling"],
        "project": "Build a CLI Task Manager or an automated Web Scraper using BeautifulSoup.",
        "resource": "Official Python Tutorial (https://docs.python.org/3/tutorial/)"
    },
    "Machine Learning": {
        "topics": ["Supervised vs Unsupervised Learning", "Linear & Logistic Regression, Decision Trees", "Model Evaluation (Confusion Matrix, Precision, Recall, F1)", "Cross-Validation and Hyperparameter Tuning"],
        "project": "Predict house prices or classify customer churn using Scikit-Learn.",
        "resource": "Scikit-Learn Getting Started Guide (https://scikit-learn.org/stable/getting_started.html)"
    },
    "Deep Learning": {
        "topics": ["Neural Network Architecture & Backpropagation", "Activation Functions & Optimizers (Adam, SGD)", "Convolutional Neural Networks (CNN) for Images", "Recurrent Neural Networks (RNN/LSTM)"],
        "project": "Build a handwritten digit classifier using MNIST in PyTorch or TensorFlow.",
        "resource": "DeepLearning.AI / TensorFlow Tutorials (https://www.tensorflow.org/tutorials)"
    },
    "NLP": {
        "topics": ["Text Preprocessing (Tokenization, Lemmatization, Stopwords)", "TF-IDF Vectorization & Bag of Words", "Word Embeddings (Word2Vec, GloVe)", "Sentiment Analysis & Transformer Basics"],
        "project": "Create a movie review sentiment analyzer with NLTK and Scikit-learn.",
        "resource": "NLTK Documentation & Hugging Face Course (https://huggingface.co/learn/nlp-course)"
    },
    "Computer Vision": {
        "topics": ["Image Processing Fundamentals (Thresholding, Filtering)", "OpenCV operations and Color Spaces", "Feature Detection and Edge Detection", "Object Detection with YOLO or Haar Cascades"],
        "project": "Build a real-time face and eye detector using OpenCV webcam feed.",
        "resource": "OpenCV Official Tutorials (https://docs.opencv.org/master/d9/df8/tutorial_root.html)"
    },
    "Pandas": {
        "topics": ["Series & DataFrame Data Structures", "Filtering, Sorting, and Missing Value Handling", "GroupBy, Aggregation, and Pivot Tables", "Merging, Joining, and Date-Time Operations"],
        "project": "Perform Exploratory Data Analysis (EDA) on a COVID-19 or Titanic dataset.",
        "resource": "Pandas 10-Minute Guide (https://pandas.pydata.org/docs/user_guide/10min.html)"
    },
    "NumPy": {
        "topics": ["N-dimensional Array Creation & Indexing", "Vectorized Operations and Broadcasting", "Matrix Multiplication and Linear Algebra", "Random Sampling and Statistical Functions"],
        "project": "Implement vector mathematics and a simple linear regression from scratch.",
        "resource": "NumPy Absolute Beginner Guide (https://numpy.org/doc/stable/user/absolute_beginners.html)"
    },
    "Scikit-learn": {
        "topics": ["Estimator & Transformer API", "Pipeline construction for preprocessing", "Train/Test Split and Stratified K-Fold", "Ensemble Methods (Random Forests, Gradient Boosting)"],
        "project": "Build an end-to-end classification pipeline for medical disease diagnosis.",
        "resource": "Scikit-Learn User Guide (https://scikit-learn.org/stable/user_guide.html)"
    },
    "SQL": {
        "topics": ["SELECT, WHERE, ORDER BY, GROUP BY, HAVING", "Inner, Left, Right, and Full Outer JOINs", "Aggregate Functions (SUM, AVG, COUNT, MIN, MAX)", "Subqueries, Indexing, and Normalization"],
        "project": "Design a relational database schema for an Online Bookstore with SQL queries.",
        "resource": "W3Schools SQL Tutorial (https://www.w3schools.com/sql/)"
    },
    "MySQL": {
        "topics": ["Database creation and user permission management", "Data integrity constraints (Primary & Foreign Keys)", "Indexing and Query Optimization with EXPLAIN", "Transactions and ACID Properties"],
        "project": "Develop a student grading management database backend.",
        "resource": "MySQL Documentation (https://dev.mysql.com/doc/refman/8.0/en/tutorial.html)"
    },
    "PostgreSQL": {
        "topics": ["Advanced data types (JSONB, Arrays)", "Complex Joins and Window Functions", "Stored Procedures and Triggers", "Full-text search indexing"],
        "project": "Build a blogging database with full-text search and tag indexing.",
        "resource": "PostgreSQL Tutorial (https://www.postgresqltutorial.com/)"
    },
    "MongoDB": {
        "topics": ["BSON document format vs Relational rows", "CRUD operations with PyMongo / Mongoose", "Aggregation Pipeline ($match, $group, $project)", "Indexes and schema validation"],
        "project": "Create a document store for product catalog in an e-commerce platform.",
        "resource": "MongoDB University / Official Docs (https://www.mongodb.com/docs/)"
    },
    "React": {
        "topics": ["JSX syntax and component hierarchy", "State & Props management (useState, useEffect)", "Handling user events and form inputs", "Routing with React Router & Context API"],
        "project": "Build a responsive Weather Dashboard consuming a free weather API.",
        "resource": "React Official Docs (https://react.dev/learn)"
    },
    "JavaScript": {
        "topics": ["ES6+ syntax (Arrow functions, Destructuring, Promises)", "Async/Await and Fetch API", "DOM manipulation and Event Listeners", "Scope, Closures, and Prototypes"],
        "project": "Build an interactive Quiz App or Currency Converter.",
        "resource": "MDN Web Docs JavaScript (https://developer.mozilla.org/en-US/docs/Web/JavaScript)"
    },
    "HTML": {
        "topics": ["Semantic tags (<header>, <nav>, <article>, <section>)", "Forms, inputs, and validation attributes", "Audio, video, and multimedia embedding", "Accessibility (ARIA roles and alt tags)"],
        "project": "Design a structured, accessible personal portfolio website page.",
        "resource": "MDN HTML Basics (https://developer.mozilla.org/en-US/docs/Learn/HTML)"
    },
    "CSS": {
        "topics": ["Box Model (Margin, Border, Padding, Content)", "Flexbox and CSS Grid layouts", "Responsive design with Media Queries", "CSS Variables, Transitions, and Animations"],
        "project": "Create a modern, responsive product landing page without external frameworks.",
        "resource": "MDN CSS Guide (https://developer.mozilla.org/en-US/docs/Learn/CSS)"
    },
    "Node.js": {
        "topics": ["Event loop, non-blocking I/O, and asynchronous patterns", "Built-in modules (fs, path, http)", "NPM package management and package.json", "Express.js RESTful route creation"],
        "project": "Build a REST API for a Note Taking application with CRUD capabilities.",
        "resource": "Node.js Official Docs (https://nodejs.org/en/docs/)"
    },
    "Django": {
        "topics": ["MVT (Model-View-Template) architectural pattern", "Django ORM and database migrations", "Admin interface customization", "User authentication and session management"],
        "project": "Build a full-featured Blog or Recipe Sharing web app with authentication.",
        "resource": "Django Girls Tutorial / Official Docs (https://docs.djangoproject.com/)"
    },
    "Flask": {
        "topics": ["Application routing and view functions", "Jinja2 templating and static files", "Request handling and JSON responses", "Blueprints for modular application design"],
        "project": "Create a RESTful API service that serves machine learning predictions.",
        "resource": "Flask Quickstart (https://flask.palletsprojects.com/en/latest/quickstart/)"
    },
    "FastAPI": {
        "topics": ["Type hints and Pydantic data validation", "Automatic Swagger/OpenAPI documentation", "Asynchronous endpoints (async def)", "Dependency Injection and background tasks"],
        "project": "Deploy an AI/ML model inference API with interactive Swagger documentation.",
        "resource": "FastAPI Official Tutorial (https://fastapi.tiangolo.com/tutorial/)"
    },
    "Docker": {
        "topics": ["Containers vs Virtual Machines", "Writing custom Dockerfiles (FROM, RUN, COPY, CMD)", "Building and tagging images (`docker build`)", "Multi-container orchestration with Docker Compose"],
        "project": "Containerize a Python Streamlit app or Flask API with Docker.",
        "resource": "Docker Get Started (https://docs.docker.com/get-started/)"
    },
    "Kubernetes": {
        "topics": ["Pods, Deployments, and Services", "kubectl command-line utility basics", "ConfigMaps and Secrets for environment config", "Horizontal Pod Autoscaling (HPA)"],
        "project": "Deploy a containerized application to a local Minikube cluster.",
        "resource": "Kubernetes Basics (https://kubernetes.io/docs/tutorials/kubernetes-basics/)"
    },
    "AWS": {
        "topics": ["Compute with EC2 and AWS Lambda", "Storage with S3 buckets and lifecycle rules", "IAM Roles, Policies, and Security Groups", "Relational Database Service (RDS)"],
        "project": "Host a static website on AWS S3 and set up a serverless API with Lambda.",
        "resource": "AWS Free Tier Hands-On Labs (https://aws.amazon.com/getting-started/)"
    },
    "Git": {
        "topics": ["git init, clone, add, commit, push, pull", "Branching, merging, and resolving merge conflicts", "git log, diff, stash, and reset", "Pull requests and collaborative workflows"],
        "project": "Maintain a version-controlled repository on GitHub with clean commit history.",
        "resource": "Git Book (https://git-scm.com/book/en/v2)"
    },
    "GitHub": {
        "topics": ["Repository management and README creation", "Pull Requests, Code Reviews, and Issues", "GitHub Actions CI/CD workflows", "GitHub Pages for hosting projects"],
        "project": "Build a GitHub Actions workflow to run automated unit tests on push.",
        "resource": "GitHub Skills (https://skills.github.com/)"
    },
    "Data Structures": {
        "topics": ["Arrays, Linked Lists, Stacks, and Queues", "Binary Trees, BSTs, and Heaps", "Hash Tables and Hash Maps", "Graphs and Graph Traversals (BFS, DFS)"],
        "project": "Implement core data structures from scratch in Python with unit tests.",
        "resource": "GeeksforGeeks Data Structures (https://www.geeksforgeeks.org/data-structures/)"
    },
    "Algorithms": {
        "topics": ["Time & Space Complexity (Big-O notation)", "Sorting & Searching (Binary Search, QuickSort, MergeSort)", "Recursion and Dynamic Programming", "Greedy Algorithms and Two-Pointer Techniques"],
        "project": "Solve and document 30 curated LeetCode / HackerRank problems.",
        "resource": "GeeksforGeeks Algorithms (https://www.geeksforgeeks.org/fundamentals-of-algorithms/)"
    },
    "Tableau": {
        "topics": ["Data connections and data cleaning in Tableau", "Dimensions vs Measures", "Calculated fields and parameters", "Interactive dashboard creation and storyboards"],
        "project": "Create a Sales Performance or Superstore Dashboard in Tableau Public.",
        "resource": "Tableau Free Training Videos (https://www.tableau.com/learn/training)"
    },
    "Power BI": {
        "topics": ["Power Query for ETL and data transformation", "Data Modeling and Star Schemas", "DAX basics (CALCULATE, RELATED, SUMX)", "Interactive visualization reports and drill-downs"],
        "project": "Build an HR Analytics dashboard showing attrition rates and metrics.",
        "resource": "Microsoft Power BI Guided Learning (https://learn.microsoft.com/en-us/power-bi/)"
    },
    "Communication": {
        "topics": ["Technical documentation writing", "Presenting complex ideas to non-technical stakeholders", "Active listening in engineering discussions", "Constructive peer code review feedback"],
        "project": "Write a clear project technical report or deliver a 5-minute project demo video.",
        "resource": "Google Technical Writing Courses (https://developers.google.com/tech-writing)"
    },
    "Problem Solving": {
        "topics": ["Deconstructing ambiguous requirements into modular steps", "Root Cause Analysis (5 Whys framework)", "Algorithmic thinking and edge-case testing", "Optimization and trade-off analysis"],
        "project": "Document a bug post-mortem describing an issue, root cause, and fix.",
        "resource": "Harvard CS50's Understanding Technology & Problem Solving"
    }
}


def _build_regex_pattern(skill_name: str) -> str:
    """
    Builds a robust regular expression pattern for matching a skill.
    Escapes special regex characters while handling edge cases like:
    - C++ (must match C++ but not C+++)
    - C# (must match C#)
    - .NET (must match .NET)
    - Node.js (must match Node.js / Nodejs)
    - CI/CD (must match CI/CD or CI-CD)
    """
    s = skill_name.strip()
    
    # Custom regex overrides for tricky programming terms
    if s.lower() == "c++":
        return r"(?i)(?:\b|\s)c\+\+(?:[\s,.;:!?]|$)"
    elif s.lower() == "c#":
        return r"(?i)(?:\b|\s)c\#(?:[\s,.;:!?]|$)"
    elif s.lower() == "c":
        # 'C' as a standalone programming language (not a single letter inside words)
        return r"(?i)(?:\b|\s)c(?:[\s,.;:!?]|$)"
    elif s.lower() == ".net":
        return r"(?i)(?:\b|\s)\.net(?:[\s,.;:!?]|$)"
    elif s.lower() in ["node.js", "nodejs"]:
        return r"(?i)\bnode(?:\.js|js)\b"
    elif s.lower() in ["ci/cd", "ci-cd"]:
        return r"(?i)\bci[\/\-]cd\b"
    elif s.lower() in ["scikit-learn", "sklearn"]:
        return r"(?i)\b(?:scikit[\s\-]learn|sklearn)\b"
    elif s.lower() in ["rest api", "apis", "api"]:
        return r"(?i)\brest(?:\s+api|\s+apis)?\b"
    else:
        # Standard word boundary regex
        escaped = re.escape(s)
        return rf"(?i)\b{escaped}\b"


def extract_skills(text: str) -> Dict[str, Any]:
    """
    Extracts skills from input text based on the predefined skills database.
    
    Parameters:
        text (str): The raw text (from Resume or Job Description).
        
    Returns:
        dict containing:
            - 'skills': List of detected skill names.
            - 'skill_counts': Dictionary mapping each skill to its frequency count.
            - 'skill_snippets': Dictionary mapping each skill to relevant context snippets.
            - 'by_category': Dictionary grouping detected skills by domain category.
    """
    if not text:
        return {
            "skills": [],
            "skill_counts": {},
            "skill_snippets": {},
            "by_category": {}
        }

    # Split text into sentences for snippet extraction
    sentences = re.split(r"(?<=[.!?\n])\s+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 5]

    found_skills = set()
    skill_counts = {}
    skill_snippets = {}
    by_category: Dict[str, List[str]] = {}

    # Iterate through all categories in the predefined database
    for category, skills_list in SKILLS_DATABASE.items():
        for skill in skills_list:
            pattern = _build_regex_pattern(skill)
            matches = list(re.finditer(pattern, text))
            
            if matches:
                found_skills.add(skill)
                skill_counts[skill] = len(matches)
                
                # Find sentence snippets containing this skill (for Explainable AI)
                snippets = []
                for sentence in sentences:
                    if re.search(pattern, sentence):
                        # Shorten if too long
                        clean_sentence = sentence.replace("\n", " ").strip()
                        if len(clean_sentence) > 160:
                            clean_sentence = clean_sentence[:157] + "..."
                        snippets.append(clean_sentence)
                        if len(snippets) >= 2:  # Keep top 2 context snippets
                            break

                skill_snippets[skill] = snippets if snippets else [f"Found in text ({len(matches)} time(s))"]

                # Group by category
                if category not in by_category:
                    by_category[category] = []
                by_category[category].append(skill)

    sorted_skills = sorted(list(found_skills))

    return {
        "skills": sorted_skills,
        "skill_counts": skill_counts,
        "skill_snippets": skill_snippets,
        "by_category": by_category
    }


def get_skill_recommendation(skill_name: str) -> Dict[str, Any]:
    """
    Returns learning topics, a beginner project idea, and resources
    for a given skill. If the skill is not in the customized guide,
    provides a helpful default roadmap.
    """
    if skill_name in SKILL_LEARNING_GUIDE:
        return SKILL_LEARNING_GUIDE[skill_name]
    
    # Generic intelligent fallback
    return {
        "topics": [
            f"Core fundamentals and architecture of {skill_name}",
            f"Standard coding patterns and best practices for {skill_name}",
            f"Hands-on debugging and configuration workflows",
            f"Integrating {skill_name} into modern engineering stacks"
        ],
        "project": f"Create a documented mini-project demonstrating practical use of {skill_name}.",
        "resource": f"Search '{skill_name} official documentation' or FreeCodeCamp tutorial."
    }


if __name__ == "__main__":
    test_text = """
    Software Engineer with 2 years of experience in Python, Pandas, and Machine Learning.
    Built REST APIs using FastAPI and deployed on AWS with Docker.
    Solid knowledge of SQL, MySQL, Git, and Data Structures.
    """
    result = extract_skills(test_text)
    print("Detected skills:", result["skills"])
    print("Detected by category:", result["by_category"])
