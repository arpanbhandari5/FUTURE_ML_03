import os
import re
from typing import List, Dict, Set, Optional

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


@st.cache_resource
def _ensure_nltk():
    """Download NLTK data once per session."""
    try:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)  # required by newer NLTK for word_tokenize
        nltk.download("stopwords", quiet=True)
        nltk.download("wordnet", quiet=True)
    except Exception:
        # Fail gracefully; app can still run if data already present.
        pass


_ensure_nltk()

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"[^a-z+\s]", " ", text)
    tokens = nltk.word_tokenize(text)

    cleaned_tokens = []
    for tok in tokens:
        if tok in STOP_WORDS:
            continue
        lemma = LEMMATIZER.lemmatize(tok)
        cleaned_tokens.append(lemma)

    return " ".join(cleaned_tokens)


SKILL_LIST = [
    # Programming languages
    "python",
    "java",
    "c++",
    "c",
    "c#",
    "javascript",
    "typescript",
    "r",
    "sql",
    "scala",
    "matlab",
    # Data / ML
    "machine learning",
    "deep learning",
    "data analysis",
    "data science",
    "statistical modeling",
    "computer vision",
    "nlp",
    "natural language processing",
    "time series",
    # Libraries & tools
    "pandas",
    "numpy",
    "scikit-learn",
    "sklearn",
    "tensorflow",
    "keras",
    "pytorch",
    "matplotlib",
    "seaborn",
    "spark",
    "hadoop",
    "tableau",
    "power bi",
    # Databases & cloud
    "mysql",
    "postgresql",
    "mongodb",
    "aws",
    "azure",
    "gcp",
    "docker",
    "kubernetes",
    # General
    "git",
    "linux",
    "api",
    "rest",
    "agile",
    "scrum",
]


def normalize_skill(skill: str) -> str:
    return skill.lower().strip()


NORMALIZED_SKILLS = {normalize_skill(s) for s in SKILL_LIST}


def extract_skills_from_text(text: str, skill_set: Optional[Set[str]] = None) -> Set[str]:
    if skill_set is None:
        skill_set = NORMALIZED_SKILLS

    text_norm = " " + text.lower() + " "
    found: Set[str] = set()

    for skill in skill_set:
        pattern = f" {re.escape(skill)} "
        if re.search(pattern, text_norm):
            found.add(skill)

    return found


def build_tfidf_and_similarity(resume_texts: List[str], job_description: str) -> Dict[str, np.ndarray]:
    all_docs = list(resume_texts) + [job_description]
    cleaned_docs = [clean_text(t) for t in all_docs]

    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(cleaned_docs)

    resume_vecs = tfidf_matrix[:-1]
    jd_vec = tfidf_matrix[-1]

    sims = cosine_similarity(resume_vecs, jd_vec)
    sims = sims.flatten()

    return {
        "vectorizer": vectorizer,
        "resume_vectors": resume_vecs,
        "job_vector": jd_vec,
        "similarities": sims,
    }


def compute_skill_coverage(
    resumes_df: pd.DataFrame, job_description: str, required_skills: Optional[Set[str]] = None
) -> (pd.DataFrame, Set[str]):
    if required_skills is None:
        required_skills = extract_skills_from_text(job_description)

    required_skills = set(required_skills)

    matched_list = []
    missing_list = []
    coverage_scores = []

    for text in resumes_df["resume_text"].tolist():
        skills_in_resume = extract_skills_from_text(text)
        matched = sorted(required_skills.intersection(skills_in_resume))
        missing = sorted(required_skills.difference(skills_in_resume))

        matched_list.append(matched)
        missing_list.append(missing)

        if required_skills:
            coverage = len(matched) / len(required_skills)
        else:
            coverage = 0.0

        coverage_scores.append(coverage)

    resumes_df = resumes_df.copy()
    resumes_df["matched_skills"] = matched_list
    resumes_df["missing_skills"] = missing_list
    resumes_df["skill_coverage"] = coverage_scores

    return resumes_df, required_skills


def detect_text_column(df: pd.DataFrame) -> str:
    candidates = ["Resume", "resume", "resume_text", "text"]
    for col in candidates:
        if col in df.columns:
            return col
    # Fallback: longest average length column
    return max(df.columns, key=lambda c: df[c].astype(str).str.len().mean())


def run_scoring(job_description: str, resumes_df: pd.DataFrame, w_sim: float, w_skill: float) -> pd.DataFrame:
    resumes_df = resumes_df.copy()
    resumes_df["resume_id"] = resumes_df.index.astype(str)

    sim_result = build_tfidf_and_similarity(
        resume_texts=resumes_df["resume_text"].tolist(), job_description=job_description
    )
    similarities = sim_result["similarities"]

    resumes_with_skills, required_skills = compute_skill_coverage(resumes_df, job_description)
    resumes_with_skills["similarity"] = similarities

    if not np.isclose(w_sim + w_skill, 1.0):
        total = w_sim + w_skill
        w_sim /= total
        w_skill /= total

    resumes_with_skills["final_score"] = (
        w_sim * resumes_with_skills["similarity"] + w_skill * resumes_with_skills["skill_coverage"]
    )

    ranked = resumes_with_skills.sort_values("final_score", ascending=False).reset_index(drop=True)
    ranked.attrs["required_skills"] = sorted(required_skills)
    return ranked


def main():
    st.title("Resume / Candidate Screening System")
    st.write(
        "Upload a resume CSV and paste a job description. "
        "The app will score, rank, and highlight skill gaps for each candidate."
    )

    with st.sidebar:
        st.header("Scoring Weights")
        w_sim = st.slider("Text similarity weight", 0.0, 1.0, 0.7, 0.05)
        w_skill = st.slider("Skill coverage weight", 0.0, 1.0, 0.3, 0.05)
        top_n = st.slider("Top N candidates to display", 1, 50, 10, 1)

    st.subheader("1. Job Description")
    jd_text = st.text_area(
        "Paste the job description here",
        height=200,
        placeholder="Enter the full job description for the role...",
    )

    st.subheader("2. Upload Resume CSV")
    uploaded_file = st.file_uploader(
        "Upload a CSV file with resumes (e.g., Kaggle Resume Dataset).",
        type=["csv"],
    )

    if st.button("Run Screening"):
        if not jd_text.strip():
            st.error("Please paste a job description.")
            return
        if uploaded_file is None:
            st.error("Please upload a resume CSV file.")
            return

        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            return

        if df.empty:
            st.error("The uploaded CSV is empty.")
            return

        text_col = detect_text_column(df)
        st.info(f"Detected resume text column: `{text_col}`")

        resumes_df = pd.DataFrame({"resume_text": df[text_col].astype(str)})

        with st.spinner("Scoring and ranking candidates..."):
            ranked = run_scoring(jd_text, resumes_df, w_sim=w_sim, w_skill=w_skill)

        required_skills = ranked.attrs.get("required_skills", [])

        st.subheader("Required Skills (extracted from JD)")
        if required_skills:
            st.write(", ".join(required_skills))
        else:
            st.write("No known skills detected in the job description. "
                     "Try mentioning technologies like Python, SQL, TensorFlow, etc.")

        st.subheader("Top Candidates")
        display_cols = [
            "resume_id",
            "final_score",
            "similarity",
            "skill_coverage",
            "matched_skills",
            "missing_skills",
        ]
        st.dataframe(ranked.head(top_n)[display_cols])

        # ---------- Visualizations ----------
        st.subheader("Visualizations")

        top = ranked.head(10)
        required_skills = ranked.attrs.get("required_skills", [])

        col_v1, col_v2 = st.columns(2)

        with col_v1:
            st.markdown("**Top 10: Match score (final score)**")
            fig1, ax1 = plt.subplots(figsize=(8, 4))
            ax1.barh(range(len(top)), top["final_score"].values, color="steelblue", edgecolor="navy", alpha=0.85)
            ax1.set_yticks(range(len(top)))
            ax1.set_yticklabels([f"Candidate {r}" for r in top["resume_id"].values], fontsize=9)
            ax1.set_xlabel("Final score")
            ax1.invert_yaxis()
            ax1.set_xlim(0, 1.0)
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_v2:
            st.markdown("**Similarity score distribution (all candidates)**")
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            ax2.hist(ranked["similarity"], bins=min(50, max(10, len(ranked) // 5)), color="teal", alpha=0.7, edgecolor="black")
            ax2.set_xlabel("Similarity score")
            ax2.set_ylabel("Count")
            ax2.axvline(ranked["similarity"].median(), color="red", linestyle="--", label="Median")
            ax2.legend()
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        st.markdown("**Candidate skill match matrix (top 10)**")
        if required_skills:
            # Rows: top 10 candidates, Cols: required skills. 1 = matched, 0 = missing
            matrix = np.zeros((len(top), len(required_skills)))
            for pos, (_, row) in enumerate(top.iterrows()):
                matched = set(row["matched_skills"]) if isinstance(row["matched_skills"], (list, set)) else set()
                for j, skill in enumerate(required_skills):
                    matrix[pos, j] = 1 if skill in matched else 0
            skill_df = pd.DataFrame(
                matrix,
                index=[f"C{i+1}" for i in range(len(top))],
                columns=required_skills,
            )
            fig3, ax3 = plt.subplots(figsize=(max(8, len(required_skills) * 0.5), 4))
            sns.heatmap(skill_df, annot=True, fmt=".0f", cmap="RdYlGn", cbar_kws={"label": "Matched (1) / Missing (0)"}, ax=ax3, vmin=0, vmax=1)
            ax3.set_xlabel("Required skill")
            ax3.set_ylabel("Candidate (top 10)")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)
        else:
            st.info("No required skills extracted from JD; skill matrix skipped.")

        st.subheader("Download Full Results")
        csv_bytes = ranked.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download results as CSV",
            data=csv_bytes,
            file_name="ranked_resumes.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()

