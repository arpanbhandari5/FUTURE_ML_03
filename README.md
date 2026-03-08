# Resume / Candidate Screening System

This project implements a **Machine Learning–based resume screening system** for the Future Interns **Machine Learning Task 3 (2026)**.

It reads resume text, compares it to a job description, and ranks candidates based on how well they fit the role, while also highlighting missing skills.

## Features

- **Resume text cleaning & preprocessing**
- **Skill extraction** using simple NLP rules and keyword matching
- **Job description parsing**
- **Resume-to-role similarity scoring** using TF–IDF + cosine similarity
- **Candidate ranking** based on a composite score
- **Skill gap identification** (which required skills are missing in each resume)

This is designed to be **explainable and beginner-friendly**, similar to real HR-tech screening tools but on a smaller scale.

## Project Structure

- `requirements.txt` – Python dependencies
- `resume_screening.ipynb` – Main Jupyter Notebook with the full workflow
- `data/` – Place your datasets here (created by you)
  - `data/resume_dataset.csv` (optional) – CSV of resumes (e.g., Kaggle resume dataset)
  - `data/job_description.txt` – Plain-text job description for the target role
  - `data/resumes/` – Optional folder of individual `.txt` resumes

## Setup

1. **Create a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # on Windows
   # or
   source .venv/bin/activate  # on macOS/Linux
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare data**:

   - Download any of the recommended datasets (e.g. Kaggle **Resume Dataset**).
   - Save a CSV file like:
     - `data/resume_dataset.csv` with a text column (e.g. `Resume`).
   - Create a job description file:
     - `data/job_description.txt` containing the job description text you want to match against.

4. **Run the notebook**:

   - Start Jupyter:

     ```bash
     jupyter notebook
     ```

   - Open `resume_screening.ipynb` and run the cells in order.

## How the Model Works (High Level)

1. **Preprocessing**
   - Lowercasing, removing punctuation, stopwords, and extra whitespace.
   - Optional lemmatization (bringing words to their base form).

2. **Skill Extraction**
   - Define a **skill dictionary / list** (e.g. Python, SQL, Machine Learning, TensorFlow, etc.).
   - Extract which of these skills appear in:
     - The job description (required skills).
     - Each resume (candidate skills).

3. **Vectorization & Similarity**
   - Use **TF–IDF vectorization** (`scikit-learn`) on resumes + job description.
   - Compute **cosine similarity** between each resume and the job description.

4. **Scoring & Ranking**
   - For each resume, compute:
     - Text similarity score.
     - Skill coverage score = fraction of required skills present in resume.
   - Combine into a **final composite score**, e.g.:
     - `final_score = 0.7 * similarity + 0.3 * skill_coverage`
   - Sort candidates by `final_score` (highest first).

5. **Skill Gap Analysis**
   - For each candidate:
     - List **matched skills**.
     - List **missing skills** (required but not found in resume).

## Interpreting the Results

The notebook produces a table / DataFrame that shows, for each candidate:

- Overall **fit score**
- **Similarity score** (textual fit)
- **Skill coverage** (how many required skills they have)
- **Matched skills**
- **Missing skills**

You can share:

- Screenshots of the ranking table.
- Explanations of **why** the top candidates rank higher.
- Examples of **missing skills** for weaker resumes.

This explanation is friendly for:

- Recruiters
- HR managers
- HR-tech startups

## Extending the Project (Ideas)

- Add **weighting** for especially important skills.
- Customize skill lists per role (Data Scientist, Web Developer, etc.).
- Add basic **visualizations** (bar charts for top candidates, heatmaps for skill coverage).
- Replace rule-based skills with a **more advanced NLP pipeline** (e.g., spaCy NER or pre-trained embeddings).

## Notes for Future Interns Submission

- Ensure your **GitHub repository is public** and contains:
  - This `README.md`
  - `requirements.txt`
  - `resume_screening.ipynb`
  - An example `data/` folder structure (you can anonymize or simulate resumes).
- In your report or GitHub README, clearly explain:
  - **How resumes are scored**
  - **Why certain candidates rank higher**
  - **What skills are missing** from lower-ranked candidates

