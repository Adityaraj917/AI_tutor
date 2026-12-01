**AI Tutor: Science Q&A and Adaptive Quiz System**

An interactive study assistant built with **Streamlit** and classical machine learning. It retrieves answers from study material, quizzes students with gamified practice, and gives an AI "second opinion" on each answer. **No large language model is used.**

🔗 **Live demo:** [your-app-link.streamlit.app]




**Features**

| Page | What it does |
|---|---|
|  **Resources** | Browse questions and passages, filter by topic and split, preprocessing demo, data insights, fun facts |
|  **Ask the Tutor** | Type a doubt, get the best matching passages with highlighted keywords, a quick answer, and  feedback |
|  **Topic Analysis** | Topic distribution, AI-estimated difficulty per topic, key terms per topic |
|  **Quiz** | Topic, mixed or weak-area modes, hints, XP, levels, streaks, badges, and an AI confidence chart after each answer |
|  **Performance** | Model metrics, confusion matrix, model comparison, and your personal learning progress |

**How It Works**

1. **Dataset:** SciQ (Welbl et al., 2017), science multiple-choice questions with supporting passages.
2. **Preprocessing:** lowercasing, punctuation removal, stop-word removal, duplicate removal.
3. **Topic discovery:** TF-IDF vectors clustered with **K-Means** into 6 topics.
4. **Passage retrieval**:**TF-IDF (unigrams and bigrams) with cosine similarity** to find the most relevant passages.
5. **Answer prediction:** Each option is turned into features (similarity to the question and passage, word overlap, option length, TF-IDF) and scored by **Logistic Regression**. The highest-probability option is the AI's pick.
6. **Model comparison**: **Logistic Regression** is compared against **Multinomial Naive Bayes**.
7. **Difficulty estimation**: The model's confidence on the correct answer sets each question to Easy, Medium or Hard.
8. **Gamification**: XP, levels, streaks and badges to keep practice engaging.

## Results

| Metric | Score |
|---|---|
| Top-1 passage retrieval | [xx.x%] |
| Top-3 passage retrieval | [xx.x%] |
| Answer accuracy (pick 1 of 4) | [xx.x%] |
| Precision / Recall / F1 | [0.xx / 0.xx / 0.xx] |
| Avg retrieval time | [xx ms] |

## Tech Stack

- **Language:** Python
- **App framework:** Streamlit
- **ML and NLP:** scikit-learn, NLTK, pandas, NumPy, SciPy
- **Visualization:** Plotly (app), Matplotlib and Seaborn (EDA)
- **Data:** Hugging Face `datasets` (SciQ)

## Project Structure

```
AI_tutor/
├── app.py               # Streamlit application
├── tutor_utils.py       # Feature engineering for answer options
├── artifacts.joblib     # Trained vectorizers and classifier
├── df.pkl               # Processed dataset with topics and difficulty
├── passages.pkl         # Unique study passages
├── metrics.json         # Saved evaluation metrics
├── requirements.txt     # Dependencies
└── README.md
```

## Run Locally

```bash
git clone https://github.com/Adityaraj917/AI_tutor.git
cd AI_tutor
pip install -r requirements.txt
streamlit run app.py
```

## Limitations and Future Work

- Retrieval is keyword-based (TF-IDF), so it can miss paraphrased questions. Sentence embeddings would improve this.
- Progress data is stored in shared CSV files, not per-user accounts.
- Planned: user login, spaced repetition, more subjects, and multilingual support.

## Author

**Aditya Raj**
B.Tech Computer Science Engineering (AI & ML), Vivekananda Global University, Jaipur
Subject project: [Subject name / course code]
GitHub: [@Adityaraj917](https://github.com/Adityaraj917)

## Acknowledgements

Dataset: Welbl, Liu and Gardner (2017), *Crowdsourcing Multiple Choice Science Questions* (SciQ).
