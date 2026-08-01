# Fake News Detection using Machine Learning and NLP

## Problem Statement
The rapid spread of misinformation on social media platforms has made fake news detection a critical challenge in modern society. Fake news can influence public opinion, manipulate elections, and create social unrest. Traditional fact-checking methods are slow and cannot keep up with the volume of information generated online. This project builds an automated fake news detection system using Machine Learning and Natural Language Processing (NLP) to classify news articles as real or fake, applying preprocessing, feature extraction, and a comparative multi-model classification approach.

## Dataset
The project uses two CSV files:
- `Fake.csv` — fake news articles (labeled `0`)
- `True.csv` — real news articles (labeled `1`)
- Kaggle Link:import kagglehub

# Download latest version
path = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")

print("Path to dataset files:", path)

The two datasets are concatenated and shuffled into a single labeled DataFrame for training and evaluation.

## Project Pipeline

1. **Data Loading & Labeling** — Load `Fake.csv` and `True.csv`, assign labels, merge, and shuffle.
2. **Text Preprocessing**
   - Lowercasing
   - Removal of non-word characters and URLs
   - Removal of newline characters
   - Stopword removal (using scikit-learn's `ENGLISH_STOP_WORDS`)
3. **Exploratory Data Analysis (EDA)**
   - Class distribution bar chart (Fake vs. Real)
   - Text length histograms for fake vs. real articles
   - Word clouds for fake and real news to visualize common terms
4. **Feature Extraction** — TF-IDF vectorization (top 5,000 features) on cleaned text, with an 80/20 train-test split.
5. **Multi-Model Training** — Three classifiers are trained and compared:
   - Logistic Regression
   - Multinomial Naive Bayes
   - Random Forest Classifier
6. **Model Evaluation**
   - Accuracy comparison bar chart
   - 5-fold cross-validation scores
   - ROC curves and AUC scores for all models
   - Confusion matrices per model
7. **Manual Prediction Demo** — A `predict_all_models()` function that cleans a custom input text and returns each model's Fake/Real probability and prediction.

## Models Used

| Model | Purpose |
|---|---|
| Logistic Regression | Linear baseline classifier |
| Multinomial Naive Bayes | Probabilistic model suited to text/TF-IDF features |
| Random Forest Classifier | Ensemble tree-based model for non-linear patterns |

## Results & Findings

- A comparative analysis was performed across all three models rather than selecting a single best model, evaluated via accuracy, cross-validation, ROC-AUC, and confusion matrices.
- **Random Forest** achieved high cross-validation accuracy but generalized poorly to unseen or short text inputs.
- **Logistic Regression** and **Naive Bayes** showed more stable and interpretable behavior overall.
- Manual testing with custom input samples further validated model behavior, showing that each algorithm captures different textual patterns — reinforcing the value of a multi-model comparison over relying on a single classifier.

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
wordcloud
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn wordcloud
```

## Usage

1. Place `Fake.csv` and `True.csv` in the same directory as the notebook.
2. Run all cells in `Fake_News_Detection.ipynb` sequentially.
3. Use the `predict_all_models(text)` function at the end of the notebook to test the trained models on your own custom news text.

## File Structure

```
.
├── Fake_News_Detection.ipynb   # Main notebook (this project)
├── Fake.csv                    # Fake news dataset (not included)
├── True.csv                    # Real news dataset (not included)
└── README.md
```

## Notes
- The datasets (`Fake.csv`, `True.csv`) are not included in this repository and must be sourced separately (e.g., the commonly used Kaggle "Fake and Real News Dataset").
- Model objects are retrained each run; no persistence (e.g., `pickle`/`joblib`) is currently implemented.
