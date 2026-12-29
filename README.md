# ELEVATE AI/ML Internship - Task 2: Movie Review Sentiment Analysis
### Live Demo
[Try the Movie Review Sentiment Analyzer on Streamlit](https://movie-review-sentiment-analysis-cxhexpu5dmcskbdyhye262.streamlit.app/)

This project builds a baseline NLP sentiment analysis model using the IMDB 50K Movie Reviews dataset to classify reviews as **Positive** or **Negative**.

## Key Steps
1. **EDA:** Explored 50,000 reviews (25k positive, 25k negative), removed 418 duplicates (49,582 remaining), and analyzed review length distributions.
2. **Text Cleaning:** Lowercased text, removed HTML tags, URLs, numbers, punctuation, and stopwords (preserving negation words like `not`, `no`, `never`), and applied lemmatization.
3. **Visualization:** Generated Word Clouds and Top 20 unigram/bigram plots for both sentiments.
4. **Feature Extraction:** 80/20 stratified split using `CountVectorizer` (BoW) and `TfidfVectorizer` (unigrams + bigrams, max 20,000 features).
5. **Model Training & Comparison:** Compared Multinomial Naive Bayes, Logistic Regression, and Linear SVM.
6. **Deployment:** Saved the best model and vectorizer with `joblib` and built a `predict_sentiment()` function with confidence scores.

## Word Clouds
![Word Clouds](wordclouds.png)

## Model Comparison Table
| Features | Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **TF-IDF** | **Logistic Regression** | **0.8998** | **0.8921** | **0.9104** | **0.9012** |
| TF-IDF | Linear SVM | 0.8970 | 0.8950 | 0.9005 | 0.8977 |
| BoW | Logistic Regression | 0.8846 | 0.8854 | 0.8847 | 0.8850 |
| TF-IDF | Multinomial NB | 0.8780 | 0.8710 | 0.8885 | 0.8796 |
| BoW | Multinomial NB | 0.8699 | 0.8692 | 0.8720 | 0.8706 |
| BoW | Linear SVM | 0.8675 | 0.8686 | 0.8672 | 0.8679 |

## Sample Predictions on Custom Reviews
| Review | Prediction | Confidence |
| :--- | :---: | :---: |
| "An absolute masterpiece! The cinematography and acting were breathtaking." | Positive | 75.93% |
| "I waited two hours for this? Terrible script and completely boring." | Negative | 99.64% |
| "It was not bad at all, actually I really enjoyed the twist at the end." | Positive | 65.81% |
| "Never watching a movie from this director again. Total waste of time." | Negative | 99.08% |
| "Average movie. Good music, but the plot felt weak and predictable." | Negative | 88.86% |
