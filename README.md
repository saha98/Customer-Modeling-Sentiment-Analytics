# Customer Modeling & Sentiment Analytics
### NLP | Machine Learning | Customer Experience Analytics | Predictive Modeling

## Project Overview

Customer reviews contain valuable insights into customer satisfaction, product experience, and service quality. However, analysing thousands of unstructured reviews manually is time-consuming and makes it difficult to identify recurring customer pain points.

This project implements an end-to-end **Customer Modeling and Sentiment Analytics framework** using Natural Language Processing (NLP) and Machine Learning to analyse customer reviews, discover recurring topics, segment similar experiences, and automatically classify customer sentiment.

The solution combines unsupervised learning techniques for customer feedback exploration with supervised classification models to support data-driven customer experience improvements.

## Business Objectives

- Analyse large volumes of unstructured customer review data.
- Identify recurring customer concerns and satisfaction drivers.
- Discover hidden themes using topic modelling.
- Segment customer reviews based on textual similarities.
- Develop and benchmark machine learning models for sentiment classification.
- Generate actionable insights to help prioritise customer experience improvements.

## Technical Approach & Methodology

The project follows a structured data science workflow:

### 1. Data Preparation & Exploratory Data Analysis
- Loaded and analysed a 20K synthetic Amazon-style customer review dataset.
- Performed missing-value treatment, duplicate removal and data validation.
- Derived sentiment labels from customer ratings:
  - Ratings 1–2: Negative
  - Rating 3: Neutral
  - Ratings 4–5: Positive
- Examined rating distributions and sentiment patterns.

### 2. Text Preprocessing & Feature Engineering
- Applied text normalisation, lowercasing and noise removal.
- Performed tokenisation and stopword removal while preserving important negation terms.
- Implemented TF-IDF (Term Frequency–Inverse Document Frequency) to transform textual reviews into numerical feature vectors.
- Incorporated unigram and bigram features to capture individual words and meaningful word combinations.

### 3. Topic Modelling – Latent Dirichlet Allocation (LDA)
- Applied LDA using a count-based document-term matrix.
- Identified five latent topics representing recurring themes in customer feedback.
- Examined topic-word distributions to interpret customer concerns and experience drivers.

### 4. Customer Review Segmentation – K-Means Clustering
- Applied K-Means clustering on TF-IDF feature representations.
- Grouped reviews into five clusters based on textual similarities.
- Examined representative reviews to understand cluster characteristics and recurring customer patterns.

### 5. Sentiment Classification & Model Benchmarking

Developed and compared five supervised machine learning algorithms:

| Algorithm | Application |
|---|---|
| Logistic Regression | Baseline sentiment classification |
| Multinomial Naive Bayes | Probabilistic text classification |
| Random Forest | Ensemble-based classification |
| Decision Tree | Rule-based classification |
| Linear Support Vector Machine (SVM) | High-dimensional text classification |

**Model evaluation methodology:**
- Stratified train-test split (80:20).
- Five-fold stratified cross-validation.
- Model comparison using accuracy and weighted F1-score.
- Final evaluation using precision, recall, F1-score and confusion matrix.

The complete pipeline incorporates TF-IDF feature extraction and classification to maintain consistent preprocessing and prevent cross-validation data leakage.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Manipulation | Pandas, NumPy |
| Natural Language Processing | NLTK, TF-IDF |
| Topic Modelling | Latent Dirichlet Allocation (LDA) |
| Clustering | K-Means |
| Machine Learning | Scikit-learn, SVM, Logistic Regression, Naive Bayes, Random Forest, Decision Tree |
| Model Evaluation | Cross-validation, Accuracy, Precision, Recall, F1-score |
| Data Visualisation | Matplotlib, Seaborn |
| Development Environment | Jupyter Notebook, Google Colab |

## Key Business Applications

The analytical framework can support:

- **Customer Experience Monitoring:** Identify recurring negative customer experiences.
- **Complaint Analysis:** Understand major problem areas across customer feedback.
- **Customer Sentiment Tracking:** Classify feedback into positive, neutral and negative categories.
- **Service Improvement:** Help prioritise areas requiring operational attention.
- **Customer Feedback Intelligence:** Convert unstructured feedback into structured analytical insights.

## Repository Structure

```text
Customer-Modeling-Sentiment-Analytics/
│
├── customer_modeling_sentiment_analytics_demo.ipynb
│   └── Complete end-to-end Python implementation
│
├── amazon_customer_reviews_demo_20k.csv
│   └── Synthetic customer review dataset
│
├── Technical_Interview_Guide.pdf
│   └── Technical methodology and code documentation
│
├── requirements.txt
│   └── Project dependencies
│
└── README.md
    └── Project documentation
```

## How to Run the Project

**Prerequisites:** Python 3.9+ and Jupyter Notebook or Google Colab.

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Customer-Modeling-Sentiment-Analytics.git
```

2. Navigate to the project directory:

```bash
cd Customer-Modeling-Sentiment-Analytics
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Open the notebook:

```bash
jupyter notebook
```

5. Open `customer_modeling_sentiment_analytics_demo.ipynb`, ensure the CSV is in the same directory, and execute the cells sequentially.

## Dataset & Evaluation Disclaimer

This repository contains a synthetically generated Amazon-style dataset with 20,000 generated reviews and 100 additional duplicate records for data-cleaning demonstrations. It is not an official Amazon dataset or a collection of actual customer reviews.

The sentiment labels are derived from star ratings and are therefore proxy labels rather than manually annotated ground truth. Synthetic reference topic and sentiment columns are reserved for demonstration and validation, not predictive model features.

Model evaluation results from this dataset should be interpreted as demonstration results and not as evidence of real-world performance. They do not independently reproduce previously reported project metrics.

## Future Enhancements

- Implement aspect-based sentiment analysis to identify sentiment towards specific service dimensions.
- Experiment with advanced NLP architectures such as BERT.
- Integrate SHAP or LIME for model explainability.
- Develop an interactive customer sentiment analytics dashboard.
- Introduce temporal sentiment analysis to track changing customer experience trends.
- Validate model performance using authentic customer reviews and human-annotated sentiment labels.

---

**Project Focus:** Natural Language Processing | Customer Analytics | Machine Learning | Predictive Modeling | Business Intelligence

**Author:** YOUR NAME

**GitHub:** YOUR GITHUB PROFILE URL
