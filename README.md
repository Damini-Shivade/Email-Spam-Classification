# Email Spam Classification

## Overview
A machine learning project that classifies email messages as Spam or Not Spam using Natural Language Processing (NLP) and Logistic Regression.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Google Colab

## Workflow
1. Load and inspect the email dataset.
2. Handle missing values.
3. Encode categorical labels.
4. Convert text messages into numerical features using TF-IDF.
5. Split data into training and testing sets.
6. Train a Logistic Regression classifier.
7. Evaluate model performance.

## Model Performance

- Accuracy: 98.03%
- Spam Precision: 100%
- Spam Recall: 86%
- Spam F1-score: 92%

## Confusion Matrix

```text
[[958   0]
 [ 22 135]]
```

## Future Improvements
- Experiment with Multinomial Naive Bayes.
- Improve spam recall.
- Compare different classification algorithms.
- Test the model on new email messages.
