# Offensive Language Detection on OLID

## 1. Project Overview

This project develops and evaluates machine learning models for **offensive language detection** using the Offensive Language Identification Dataset (OLID).

The task is formulated as a binary text classification problem (Subtask A), where each tweet is classified into one of two categories:

- **OFF (Offensive):** The tweet contains offensive language.
- **NOT (Not Offensive):** The tweet does not contain offensive language.

The project explores two approaches to offensive language detection:

1. **Traditional Machine Learning:** TF-IDF feature extraction combined with Logistic Regression.
2. **Transformer-based Deep Learning:** Fine-tuning the pretrained BERT model (`bert-base-uncased`) for binary text classification.

To investigate the impact of class imbalance, both standard Logistic Regression and class-weighted Logistic Regression are evaluated.

The main objectives are to:

- Perform data cleaning and exploratory data analysis (EDA).
- Implement and evaluate traditional machine learning and transformer-based approaches.
- Investigate the impact of class weighting on minority-class classification performance.
- Conduct qualitative error analysis to understand model limitations.
- Compare model performance using Precision, Recall, F1-score, and Accuracy.

## 2. Dataset

### 2.1 Dataset Description

This project uses the **Offensive Language Identification Dataset (OLID)**, available through Hugging Face:

- Dataset: [OLID – Offensive Language Identification Dataset](https://huggingface.co/datasets/christophsonntag/OLID)
- Task: Subtask A – Offensive Language Detection
- Input: English tweets
- Target: Binary classification (`OFF` or `NOT`)

The original dataset contains:

| Split | Number of Samples |
|---|---:|
| Training | 13,240 |
| Test | 860 |
| **Total** | **14,100** |

### 2.2 Data Cleaning

Several preprocessing steps were performed to improve data quality and avoid potential data leakage:

- Removed tweets associated with conflicting Subtask A labels.
- Removed duplicate tweets from the training data.
- Removed tweets appearing in both the training and test sets from the training data.
- Preserved the original test set for final model evaluation.

After cleaning, the training dataset contains **13,198 tweets**, while the original test set retains all **860 tweets**.

### 2.3 Class Distribution

The cleaned training dataset has a moderately imbalanced class distribution:

| Label | Number of Samples | Percentage |
|---|---:|---:|
| NOT | 8,809 | 66.75% |
| OFF | 4,389 | 33.25% |
| **Total** | **13,198** | **100%** |

Since offensive tweets represent approximately one-third of the training data, Accuracy alone may not adequately reflect model performance. Therefore, particular attention is given to the Precision, Recall, and F1-score of the OFF class.

### 2.4 Data Splitting

The cleaned training dataset was divided into training and validation sets using stratified sampling:

| Split | Number of Samples |
|---|---:|
| Training | 10,558 |
| Validation | 2,640 |
| Test | 860 |

The training and validation sets were split using an 80:20 ratio with `random_state=42`.

The test set was kept independent throughout model development and was used only for final evaluation.
