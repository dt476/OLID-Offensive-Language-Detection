# **Offensive Language Detection with BERT and Logistic Regression**

## **1\. Project Overview**

This project develops and evaluates machine learning models for **offensive language detection** using the Offensive Language Identification Dataset (OLID).

The task focuses on Subtask A, a binary classification problem that identifies whether a tweet is offensive (`OFF`) or not offensive (`NOT`).

Three models are implemented and compared:

* **Original Logistic Regression:** TF-IDF features with Logistic Regression.  
* **Balanced Logistic Regression:** TF-IDF features with class-weighted Logistic Regression to address class imbalance.  
* **BERT:** Fine-tuned `bert-base-uncased` for text classification.

The goal is to compare traditional machine learning and transformer-based approaches, with particular attention to identifying offensive content.

## **2\. Dataset**

The project uses the [Offensive Language Identification Dataset (OLID)](https://huggingface.co/datasets/christophsonntag/OLID).

* Original training set: 13,240 tweets  
* Original test set: 860 tweets  
* Classification task: Subtask A

| Label | Description |
| :---- | :---- |
| `OFF` | Offensive |
| `NOT` | Not Offensive |

### **Data Cleaning**

The original training data was cleaned by:

* Removing duplicate tweets.  
* Removing tweets with conflicting Subtask A labels.  
* Removing training tweets that also appeared in the test set.

The resulting cleaned training set contains 13,198 samples. The original test set of 860 samples was preserved for final evaluation.

The cleaned training data was split into training and validation sets using stratified sampling (80% / 20%).

## **3\. Exploratory Data Analysis**

Exploratory data analysis (EDA) was conducted to examine:

* Class distribution and label imbalance.  
* Tweet length distributions.  
* Frequent words in offensive and non-offensive tweets.  
* Differences in word usage between the two classes.

The training set contains approximately 66.75% `NOT` samples and 33.25% `OFF` samples, indicating moderate class imbalance.

## **4\. Methodology**

### **4.1 TF-IDF \+ Logistic Regression**

A TF-IDF representation with unigrams and bigrams was used to convert tweets into numerical features.

The vectorizer was configured with:

* Maximum features: 10,000  
* N-gram range: (1, 2\)  
* Minimum document frequency: 2  
* Maximum document frequency: 0.95  
* Sublinear term frequency scaling

Two Logistic Regression models were trained:

1. **Original Logistic Regression:** No class weighting.  
2. **Balanced Logistic Regression:** `class_weight="balanced"` to account for class imbalance.

### **4.2 BERT**

The pretrained `bert-base-uncased` model was fine-tuned for binary sequence classification.

Training configuration:

* Maximum sequence length: 128  
* Batch size: 16  
* Learning rate: 2e-5  
* Epochs: 3  
* Weight decay: 0.01  
* Optimizer: AdamW  
* Learning rate scheduler: Linear warmup scheduler

The model with the highest validation OFF F1 score was selected for final evaluation.

## **5\. Experimental Results**

All three models were evaluated on the same held-out test set of 860 samples.

### **Model Comparison**

| Metric | Original LR | Balanced LR | BERT |
| :---- | :---- | :---- | :---- |
| Accuracy | 78.95% | 76.28% | **83.72%** |
| OFF Precision | **78.10%** | 56.98% | 68.80% |
| OFF Recall | 34.17% | 61.25% | **76.25%** |
| OFF F1 | 47.54% | 59.04% | **72.33%** |
| Macro F1 | 67.19% | 71.17% | **80.40%** |
| Weighted F1 | 75.87% | 76.53% | **83.96%** |

### **Key Findings**

* BERT achieved the highest accuracy, OFF recall, OFF F1, macro F1, and weighted F1.  
* Original Logistic Regression achieved the highest OFF precision but had substantially lower recall.  
* Class weighting improved the OFF recall and F1 score of Logistic Regression.  
* BERT achieved a 13.29 percentage-point improvement in OFF F1 over Balanced Logistic Regression.

## **6\. Error Analysis**

A sample-based qualitative error analysis was conducted on 16 misclassified test examples.

Four recurring error categories were identified:

* **Political Context:** Difficulty interpreting political references and context-dependent language.  
* **Profanity / Lexical Bias:** Over-reliance on profanity or negative words.  
* **Implicit / Targeted Offense:** Difficulty identifying indirect insults or targeted attacks without explicit offensive vocabulary.  
* **Context / Annotation Ambiguity:** Ambiguity in interpreting tweets and subjective annotation boundaries.

These observations suggest that offensive language detection requires contextual understanding beyond individual keywords.

## **7\. Inference Demo**

The trained models can be used to classify new tweets as offensive (`OFF`) or not offensive (`NOT`).

### **BERT**

```
predict_offensive(
    "You are an idiot and nobody likes you."
)
```

### **Logistic Regression**

```
predict_offensive_lr(
    "You are an idiot and nobody likes you.",
    loaded_lr
)
```

The prediction functions return:

* Predicted label (`OFF` or `NOT`)  
* Estimated probability for each class

Note: These probability estimates are model outputs and have not been independently calibrated.

## **8\. Limitations**

* The dataset is relatively small and consists of tweets from a particular social and temporal context.  
* Offensive language can be subjective and context-dependent.  
* The models may struggle with implicit insults, sarcasm, political references, and ambiguous expressions.  
* The probability estimates have not been independently calibrated.  
* The qualitative error analysis covers a sample of misclassified examples rather than all errors.

## **9\. Project Structure**

```
OLID-Offensive-Language-Detection/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 01_data_collection_cleaning_eda.ipynb
│   ├── 02_bert_tokenization_training.ipynb
│   └── 03_tfidf_logistic_regression.ipynb
│
└── results/
    ├── eda_class_distribution.png
    ├── eda_text_length_distribution.png
    ├── eda_text_length_boxplot.png
    ├── eda_word_frequency.png
    ├── test_metrics.csv
    ├── confusion_matrix.png
    ├── training_history.csv
    ├── training_loss.png
    ├── model_comparison.csv
    └── model_comparison.png
```

Trained model files and raw dataset CSV files are excluded from the public repository.

## **10\. Reproducibility**

### **Environment**

This project was developed using:

* Python  
* Google Colab  
* Google Drive  
* GPU acceleration for BERT fine-tuning

### **Install Dependencies**

Install the required packages:

```
pip install -r requirements.txt
```

### **Dataset Preparation**

The original OLID dataset can be downloaded automatically using Hugging Face Datasets.

Run `01_data_collection_cleaning_eda.ipynb` to:

1. Download the original dataset.  
2. Clean the training data.  
3. Perform exploratory data analysis.  
4. Generate the cleaned training and original test CSV files.

### **Model Training and Evaluation**

Run the notebooks in the following order:

1. `01_data_collection_cleaning_eda.ipynb` — Dataset collection, cleaning, and EDA.  
2. `02_bert_tokenization_training.ipynb` — BERT tokenization, fine-tuning, validation, and test evaluation.  
3. `03_tfidf_logistic_regression.ipynb` — TF-IDF feature extraction, Logistic Regression training, and model comparison.

### **Google Colab Setup**

The notebooks currently use Google Drive for storing datasets, trained models, and experimental results.

To run the notebooks in Google Colab:

1. Upload or copy the project folder to your Google Drive.  
2. Make sure the project folder is named `OLID Project`, or update the `project_dir` variable in the notebooks to match your folder location.  
3. Open the notebooks in Google Colab.  
4. Mount Google Drive when prompted.  
5. Run the notebooks in the order listed above.

A GPU runtime is recommended for BERT fine-tuning.

### **Reproducibility Notes**

* The training and validation split uses stratified sampling with `random_state=42`.  
* The test set is kept separate from model training and validation.  
* The same training, validation, and test splits are used for the BERT and Logistic Regression experiments.  
* The best BERT checkpoint is selected based on validation OFF F1.

&nbsp;

&nbsp;