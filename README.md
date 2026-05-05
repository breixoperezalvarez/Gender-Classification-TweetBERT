# Tweet Gender Classification using BERT

This project implements a text classification pipeline to predict the gender of a Twitter user based on their tweets using a pretrained transformer model.

The goal is to explore how modern NLP models can be applied to short, noisy, real-world text data such as tweets, and to build a complete training and evaluation workflow around it.

---

## Overview

- Built a full pipeline for tweet-based gender classification  
- Fine-tuned a pretrained BERT model on labeled tweet data  
- Implemented preprocessing, training, and evaluation steps  
- Analyzed model behavior and common prediction issues (e.g., class imbalance)  

---

## Features

- End-to-end text classification pipeline  
- Transformer-based model (BERT)  
- Data preprocessing and tokenization  
- Training and evaluation workflow  
- Performance analysis and debugging  

---

## Installation

Clone the repository and install dependencies:

git clone https://github.com/yourusername/Gender-Classification-TweetBERT.git

cd Gender-Classification-TweetBERT

pip install -r requirements.txt

---

## Train the model:
python train.py

## Evaluate the model:
python evaluate.py

## Predict on new data:
from model import predict

text = "I love playing football on weekends"

prediction = predict(text)

print(prediction)

---

## Approach

Approach

The model is based on a pretrained BERT architecture, which is fine-tuned for binary text classification.

Key steps:

- Text preprocessing and tokenization
- Conversion to model input format (input IDs, attention masks)
- Fine-tuning on labeled tweet data
- Evaluation using standard classification metrics

---

## Results

The model achieves reasonable performance on tweet classification and performance is affected by:

- Class imbalance

- Noisy and informal language in tweets

Further improvements could include:

- Better data balancing strategies

- Hyperparameter tuning

- Using domain-specific models

---

## Limitations

- Dataset size and quality limit performance

- Gender prediction from text is inherently noisy

- Potential bias in both data and pretrained models

---

## Tech Stack

Python, Pytorch/Transformers, Numpy/Pandas, Scikit-learn
