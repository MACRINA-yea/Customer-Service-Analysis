# Customer-Service-Analysis
NLP preprocessing, time series forecasting, and neural network classification on Amazon customer reviews 
# Customer Reviews Analysis

Summative lab analyzing Amazon customer reviews using NLP, time series 
forecasting, and neural network classification.

## Overview

This project explores a dataset of ~1,000 Amazon customer reviews across 
three techniques:

1. **NLP Preprocessing & Text Analysis** — cleaning review text (tokenization, 
   stopword removal, lemmatization), and analyzing word/bigram frequency to 
   understand common language patterns across reviews.

2. **Time Series Analysis & Forecasting** — examining review volume and 
   rating trends over time (2000–2014), testing for stationarity (ADF test), 
   and forecasting monthly review volume using an ARIMA model.

3. **Neural Network Classification** — building a TF-IDF + neural network 
   model to predict star ratings (1–5) from review text, including handling 
   class imbalance with class weighting.

## Dataset

`amazon_reviews_lab.csv` — Amazon product reviews with fields including 
review text, star rating, review summary, and timestamp.

## Key Findings

- Review volume grew substantially after ~2008, alongside the broader 
  growth of online reviewing.
- Early monthly rating averages (2000–2007) were highly volatile due to 
  small sample sizes, not genuine sentiment shifts.
- An ARIMA(1,1,1) model forecasted monthly review volume with an MAE of 
  ~9.7 reviews, though it struggled to capture sharp month-to-month spikes.
- The neural network classifier performed well on 5-star reviews (F1 = 0.72) 
  but struggled significantly with minority classes, especially 3-star 
  reviews (F1 = 0.00), largely due to class imbalance and limited training 
  examples for underrepresented ratings.

## Tools Used

Python, pandas, NLTK, scikit-learn, TensorFlow/Keras, statsmodels, 
matplotlib, seaborn
