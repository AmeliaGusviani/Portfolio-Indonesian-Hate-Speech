# Portfolio: Indonesian Hate Speech Detection System

Text Processing · Natural Language Processing · Machine Learning · Web Application

## 1. Project Overview

A web-based system developed to detect and classify hate speech in Indonesian text using Natural Language Processing (NLP) and Machine Learning. The system applies a two-stage classification approach to identify hate speech and determine its specific categories.

## 2. Problem

The increasing use of social media has made it easier for harmful expressions to spread through online text. Identifying hate speech requires distinguishing harmful and non-harmful content while recognizing different targets, such as race, religion, gender, physical characteristics, groups, and individuals. This project aims to assist in automatically identifying and categorizing Indonesian hate speech.

## 3. Solution & Implementation

- Applied text preprocessing to prepare Indonesian text for classification.
- Used TF-IDF to transform text into numerical feature representations.
- Implemented a Binary Linear SVM model to classify text into Hate Speech and Non-Hate Speech.
- Applied multi-label classification to identify six hate speech categories: Race, Religion, Gender, Physical, Group, and Individual.
- Integrated the classification models into an interactive web-based application.

## 4. Technologies Used

- Python
- Natural Language Processing (NLP)
- TF-IDF
- Linear Support Vector Classification (LinearSVC)
- Multi-label Classification
- Flask / FastAPI

## 5. Results

The system implements a two-stage classification approach, first identifying text as Hate Speech or Non-Hate Speech, followed by classifying detected hate speech into six categories.
