Healthcare Claims and Utilization Analytics

Project Overview

Healthcare Claims and Utilization Analytics is an AI/ML-based project that analyzes synthetic healthcare data to identify patient utilization patterns, detect unusual claims, and forecast healthcare expenditure.

The project uses the Synthea synthetic healthcare dataset and applies data mining and machine learning techniques to generate meaningful insights from healthcare claims and patient records.

Objectives

Analyze healthcare service utilization patterns.

Segment patients based on healthcare utilization behaviour.

Identify potentially anomalous healthcare claims using anomaly detection.

Forecast monthly healthcare claims expenditure.

Develop an interactive dashboard to visualize analytical results.

Dataset

Source: Synthea Synthetic Patient Data

The project uses synthetic healthcare records, including:

Patients

Encounters

Claims

Claims Transactions

Conditions

Procedures

Download the required CSV files and place them inside data/raw/.

Note: The dataset is synthetic and does not represent actual patient records.

Project Modules

Module 1: Patient Clustering and Utilization Analysis

Data preprocessing and exploratory data analysis.

Patient-level feature engineering.

Patient segmentation using K-Means clustering.

Cluster visualization and interpretation.

Module 2: Claims Analysis and Anomaly Detection

Claims data preprocessing.

Claims expenditure and frequency analysis.

Feature engineering.

Anomaly detection using Isolation Forest.

Identification of potentially unusual claims.

Module 3: Predictive Analytics and Dashboard

Monthly claims aggregation.

Healthcare expenditure forecasting using regression models.

Model evaluation using MAE, RMSE and R².

Interactive dashboard development using Streamlit.

Technology Stack

Programming Language: Python

Data Analysis: Pandas, NumPy

Visualization: Matplotlib, Seaborn, Plotly

Machine Learning: Scikit-learn

Dashboard: Streamlit

Development: Jupyter Notebook, VS Code, GitHub