# Exoplanet Hunter 

## What is this?
A machine learning project that detects exoplanets from NASA's Kepler telescope data.
When a planet orbits a star it blocks a tiny bit of light creating a dip in brightness.
This model learns to detect that dip.

## Dataset
NASA Kepler Space Telescope data from Kaggle.
5087 stars for training, 570 for testing.
Each star has 3197 brightness (flux) readings over time.

## The Challenge
Massive class imbalance — only 37 out of 5087 training stars have planets.
Less than 1% of the data. This makes detection extremely difficult.

## What I tried
- Random Forest Classifier
- Logistic Regression  
- Support Vector Machine (SVM)
- SMOTE to handle class imbalance
- StandardScaler for feature scaling

## Results
Model achieves 99% accuracy on non-planet stars but struggles to detect
the rare planet stars due to extreme class imbalance.
This is a known challenge even in published research on this dataset.

## What I learned
- Exploratory Data Analysis (EDA)
- Feature scaling
- Handling class imbalance with SMOTE
- Multiple ML classification algorithms
- Why accuracy is a misleading metric on imbalanced datasets

## Libraries Used
pandas, numpy, scikit-learn, imbalanced-learn, matplotlib