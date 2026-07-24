# Assignment 4: Breast Cancer Classification using K-Nearest Neighbors (KNN)

## Objective
Build a K-Nearest Neighbors classification model to predict whether a breast tumor is **Malignant (M)** or **Benign (B)** using diagnostic measurements from the Breast Cancer Wisconsin Diagnostic dataset.

## Dataset Link
Kaggle dataset: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data

## Libraries Used
- pandas
- scikit-learn
- kagglehub (optional, for downloading the dataset)

## Methodology
1. Loaded the dataset using pandas.
2. Downloaded the Kaggle dataset with kagglehub when available, then loaded the CSV.
3. Displayed the first five records, identified numerical features, and inspected the target variable.
4. Checked dataset information, summary statistics, and missing values.
5. Removed unnecessary columns such as `id` and `Unnamed: 32` when present.
6. Encoded the target variable to numeric form when required.
7. Standardized feature values using `StandardScaler`.
8. Split the dataset into 80% training and 20% testing data.
9. Trained a KNN classifier with `k = 5`.
10. Evaluated the model using accuracy, precision, recall, F1-score, and a confusion matrix.

## Results
The KNN model typically performs well on this dataset after feature scaling, with strong accuracy and balanced precision/recall for the malignant class. The exact values may vary slightly depending on the dataset file used and the train-test split.

## Observations
- The model is usually highly accurate because the classes are fairly separable after preprocessing.
- Standardization is critical because KNN uses distance-based comparisons.
- A few incorrect predictions may still occur when samples lie near the decision boundary.

## Conclusion
The KNN classifier provides an effective baseline for breast cancer diagnosis prediction on the Wisconsin Diagnostic dataset. After cleaning the data, encoding the target, and standardizing the features, the model can distinguish malignant and benign tumors with strong performance. Feature scaling is especially important in KNN because distance calculations are sensitive to the magnitude of input variables; without scaling, variables with larger numeric ranges can dominate the neighbor search. One limitation of KNN is that it can become slower and less efficient on larger datasets because it stores the training data and computes distances for each prediction. Overall, KNN is simple, interpretable, and effective for this classification task.

## Files
- [Assignment-4.py](Assignment-4.py)
- [README.md](README.md)
# Assignment-4
