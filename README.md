# Assignment 4: Breast Cancer Classification using K-Nearest Neighbors (KNN)

## Objective
Develop a K-Nearest Neighbors classification model that predicts whether a breast tumor is **Malignant (M)** or **Benign (B)** from diagnostic measurements in the Breast Cancer Wisconsin Diagnostic dataset.

## Dataset
- Kaggle dataset: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
- The dataset is not uploaded to this repository.
- The script downloads the dataset with `kagglehub` when available, otherwise it can use a local CSV or a built-in fallback for offline execution.

## Libraries Used
- `pandas` for data loading and inspection
- `scikit-learn` for preprocessing, model training, and evaluation
- `kagglehub` for downloading the Kaggle dataset automatically when available

## Project Workflow
```mermaid
flowchart TD
	A[Start] --> B[Load dataset]
	B --> C[Inspect data]
	C --> D[Clean and preprocess]
	D --> E[Split train/test]
	E --> F[Train KNN with k=5]
	F --> G[Predict test labels]
	G --> H[Evaluate model]
	H --> I[Write observations and conclusion]
```

## Task 1: Data Understanding
The first step is to load the dataset, display the first five rows, identify the numerical features, and determine the target variable. The script also prints dataset information and summary statistics so the structure of the data is easy to understand.

### What is checked
- First five records
- Numerical feature columns
- Target variable: `diagnosis`
- Dataset info and summary statistics

## Task 2: Data Preprocessing
The preprocessing stage prepares the data for distance-based learning.

```mermaid
flowchart LR
	A[Raw dataset] --> B[Remove unnecessary columns]
	B --> C[Encode target if needed]
	C --> D[Handle missing values]
	D --> E[Standardize features]
	E --> F[Train/test split 80/20]
```

### Preprocessing steps
1. Checked for missing values.
2. Removed unnecessary columns such as `id` and `Unnamed: 32` when present.
3. Encoded the target variable into numeric form when required.
4. Standardized the features using `StandardScaler`.
5. Split the data into 80% training and 20% testing sets.

## Task 3: Model Development
The model is a K-Nearest Neighbors classifier with `k = 5`.

```mermaid
flowchart TD
	A[Training data] --> B[Imputer]
	B --> C[StandardScaler]
	C --> D[KNeighborsClassifier k=5]
	D --> E[Trained model]
```

### Model details
- Algorithm: KNN classification
- Initial value of K: 5
- Prediction output: tumor class labels for the test dataset

## Task 4: Model Evaluation
The model is evaluated using standard classification metrics.

### Metrics reported
- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Result summary
The model typically performs well on this dataset after scaling, with strong accuracy and balanced precision/recall for the malignant class. Exact values may vary slightly depending on the dataset file used and the train-test split.

```mermaid
flowchart LR
	A[Predictions] --> B[Accuracy]
	A --> C[Precision]
	A --> D[Recall]
	A --> E[F1-Score]
	A --> F[Confusion Matrix]
```

### Observations
- The model is usually highly accurate because the classes are fairly separable after preprocessing.
- Standardization is critical because KNN uses distance-based comparisons.
- A few incorrect predictions may still occur when samples lie near the decision boundary.

## Task 5: Conclusion
The KNN classifier provides an effective baseline for breast cancer diagnosis prediction on the Wisconsin Diagnostic dataset. After cleaning the data, encoding the target, and standardizing the features, the model can distinguish malignant and benign tumors with strong performance. Feature scaling is especially important in KNN because distance calculations are sensitive to the magnitude of input variables; without scaling, variables with larger numeric ranges can dominate the neighbor search. One limitation of KNN is that it can become slower and less efficient on larger datasets because it stores the training data and computes distances for each prediction. Overall, KNN is simple, interpretable, and effective for this classification task.

## Deliverables
- [Assignment-4.py](Assignment-4.py)
- [README.md](README.md)

## Notes for Submission
- Keep the repository public.
- Do not upload the dataset unless its license explicitly allows redistribution.
- Include the Kaggle dataset link in the README, which is already provided above.
