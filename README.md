## Live Application

Try the deployed Machine Failure Prediction app here:

[Open Machine Failure Prediction App](https://machine-failure-prediction-obaid.streamlit.app/)
# Machine Failure Prediction Using Decision Tree Classifier

## Project Overview
This project uses Machine Learning to predict machine failure based on machine operating conditions.

A Decision Tree Classifier is trained using the AI4I 2020 Predictive Maintenance Dataset.

The project also includes a Streamlit web application where users can enter machine parameters and receive a failure prediction.

## Dataset
Dataset: AI4I 2020 Predictive Maintenance Dataset

Source: UCI Machine Learning Repository

The dataset contains machine operating parameters such as:
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear
- Machine Failure

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Project Workflow
1. Data Loading
2. Data Exploration
3. Data Preprocessing
4. Feature Selection
5. Train-Test Split (80:20)
6. Decision Tree Model Training
7. Model Evaluation
8. Machine Failure Prediction
9. Streamlit Web Application

## Model Performance
- Algorithm: Decision Tree Classifier
- Test Accuracy: 93.65%
- Failure Recall: 85%

Note: The dataset is imbalanced, so accuracy alone does not describe the model's performance. Precision, recall and F1-score should also be considered.

## Web Application
The Streamlit application allows users to:
- Select machine type
- Enter air temperature
- Enter process temperature
- Enter rotational speed
- Enter torque
- Enter tool wear
- Predict machine failure

## How to Run the Project

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
python -m streamlit run dataset/app.py
```

## Project Objective
The objective is to understand how Machine Learning can be used for predictive maintenance by identifying potential machine failures from operating conditions.

## Author
Independent Machine Learning Project

![App Interface](app_interface.png)
![Failure Prediction](failure_prediction.png)
## Jupyter Notebook Analysis

The project also includes a Jupyter Notebook containing the complete machine learning workflow.

The notebook covers:
- Dataset loading and exploration
- Data preprocessing and feature encoding
- Training and testing data splitting
- Decision Tree Classifier training
- Model prediction and evaluation
- Confusion matrix visualization
- Feature importance analysis
- ROC-AUC evaluation and ROC curve

## Model Evaluation

- Model: Decision Tree Classifier
- Maximum Tree Depth: 6
- Training Data: 80%
- Testing Data: 20%
- Accuracy: 93.65%
- ROC-AUC Score: 0.8761

## Project Notebook

File: `Machine_Failure_Prediction.ipynb`
