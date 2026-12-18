# Employee Promotion Eligibility Predictor

### An Explainable Machine Learning System for Employee Promotion Eligibility Classification

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?logo=streamlit&logoColor=white)
![Model](https://img.shields.io/badge/Algorithm-Decision%20Tree-green)
![Status](https://img.shields.io/badge/Deployment-Live-success)
![Project](https://img.shields.io/badge/Project-Academic-purple)

**Machine Learning Fundamentals | Case Study No. 85 | Module V – Supervised Learning: Classification | CO3**

---

## Live Project and Source Code

| Resource | Link |
|---|---|
| **Live Streamlit Application** | [Launch Employee Promotion Predictor](https://employee-promotion-predictor-fec3onhqrysdecjvgkzjwc.streamlit.app/) |
| **GitHub Repository** | [View Source Code](https://github.com/krashmeet033-sys/Employee-Promotion-Predictor) |

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Project Information](#2-project-information)
3. [Problem Definition](#3-problem-definition)
4. [Project Objectives](#4-project-objectives)
5. [System Capabilities](#5-system-capabilities)
6. [Technology Stack](#6-technology-stack)
7. [Dataset and Feature Engineering](#7-dataset-and-feature-engineering)
8. [Machine Learning Methodology](#8-machine-learning-methodology)
9. [Model Architecture and Configuration](#9-model-architecture-and-configuration)
10. [Model Evaluation and Performance](#10-model-evaluation-and-performance)
11. [Explainable AI and Decision Path](#11-explainable-ai-and-decision-path)
12. [Application Architecture and Workflow](#12-application-architecture-and-workflow)
13. [Application Screenshots and Visual Results](#13-application-screenshots-and-visual-results)
14. [Model Persistence and Inference](#14-model-persistence-and-inference)
15. [Repository Structure](#15-repository-structure)
16. [Installation and Local Execution](#16-installation-and-local-execution)
17. [Cloud Deployment](#17-cloud-deployment)
18. [Responsible AI, Fairness and Human Oversight](#18-responsible-ai-fairness-and-human-oversight)
19. [Limitations and Technical Considerations](#19-limitations-and-technical-considerations)
20. [Future Enhancements](#20-future-enhancements)
21. [Conclusion](#21-conclusion)
22. [Author and Academic Information](#22-author-and-academic-information)

---

## 1. Executive Summary

The **Employee Promotion Eligibility Predictor** is an end-to-end Machine Learning project designed to demonstrate how employee-related attributes can be processed and analysed to predict promotion eligibility through Supervised Learning.

The system implements a **Decision Tree Classifier** to perform binary classification, generating one of two possible outcomes:

- **Eligible (Yes)**
- **Not Eligible (No)**

The project uses a synthetic dataset consisting of 500 employee records. It considers five input attributes: performance rating, training score, tenure, targets met percentage, and department.

The development workflow includes exploratory data analysis, categorical feature encoding, preprocessing with `ColumnTransformer`, model integration through a Scikit-learn `Pipeline`, model training, and performance evaluation.

A key technical component is the implementation of Scikit-learn's `decision_path()` method. It identifies the tree nodes traversed for an individual prediction and enables the application to present the corresponding decision conditions in readable language.

The trained pipeline is integrated into an interactive **Streamlit web application** and deployed through Streamlit Community Cloud.

The project also addresses responsible AI considerations by highlighting the limitations of synthetic data, the importance of fairness evaluation, and the need for human oversight in consequential employment decisions.

### Project at a Glance

| Attribute | Implementation |
|---|---|
| Learning Paradigm | Supervised Learning |
| Machine Learning Task | Binary Classification |
| Dataset Size | 500 records |
| Input Features | 5 |
| Target Variable | Eligible |
| Classification Algorithm | Decision Tree |
| Preprocessing | ColumnTransformer and OneHotEncoder |
| Model Workflow | Scikit-learn Pipeline |
| Explainability | Decision Tree Decision Path |
| Evaluation | Accuracy and Confusion Matrix |
| Application Framework | Streamlit |
| Model Persistence | Joblib |
| Deployment | Streamlit Community Cloud |

---

## 2. Project Information

| Academic Details | Information |
|---|---|
| Project Title | Employee Promotion Eligibility Predictor with Decision Path |
| Case Study Number | 85 |
| Student Name | Rashmeet Kaur Nanade |
| Roll Number | 150096725165 |
| Programme | B.Tech Computer Science Engineering |
| University | ITM Skills University |
| Subject | Machine Learning Fundamentals |
| Module | V – Supervised Learning: Classification |
| Course Outcome | CO3 |
| Project Category | Machine Learning Application |
| Primary Algorithm | Decision Tree Classifier |

---

## 3. Problem Definition

Employee promotion decisions involve considering multiple aspects of an individual's professional performance, including performance ratings, training outcomes, work experience, and achievement of assigned targets.

Evaluating these attributes manually can involve several factors and may require a structured approach to analysing employee information.

This project explores the application of Machine Learning to this classification problem by developing a system that learns patterns from labelled employee records and predicts promotion eligibility.

However, a prediction alone does not provide sufficient insight into how the result was generated.

Therefore, the project incorporates a decision-path explanation that identifies the conditions followed by the Decision Tree when classifying an employee.

**Core problem:** How can a Supervised Machine Learning model classify employee promotion eligibility while making its individual prediction process understandable?

---

## 4. Project Objectives

The project has the following technical and academic objectives:

1. Understand and implement Supervised Machine Learning.
2. Develop a binary classification model for employee promotion eligibility.
3. Generate and analyse a structured synthetic employee dataset.
4. Perform data inspection and exploratory data analysis.
5. Handle numerical and categorical features through appropriate preprocessing.
6. Implement a Decision Tree Classifier using Scikit-learn.
7. Integrate preprocessing and classification into a reusable Pipeline.
8. Evaluate the model using test accuracy and a confusion matrix.
9. Implement `decision_path()` for individual prediction explanations.
10. Build an interactive application using Streamlit.
11. Save and reuse the trained Machine Learning pipeline.
12. Demonstrate responsible AI principles, transparency, and human oversight.

---

## 5. System Capabilities

The application combines predictive functionality with an explanation interface.

| Capability | Technical Description |
|---|---|
| Employee Input | Accepts employee-related attributes through interactive controls. |
| Department Selection | Uses a dropdown to select one of five departments. |
| Numerical Input | Accepts rating, training score, tenure, and targets met percentage. |
| Classification | Predicts the employee's eligibility category. |
| Individual Explanation | Extracts the decision path followed by the Decision Tree. |
| Readable Conditions | Presents tree conditions in understandable sentences. |
| Model Reusability | Loads the previously trained model pipeline. |
| Responsible AI Notice | Communicates limitations and the importance of human review. |
| Cloud Accessibility | Provides access through a deployed Streamlit application. |

---

## 6. Technology Stack

The project uses Python and its data science ecosystem to implement the complete Machine Learning workflow.

| Technology / Library | Role in the Project |
|---|---|
| Python | Core programming language |
| Pandas | Dataset loading, inspection, and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, model training, classification, and evaluation |
| OneHotEncoder | Encoding categorical department information |
| ColumnTransformer | Applying different transformations to feature groups |
| Pipeline | Combining preprocessing and classification |
| Matplotlib | Data and model visualisation |
| Seaborn | Statistical visualisation |
| Streamlit | Interactive web application |
| Joblib | Model serialization and loading |
| Jupyter Notebook | Experimentation and model development |
| Visual Studio Code | Development environment |
| Git and GitHub | Version control and source-code hosting |
| Streamlit Community Cloud | Application deployment |

---

## 7. Dataset and Feature Engineering

### 7.1 Dataset Overview

The project uses a synthetic dataset containing **500 employee records and 6 columns**.

Each record represents an employee with selected performance and experience-related attributes and a corresponding promotion eligibility label.

The dataset is intended for academic experimentation and does not contain actual employee information.

### 7.2 Feature Description

| Feature | Description | Data Type | Role |
|---|---|---|---|
| Rating | Employee performance rating | Numerical | Input |
| Training_Score | Employee training score | Numerical | Input |
| Tenure | Employee's years of experience | Numerical | Input |
| Targets_Met_Percent | Percentage of assigned targets achieved | Numerical | Input |
| Department | Employee's organisational department | Categorical | Input |
| Eligible | Promotion eligibility label | Categorical | Target |

### 7.3 Department Categories

The categorical Department feature contains five values:

- Sales
- Marketing
- HR
- IT
- Finance

### 7.4 Target Variable

The target variable is `Eligible`.

It represents the two classification outcomes:

| Class | Meaning |
|---|---|
| Yes | Labelled as eligible for promotion |
| No | Labelled as not eligible for promotion |

### 7.5 Class Distribution

The dataset contains the following distribution:

| Eligibility Class | Number of Records | Percentage |
|---|---:|---:|
| Not Eligible (No) | 359 | 71.8% |
| Eligible (Yes) | 141 | 28.2% |
| **Total** | **500** | **100%** |

The dataset has an imbalanced target distribution, with more Not Eligible records than Eligible records.

This is an important consideration when interpreting model performance. Accuracy alone does not fully describe how effectively the classifier identifies both classes.

### 7.6 Data Inspection and Preparation

The dataset preparation process includes:

- Loading the CSV dataset using Pandas.
- Checking dataset dimensions and column names.
- Inspecting feature data types.
- Checking for missing values.
- Checking duplicate records.
- Analysing the target distribution.
- Separating independent variables and the target variable.
- Preparing categorical features for model training.

### 7.7 Categorical Feature Encoding

Machine Learning algorithms require numerical representations of input features.

The `Department` column contains categorical text values. Therefore, `OneHotEncoder` is used to transform department categories into numerical indicator features.

The encoder is configured with:

`handle_unknown="ignore"`

This allows the preprocessing workflow to handle previously unseen categories without failing during transformation.

### 7.8 ColumnTransformer

`ColumnTransformer` applies different preprocessing operations to different groups of features.

The project uses:

- Numerical features: passed through without additional transformation.
- Categorical feature: transformed using `OneHotEncoder`.

This creates a consistent preprocessing workflow for training and prediction.

---

## 8. Machine Learning Methodology

### 8.1 Learning Paradigm: Supervised Learning

Supervised Learning is a Machine Learning approach in which a model learns from labelled examples.

In this project, employee attributes are the input variables, while `Eligible` is the known target label.

The model learns relationships between the employee attributes and their associated eligibility labels.

### 8.2 Classification Type: Binary Classification

Binary classification predicts one of two possible classes.

The model produces:

- Yes – Eligible
- No – Not Eligible

### 8.3 Train-Test Split

The dataset is divided into training and testing subsets using Scikit-learn's `train_test_split()`.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training Set | 80% | 400 |
| Testing Set | 20% | 100 |
| **Total** | **100%** | **500** |

The split uses:

- `test_size=0.20`
- `random_state=42`
- `stratify=y`

**Why stratification?**

Stratification helps preserve the original target-class proportions across the training and testing subsets.

### 8.4 Decision Tree Classifier

A Decision Tree is a Supervised Machine Learning algorithm that can be used for classification and regression.

It works by repeatedly splitting data according to feature-based conditions.

Its structure consists of:

- Root node: the starting point of the tree.
- Decision nodes: conditions used to divide the data.
- Branches: outcomes of individual conditions.
- Leaf nodes: final predicted classes.

The Decision Tree was selected because its branching structure can be inspected and its individual prediction paths can be explained.

### 8.5 Gini Impurity

The classifier uses the Gini criterion to evaluate the quality of potential splits.

Gini impurity measures how mixed the classes are within a node.

A lower Gini impurity indicates a more homogeneous node.

For a classification node, it can be expressed as:

\[
Gini = 1 - \sum_{i=1}^{n} p_i^2
\]

Where:

- \(p_i\) represents the proportion of observations belonging to class \(i\).
- \(n\) represents the number of classes.

### 8.6 Pipeline-Based Modelling

The project uses Scikit-learn's `Pipeline` to combine preprocessing and model training into a single workflow.

The pipeline contains:

1. A preprocessing stage using `ColumnTransformer`.
2. A classification stage using `DecisionTreeClassifier`.

This approach ensures that the same preprocessing logic is applied consistently when the model is trained and when new employee records are evaluated.

---

## 9. Model Architecture and Configuration

### 9.1 Classifier Configuration

The Decision Tree Classifier uses the following hyperparameters:

| Parameter | Configuration | Purpose |
|---|---|---|
| `criterion` | `gini` | Measures split quality using Gini impurity |
| `max_depth` | `4` | Limits the maximum tree depth |
| `min_samples_split` | `10` | Minimum samples required to split a node |
| `min_samples_leaf` | `5` | Minimum samples required in a leaf node |
| `random_state` | `42` | Provides reproducibility |

### 9.2 Model Workflow

The overall training and prediction workflow can be represented as:

```text
              Synthetic Employee Dataset
                         |
                         v
                 Data Inspection
                         |
                         v
              Exploratory Data Analysis
                         |
                         v
                Feature / Target Split
                         |
                         v
                   Train-Test Split
                         |
                         v
                ColumnTransformer
                  /            \
                 /              \
        Numerical Features   Department
              |                  |
           Passthrough       OneHotEncoder
                 \              /
                  \            /
                   v          v
                 Preprocessed Data
                         |
                         v
                Decision Tree Classifier
                         |
                         v
                   Model Training
                         |
                         v
                  Model Evaluation
                         |
                         v
               Save Pipeline with Joblib
                         |
                         v
                 Streamlit Application
                         |
                         v
                 Employee Prediction
                         |
                         v
                Decision Path Explanation
```

### 9.3 Training and Inference

The model uses the following Scikit-learn methods:

| Method | Function |
|---|---|
| `fit()` | Trains the Machine Learning pipeline |
| `predict()` | Generates classification predictions |
| `decision_path()` | Identifies the tree nodes followed by an input |
| `transform()` | Applies the configured preprocessing |
| `predict_proba()` | Provides class probability estimates when used by the classifier |

The application uses the trained pipeline to process new employee inputs consistently with the model's training configuration.

---

## 10. Model Evaluation and Performance

Model evaluation is necessary to understand how well a classifier performs on data that was not used during training.

The trained model was evaluated using the 100-record testing subset.

### 10.1 Test Accuracy

<details>
<summary>Model accuracy result</summary>

**Test Accuracy: 80%**

</details>

Accuracy represents the proportion of correctly classified records out of the total number of test records.

\[
Accuracy = \frac{Correct\ Predictions}{Total\ Predictions}
\]

For this model:

\[
Accuracy = \frac{68+12}{100} = 0.80
\]

Therefore, the test accuracy is **80%**.

### 10.2 Confusion Matrix

The confusion matrix compares the actual class labels with the model's predicted labels.

The class order is `No`, followed by `Yes`.

```text
[[68  4]
 [16 12]]
```

| Actual Class | Predicted Not Eligible | Predicted Eligible |
|---|---:|---:|
| Not Eligible | 68 | 4 |
| Eligible | 16 | 12 |

### 10.3 Confusion Matrix Interpretation

| Metric | Result | Interpretation |
|---|---:|---|
| True Negatives (TN) | 68 | Not Eligible correctly predicted as Not Eligible |
| False Positives (FP) | 4 | Not Eligible incorrectly predicted as Eligible |
| False Negatives (FN) | 16 | Eligible incorrectly predicted as Not Eligible |
| True Positives (TP) | 12 | Eligible correctly predicted as Eligible |

### 10.4 Additional Classification Metrics

Using the confusion matrix, the following metrics can be calculated for the Eligible class:

| Metric | Approximate Result |
|---|---:|
| Precision | 75.00% |
| Recall | 42.86% |
| F1-Score | 54.55% |

**Precision** measures how many employees predicted as Eligible were actually labelled Eligible.

**Recall** measures how many actual Eligible employees were correctly identified.

**F1-score** is the harmonic mean of precision and recall.

### 10.5 Performance Interpretation

Although the model achieved 80% test accuracy, its recall for the Eligible class is approximately 42.86%.

This indicates that the model correctly identified 12 of the 28 Eligible records in the test set, while 16 were classified as Not Eligible.

This distinction is important because a model can achieve reasonable overall accuracy while still missing a substantial proportion of a particular class.

Therefore, the evaluation should consider the confusion matrix and class-wise metrics alongside accuracy.

**Evaluation note:** These results describe performance on the synthetic test dataset. They do not establish the model's suitability or predictive reliability in real employment environments.

---

## 11. Explainable AI and Decision Path

### 11.1 Why Explainability Matters

A Machine Learning model should not only generate predictions; users should also be able to understand the basis of those predictions when possible.

This is particularly important in applications involving decisions that may affect people.

The project addresses this requirement through the Decision Tree's interpretable branching structure and Scikit-learn's `decision_path()` method.

### 11.2 Implementation of `decision_path()`

The `decision_path()` method identifies the nodes visited by a particular input while traversing the trained Decision Tree.

The application uses this information to determine which conditions were evaluated for an individual employee.

The relevant conditions are then converted into readable explanations.

### 11.3 Explanation Workflow

```text
Employee Input
      |
      v
Pipeline Preprocessing
      |
      v
Decision Tree Prediction
      |
      v
Extract Decision Path
      |
      v
Identify Visited Tree Nodes
      |
      v
Retrieve Feature Conditions
      |
      v
Convert Conditions into Readable Text
      |
      v
Display Prediction Explanation
```

### 11.4 Example of Explanation Conditions

Depending on the trained tree and the employee's input, the explanation may include conditions relating to:

- Employee performance rating.
- Training score.
- Years of experience.
- Percentage of targets achieved.

The actual thresholds and conditions are determined by the trained model. They are not manually assumed.

### 11.5 Explainability Benefits

- Provides insight into individual classification decisions.
- Makes the Decision Tree's reasoning path easier to inspect.
- Helps users understand which conditions were evaluated.
- Demonstrates practical model interpretability.
- Improves transparency compared with displaying only a predicted class.

**Important distinction:** A decision path explains the conditions used by the trained model. It does not prove that those conditions are fair, unbiased, or appropriate for real promotion decisions.

---

## 12. Application Architecture and Workflow

### 12.1 Streamlit Application

The project includes an interactive web interface developed using Streamlit.

Users can enter employee attributes, generate a prediction, and inspect the decision path through the application.

### 12.2 Application Input Fields

| Input | Interface Component | Description |
|---|---|---|
| Department | `st.selectbox()` | Selects the employee's department |
| Rating | `st.slider()` | Accepts performance rating |
| Training Score | `st.slider()` | Accepts training score |
| Tenure | `st.slider()` | Accepts years of experience |
| Targets Met Percentage | `st.slider()` | Accepts target achievement percentage |

### 12.3 Application Execution Flow

1. The user opens the deployed application.
2. The user enters the employee's information.
3. Streamlit collects the selected input values.
4. The saved Machine Learning pipeline processes the input.
5. The Decision Tree generates an eligibility prediction.
6. The application extracts the individual decision path.
7. The relevant conditions are displayed in readable language.
8. The user can review the Fairness and Human Review information.

### 12.4 Main Streamlit Components

| Component | Responsibility |
|---|---|
| `st.title()` | Displays the application title |
| `st.selectbox()` | Provides department selection |
| `st.slider()` | Collects numerical inputs |
| `st.button()` | Initiates prediction |
| `st.expander()` | Displays the decision-path explanation |
| `st.write()` | Displays application information |
| `st.success()` / `st.warning()` | Presents prediction feedback where implemented |

The application separates model development from user interaction: the trained model is saved independently and loaded by the Streamlit interface.

---

## 13. Application Screenshots and Visual Results

This section presents the actual application interface and the key outputs generated during project development.

### 13.1 Application Overview

The main interface introduces the Employee Promotion Eligibility Predictor and provides access to the employee input and prediction workflow.

![Application Overview](https://github.com/user-attachments/assets/3c14428f-323a-4ce5-822e-3275c6a66d46)

### 13.2 Department Selection

The department selection interface allows users to choose from the available employee department categories.

![Department Selection](https://github.com/user-attachments/assets/d2d470ca-b4fe-4a03-b081-08bab8d49cb4)

### 13.3 Eligible Prediction

This example demonstrates an employee input for which the trained classifier returns an Eligible prediction.

![Eligible Prediction](https://github.com/user-attachments/assets/7e829ab2-8e3b-400a-90cb-695ac394e0b1)

### 13.4 Eligible Employee Decision Path

The decision-path explanation displays the conditions followed by the Decision Tree for the Eligible prediction.

![Eligible Decision Path](https://github.com/user-attachments/assets/687a7656-17f5-4e3a-adfb-881e3c7324bf)

### 13.5 Not Eligible Prediction

This example demonstrates an employee input for which the classifier returns a Not Eligible prediction.

![Not Eligible Prediction](https://github.com/user-attachments/assets/dda00f0d-d9de-40c4-8d79-754c3486f7b7)

### 13.6 Not Eligible Employee Decision Path

This screenshot presents the decision conditions followed by the Decision Tree for the Not Eligible prediction.

![Not Eligible Decision Path](https://github.com/user-attachments/assets/b96f14e4-f049-4005-ab1b-8ca82b6e508c)

### 13.7 Fairness and Human Review

This section highlights the importance of responsible Machine Learning, model limitations, and human involvement in consequential employment decisions.

![Fairness and Human Review](https://github.com/user-attachments/assets/820f3a1a-a18e-4544-9f0e-e62de8a6553c)

### 13.8 Dataset Verification

The dataset verification output demonstrates the inspection of the employee dataset, including its dimensions, columns, and sample records.

![Dataset Verification](https://github.com/user-attachments/assets/175f2624-00d1-4857-8255-5ac42e9a56bc)

### 13.9 Employee Eligibility Distribution

This visualisation represents the distribution of the Eligible and Not Eligible target classes within the synthetic dataset.

![Eligibility Distribution](https://github.com/user-attachments/assets/7d365d78-28b8-44d3-8b55-c1984c4bbdfb)

### 13.10 Confusion Matrix

The confusion matrix visualisation presents the classifier's correct and incorrect predictions on the testing dataset.

![Confusion Matrix](https://github.com/user-attachments/assets/93eea915-e520-4fe0-904e-af63d557ebbe)

### 13.11 Decision Tree Visualisation

The trained Decision Tree structure illustrates the feature-based conditions and branches used to classify employee records.

![Decision Tree Visualisation](https://github.com/user-attachments/assets/75811779-0291-4e5c-942a-d041cb9c927e)

### 13.12 Feature Importance

This visualisation presents the feature importance values calculated by the trained Decision Tree, showing the relative contribution of transformed input features to the model's splits.

![Feature Importance](https://github.com/user-attachments/assets/5401ba09-589e-4187-bf4a-3f4239c29a96)

---

## 14. Model Persistence and Inference

### 14.1 Model Serialization

After model training, the complete preprocessing and classification pipeline is saved using Joblib.

The saved model is located at:

```text
model/employee_promotion_model.pkl
```

### 14.2 Why Save the Complete Pipeline?

Saving the complete pipeline preserves both preprocessing and classification operations.

This means the application does not need to recreate the preprocessing configuration separately every time a prediction is generated.

### 14.3 Application Inference

The deployed Streamlit application loads the saved pipeline and uses it to process new employee inputs.

The general inference process is:

```text
User Input
    |
    v
Load Saved Pipeline
    |
    v
Apply Preprocessing
    |
    v
Generate Prediction
    |
    v
Extract Decision Path
    |
    v
Display Result and Explanation
```

This separation between model development and application inference makes the project easier to maintain and demonstrate.

---

## 15. Repository Structure

The repository follows a modular directory structure that separates the application, dataset, trained model, notebook, and supporting screenshots.

```text
Employee_Promotion_Predictor/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── employees.csv
│
├── model/
│   └── employee_promotion_model.pkl
│
├── notebook/
│   └── Employee_Promotion_Prediction.ipynb
│
└── screenshots/
    ├── 01-application-overview.png
    ├── 02-department-selection.png
    ├── 03-eligible-prediction.png
    ├── 04-eligible-decision-path.png
    ├── 05-not-eligible-prediction.png
    ├── 06-not-eligible-decision-path.png
    ├── 07-fairness-and-human-review.png
    ├── 08-dataset-verification.png
    ├── 09-eligibility-distribution.png
    ├── 10-confusion-matrix.png
    ├── 11-decision-tree.png
    └── 12-feature-importance.png
```

**Directory responsibilities:**

| Directory / File | Responsibility |
|---|---|
| `app.py` | Streamlit application and prediction interface |
| `requirements.txt` | Python package dependencies |
| `README.md` | Project documentation |
| `.gitignore` | Files and directories excluded from Git tracking |
| `dataset/` | Synthetic employee dataset |
| `model/` | Saved Machine Learning pipeline |
| `notebook/` | Model development and experimentation |
| `screenshots/` | Application and model output evidence |

---

## 16. Installation and Local Execution

The project can be executed locally using Python and the dependencies listed in the repository.

### 16.1 Prerequisites

- Python 3.9 or later.
- pip package installer.
- Git.
- Visual Studio Code or another Python development environment.

### 16.2 Clone the Repository

```bash
git clone https://github.com/krashmeet033-sys/Employee-Promotion-Predictor.git
```

### 16.3 Navigate to the Project Directory

```bash
cd Employee-Promotion-Predictor
```

### 16.4 Create a Virtual Environment

```bash
python3 -m venv myenv
```

### 16.5 Activate the Environment

**macOS / Linux**

```bash
source myenv/bin/activate
```

**Windows**

```bash
myenv\Scripts\activate
```

### 16.6 Install Dependencies

```bash
pip install -r requirements.txt
```

### 16.7 Launch the Application

```bash
streamlit run app.py
```

Streamlit will provide a local browser address, generally:

```text
http://localhost:8501
```

Open the provided address to access the application.

**Note:** The saved model file must be available at the expected repository path for the application to load successfully.

---

## 17. Cloud Deployment

The application is deployed through **Streamlit Community Cloud** and is accessible through a public application URL.

### Deployment Details

| Deployment Attribute | Information |
|---|---|
| Platform | Streamlit Community Cloud |
| Application Framework | Streamlit |
| Source Repository | GitHub |
| Deployment Runtime | Python 3.12 |
| Local Development Environment | Python 3.9.6 |
| Application Status | Deployed |

### Live Application

[Open Employee Promotion Eligibility Predictor](https://employee-promotion-predictor-fec3onhqrysdecjvgkzjwc.streamlit.app/)

### Deployment Workflow

```text
GitHub Repository
       |
       v
Streamlit Community Cloud
       |
       v
Install Project Dependencies
       |
       v
Load Application Entry Point
       |
       v
Execute app.py
       |
       v
Load Saved Model Pipeline
       |
       v
Publish Interactive Web Application
```

The application can be accessed through the live URL without requiring users to configure the local Python environment.

---

## 18. Responsible AI, Fairness and Human Oversight

### 18.1 Responsible Use

Employee promotion is a consequential decision that may affect an individual's professional opportunities.

Therefore, the predictions generated by this project must be interpreted carefully.

The application is designed as an academic Machine Learning demonstration and not as an automated HR decision-making authority.

### 18.2 Important Considerations

- **Synthetic data:** The dataset does not represent actual employee records.
- **Model limitations:** The classifier learns patterns from the supplied training data and may produce incorrect predictions.
- **Feature limitations:** The selected attributes do not represent every aspect of an employee's contribution or performance.
- **Fairness:** Formal fairness and bias evaluation has not been established through this project.
- **Human oversight:** Real promotion decisions require appropriate human assessment and organisational review.
- **Transparency:** A readable decision path does not automatically guarantee that the underlying decision is fair.

### 18.3 Human-in-the-Loop Principle

The model should be considered an educational decision-support demonstration.

Any real employment decision would require appropriate evidence, organisational policies, contextual assessment, and qualified human judgement.

**No employee should be denied a promotion solely because of this model's prediction.**

---

## 19. Limitations and Technical Considerations

The current implementation demonstrates a complete academic classification workflow, but it has several limitations.

| Area | Limitation |
|---|---|
| Dataset | Uses synthetic rather than real organisational data |
| Feature Selection | Includes only five employee input attributes |
| Class Distribution | Eligible and Not Eligible classes are imbalanced |
| Model Performance | Test accuracy does not guarantee real-world generalisation |
| Recall | The Eligible class has a recall of approximately 42.86% |
| Fairness | Formal fairness evaluation has not been conducted |
| Validation | Real-world HR validation has not been performed |
| Deployment | Intended for academic demonstration rather than production HR use |

The model's performance should be interpreted in the context of the dataset, evaluation metrics, and intended educational purpose.

---

## 20. Future Enhancements

The project provides a foundation for several possible improvements:

### Data and Feature Improvements

- Use larger and more representative datasets with appropriate privacy safeguards.
- Include additional relevant performance indicators.
- Improve dataset quality and class representation.
- Validate data consistency and feature definitions.

### Model Improvements

- Compare the Decision Tree with Logistic Regression, Random Forest, and other classification algorithms.
- Conduct systematic hyperparameter tuning.
- Evaluate additional metrics such as precision, recall, F1-score, and ROC-AUC where appropriate.
- Investigate class imbalance and its impact on prediction performance.

### Explainability and Responsible AI

- Extend prediction explanations with additional interpretability methods.
- Conduct formal fairness and bias assessments.
- Evaluate model behaviour across relevant groups using appropriate safeguards.
- Improve documentation of model assumptions and limitations.

### Application Improvements

- Introduce downloadable prediction reports.
- Improve application accessibility and interface design.
- Add model monitoring and version information.
- Implement stronger input validation and error handling.

These enhancements would require further research, validation, and testing before any consideration of real-world employment use.

---

## 21. Conclusion

The **Employee Promotion Eligibility Predictor** demonstrates an end-to-end application of Supervised Machine Learning for binary classification.

Using a synthetic dataset of 500 employee records, the project implements a Decision Tree Classifier to predict whether an employee is labelled Eligible or Not Eligible for promotion.

The development process incorporates data inspection, exploratory analysis, categorical encoding, preprocessing through `ColumnTransformer`, and model integration using a Scikit-learn `Pipeline`.

The trained classifier achieved **80% test accuracy**, with its performance further examined through a confusion matrix and class-wise evaluation metrics.

A major component of the project is the use of `decision_path()`, which identifies the conditions followed by the Decision Tree for individual predictions. These conditions are presented through an interactive Streamlit interface, making the classification process easier to inspect and understand.

The trained pipeline is saved using Joblib and integrated into a deployed web application through Streamlit Community Cloud.

Overall, the project demonstrates the practical combination of Machine Learning, data preprocessing, model evaluation, explainability, interactive application development, and responsible AI considerations.

---

## 22. Author and Academic Information

**Developed by:** Rashmeet Kaur Nanade

**Roll Number:** 150096725165

**Programme:** B.Tech Computer Science Engineering

**University:** ITM Skills University

**Subject:** Machine Learning Fundamentals

**Case Study:** 85

**Module:** V – Supervised Learning: Classification

**Course Outcome:** CO3

### Project Links

- [Live Streamlit Application](https://employee-promotion-predictor-fec3onhqrysdecjvgkzjwc.streamlit.app/)
- [GitHub Source Repository](https://github.com/krashmeet033-sys/Employee-Promotion-Predictor)

---

*Developed as an academic Machine Learning project demonstrating classification, model evaluation, explainability, and responsible AI principles.*

**Thank you for exploring the Employee Promotion Eligibility Predictor.**
