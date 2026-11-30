\# AquaCheck – Water Quality Assessment and Potability Prediction



AquaCheck is a machine learning-based application designed to assess water quality and predict whether a water sample is potentially potable based on its physicochemical properties.



The project combines data analysis, preprocessing, machine learning experimentation, and an interactive Streamlit dashboard to make water potability predictions accessible.



\## Project Overview



Access to safe drinking water is essential. AquaCheck explores how machine learning can identify patterns in water quality measurements and classify samples into two categories:



\- \*\*0 – Not Potable\*\*

\- \*\*1 – Potable\*\*



The application accepts water quality parameters and provides a predicted class along with prediction probabilities.



\## Dataset



The project uses the \*\*Water Potability Dataset\*\* by Aditya Kadiwal, containing 3,276 water samples and nine input features.



| Feature | Description |

|---|---|

| pH | Acidity or alkalinity of water |

| Hardness | Water hardness |

| Solids | Total dissolved solids |

| Chloramines | Chloramine concentration |

| Sulfate | Sulfate concentration |

| Conductivity | Electrical conductivity |

| Organic\_carbon | Organic carbon concentration |

| Trihalomethanes | Trihalomethane concentration |

| Turbidity | Water cloudiness |



\*\*Target variable:\*\* `Potability`



Missing values are handled during preprocessing.



\## Machine Learning Approach



The project follows a structured machine learning workflow:



1\. Exploratory Data Analysis (EDA)

2\. Data quality assessment

3\. Data preprocessing and missing-value handling

4\. Feature analysis and feature selection

5\. Model training and experimentation

6\. Ensemble learning and model evaluation

7\. Final model integration with the Streamlit dashboard



Several machine learning models and ensemble configurations were explored to evaluate their performance.



\## Final Model Performance



The final model achieved the following results on the held-out test set:



| Metric | Score |

|---|---:|

| Accuracy | 66.31% |

| Precision | 62.24% |

| Recall | 34.77% |

| F1-Score | 44.61% |

| Macro F1-Score | 60.20% |

| ROC-AUC | 68.08% |

| Balanced Accuracy | 60.63% |



These results reflect the performance on the selected test split. They also highlight the challenges of predicting water potability using a relatively small dataset with overlapping class characteristics.



\## Interactive Dashboard



AquaCheck includes a Streamlit dashboard that allows users to:



\- Explore an overview of the project.

\- Enter nine water quality measurements.

\- Generate a potability prediction.

\- View prediction probabilities.

\- Review information about the final model.



\## Project Structure



```text

INT 395/

│

├── app/

│   └── app.py

│

├── dataset/

│   └── water\_potability.csv

│

├── models/

│   ├── final\_water\_potability\_model.pkl

│   └── preprocessor.pkl

│

├── results/

│   ├── ensemble/

│   ├── EDA outputs

│   ├── model comparisons

│   └── evaluation results

│

├── .gitignore

├── README.md

└── requirements.txt

```



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone <YOUR\_REPOSITORY\_URL>

cd AquaCheck

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



\### 3. Activate the environment



\*\*Windows:\*\*



```bash

.venv\\Scripts\\activate

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\### 5. Run the dashboard



```bash

streamlit run app/app.py

```



The application will open in your browser.



\## Technologies Used



\- Python

\- Pandas and NumPy

\- Scikit-learn

\- CatBoost

\- Matplotlib and Seaborn

\- Streamlit

\- Joblib



\## Limitations



\- The dataset contains a limited number of samples.

\- Model predictions are dependent on the quality and distribution of the training data.

\- The model's performance is not equivalent to laboratory water testing.

\- A prediction of potability should not be treated as a guarantee that water is safe to drink.



\## Future Scope



\- Explore larger and more diverse water quality datasets.

\- Improve generalization and classification performance.

\- Investigate additional feature engineering and imbalance-handling techniques.

\- Extend the dashboard with more detailed water quality insights.

\- Evaluate the model on independent real-world water quality measurements.



\---



\*\*AquaCheck – Water Quality Assessment and Potability Prediction\*\*



Machine Learning Project

