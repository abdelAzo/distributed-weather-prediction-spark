# Distributed Weather Prediction using Apache Spark (PySpark)

## Project Overview
This project implements a **distributed machine learning pipeline** for **weather classification** using **Apache Spark (PySpark)**.  
It demonstrates scalable data preprocessing, feature engineering, model training, and evaluation using Spark MLlib.

The goal is to move from single-node machine learning workflows to **distributed, production-style ML pipelines**.


## Motivation
Real-world machine learning systems often operate on large datasets that cannot be processed efficiently on a single machine.  
This project explores how classical machine learning models can be trained and evaluated in a **distributed environment**, with a strong focus on reproducibility, scalability, and evaluation.


## Dataset
The dataset contains historical weather information, including:
- Date  
- Temperature  
- Humidity  
- Wind speed  
- Weather condition (target variable)

For demonstration purposes, a small synthetic dataset is automatically created if the dataset path is unavailable.


## Distributed Data Processing
The following steps are performed using **Spark DataFrames**:
- CSV data loading with schema inference  
- Date parsing and type conversion  
- Missing value handling  
- Encoding of categorical target variable using `StringIndexer`  
- Feature vector construction using `VectorAssembler`  
- Feature standardization using Spark’s `StandardScaler`


## Machine Learning Models (Spark MLlib)
The following classification models are trained and evaluated:
- Logistic Regression  
- Linear Support Vector Machine (LinearSVC)  
- Naive Bayes  


## Model Evaluation
- Dataset split into training and testing sets (75% / 25%)  
- Model performance evaluated using:
  - `MulticlassClassificationEvaluator` (Accuracy)  
  - Confusion matrices (computed by converting Spark outputs to Pandas)  
- Model accuracy comparison visualized using bar charts


## Visualization
- Weather category distribution using Seaborn  
- Wind speed variation over time using Plotly  
- Confusion matrix heatmaps for each model


## Technologies Used
- Apache Spark (PySpark)
- Spark MLlib
- Python
- Pandas
- Seaborn, Matplotlib
- Plotly


## Key Takeaways
- Spark MLlib enables scalable machine learning pipelines  
- Feature engineering and preprocessing remain critical in distributed systems  
- Model evaluation and interpretability are essential, even at scale  
- Transitioning from local ML to distributed ML introduces new design considerations


## Future Improvements
- Integrate Spark ML pipelines for end-to-end automation  
- Add cross-validation at scale  
- Evaluate models on larger real-world weather datasets  
- Compare Spark MLlib models with deep learning approaches


## Author
**Azize Kondago**  
M.Sc. Data Science & Analytics  
