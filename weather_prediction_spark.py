# -----------------------------------------------
# WEATHER PREDICTION USING DISTRIBUTED ML (SPARK)
# -----------------------------------------------

# Install PySpark (if needed)
!pip install pyspark
!pip install findspark

# Create a dummy weather.csv file if it doesn't exist (for demonstration)
# This addresses the "PATH_NOT_FOUND" error.
import os
dummy_data_path = "/content/sample_data/weather.csv"
if not os.path.exists(os.path.dirname(dummy_data_path)):
    os.makedirs(os.path.dirname(dummy_data_path))
if not os.path.exists(dummy_data_path):
    with open(dummy_data_path, "w") as f:
        f.write("date,temperature,humidity,wind_speed,weather\n")
        f.write("2023-01-01,10,80,5,rain\n")
        f.write("2023-01-02,12,75,7,sun\n")
        f.write("2023-01-03,8,90,10,rain\n")
        f.write("2023-01-04,15,60,3,sun\n")
        f.write("2023-01-05,11,85,6,rain\n")
    print(f"Created a dummy {dummy_data_path} for demonstration.")

# Import Libraries
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_date
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, NaiveBayes, LinearSVC
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px



import findspark
findspark.init()
from pyspark.sql import SparkSession
# Create Spark Session
spark = SparkSession.builder \
    .appName("WeatherPrediction_Spark") \
    .getOrCreate()

# Load dataset
data = spark.read.csv("/content/sample_data/weather.csv", header=True, inferSchema=True)

# Display schema and few rows
data.printSchema()
data.show(5)

# Convert date column to proper date format
data = data.withColumn("date", to_date(col("date"), "yyyy-MM-dd"))

# Check for nulls
data.select([col(c).isNull().alias(c) for c in data.columns]).show()

# Handle missing values by dropping or imputing
data = data.dropna()

# Encode categorical target variable (weather)
indexer = StringIndexer(inputCol="weather", outputCol="weather_index")
data = indexer.fit(data).transform(data)

# Drop non-numeric / irrelevant columns
feature_cols = [c for c in data.columns if c not in ("date", "weather", "weather_index")]
print("Features used for training:", feature_cols)

# ------------------------------------------
# DATA VISUALIZATION USING PYSPARK + PANDAS
# ------------------------------------------

# Convert Spark DF → Pandas for plotting
pdf = data.toPandas()

# Weather value counts

weather_counts = data.groupBy("weather").count().toPandas()
print(weather_counts)

plt.figure(figsize=(10,5))
sns.barplot(data=weather_counts, x="weather", y="count", palette="ch:start=.2,rot=-.3")
plt.xlabel("Weather", fontweight='bold', size=13)
plt.ylabel("Count", fontweight='bold', size=13)
plt.show()

# Line plot - Wind variation

px.line(
    data_frame=pdf,
    x='date',
    y='wind_speed',
    title='Variation of Wind on Different Dates'
).show()


# ------------------------------------------
# Weather value counts
# ------------------------------------------
weather_counts = data.groupBy("weather").count().toPandas()
print(weather_counts)

plt.figure(figsize=(10,5))
sns.barplot(data=weather_counts, x="weather", y="count", palette="ch:start=.2,rot=-.3")
plt.xlabel("Weather", fontweight='bold', size=13)
plt.ylabel("Count", fontweight='bold', size=13)
plt.show()


# Assemble features into a single vector
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
data = assembler.transform(data)

# Standardize features
scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures")
data = scaler.fit(data).transform(data)

# Split dataset
train_data, test_data = data.randomSplit([0.75, 0.25], seed=42)

# -------------------------------
# Logistic Regression Model
# -------------------------------
lr = LogisticRegression(featuresCol="scaledFeatures", labelCol="weather_index")
lr_model = lr.fit(train_data)
lr_predictions = lr_model.transform(test_data)

# -------------------------------
# Support Vector Machine (Linear)
# -------------------------------
svm = LinearSVC(featuresCol="scaledFeatures", labelCol="weather_index", maxIter=100)
svm_model = svm.fit(train_data)
svm_predictions = svm_model.transform(test_data)

# -------------------------------
# Naive Bayes Model
# -------------------------------
nb = NaiveBayes(featuresCol="scaledFeatures", labelCol="weather_index")
nb_model = nb.fit(train_data)
nb_predictions = nb_model.transform(test_data)

# -------------------------------
# Model Evaluation
# -------------------------------
evaluator = MulticlassClassificationEvaluator(
    labelCol="weather_index", predictionCol="prediction", metricName="accuracy"
)

lr_acc = evaluator.evaluate(lr_predictions)
svm_acc = evaluator.evaluate(svm_predictions)
nb_acc = evaluator.evaluate(nb_predictions)

print(f"\n--- Model Accuracy ---")
print(f"Logistic Regression: {lr_acc:.4f}")
print(f"SVM (Linear): {svm_acc:.4f}")
print(f"Naive Bayes: {nb_acc:.4f}")

# ----------------------------------------
# Function to plot confusion matrix
# ----------------------------------------

def plot_confusion_matrix(pred_df, model_name, all_labels):
    # Convert Spark DF to Pandas
    pdf = pred_df.select("weather_index", "prediction").toPandas()

    # Compute confusion matrix, providing all possible labels
    cm = confusion_matrix(pdf["weather_index"], pdf["prediction"], labels=all_labels)

    # Plot
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues')
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# Get all possible weather_index labels from the original dataset
# This ensures the confusion matrix can be built for all classes, even if not all appear in test_data
all_weather_labels = sorted(data.select("weather_index").distinct().rdd.map(lambda row: row[0]).collect())

# ----------------------------------------
# Display confusion matrices
# ----------------------------------------
plot_confusion_matrix(lr_predictions, "Logistic Regression", all_weather_labels)
plot_confusion_matrix(svm_predictions, "SVM (Linear)", all_weather_labels)
plot_confusion_matrix(nb_predictions, "Naive Bayes", all_weather_labels)


# -------------------------------
# Optional Visualization (Sample)
# -------------------------------
import matplotlib.pyplot as plt

acc_values = [lr_acc, svm_acc, nb_acc]
models = ["Logistic Regression", "SVM", "Naive Bayes"]

plt.bar(models, acc_values, color=['skyblue', 'orange', 'lightgreen'])
plt.title("Model Accuracy Comparison (Spark MLlib)")
plt.ylabel("Accuracy")
plt.show()

# Stop Spark Session
spark.stop()

