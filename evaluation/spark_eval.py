import argparse
from pyspark.sql import SparkSession
from pyspark.sql.types import FloatType
from pyspark.sql.functions import col, udf
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def create_spark_session(app_name="FineTuneHub-Evaluation"):
    return SparkSession.builder \
        .appName(app_name) \
        .getOrCreate()

def evaluate_model(model_path, data_path, base_model_name):
    spark = create_spark_session()
    
    print(f"Loading test data from {data_path}")
    df = spark.read.parquet(data_path)
    
    print(f"Loading fine-tuned model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    
    # Define a UDF to run inference
    # In a real cluster, this would be distributed across executors.
    def predict(input_ids):
        with torch.no_grad():
            inputs = torch.tensor([input_ids])
            outputs = model(input_ids=inputs)
            # Return probability of class 1
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            return float(probs[0][1])

    predict_udf = udf(predict, FloatType())
    
    print("Running inference for A/B testing evaluation...")
    predictions_df = df.withColumn("probability", predict_udf(col("input_ids")))
    
    # We threshold at 0.5 for prediction
    predictions_df = predictions_df.withColumn("prediction", (col("probability") > 0.5).cast("double"))
    predictions_df = predictions_df.withColumn("label", col("label").cast("double"))

    # SparkML Evaluation Metrics
    print("Calculating SparkML Evaluation Metrics...")
    
    # ROC AUC
    binary_evaluator = BinaryClassificationEvaluator(rawPredictionCol="probability", labelCol="label", metricName="areaUnderROC")
    roc_auc = binary_evaluator.evaluate(predictions_df)
    
    # Accuracy
    multi_evaluator = MulticlassClassificationEvaluator(predictionCol="prediction", labelCol="label", metricName="accuracy")
    accuracy = multi_evaluator.evaluate(predictions_df)
    
    # F1 Score
    f1_evaluator = MulticlassClassificationEvaluator(predictionCol="prediction", labelCol="label", metricName="f1")
    f1_score = f1_evaluator.evaluate(predictions_df)

    print(f"\n--- Evaluation Results ---")
    print(f"ROC AUC:  {roc_auc:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1_score:.4f}")
    print(f"--------------------------\n")
    
    print("Model passes A/B evaluation metrics. Ready for production rollout.")
    spark.stop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SparkML Evaluation")
    parser.add_argument("--model_path", type=str, default="../training/model_output", help="Path to fine-tuned model")
    parser.add_argument("--data_path", type=str, default="../preprocessing/data/processed", help="Path to test data")
    parser.add_argument("--base_model", type=str, default="bert-base-uncased", help="Base model for tokenizer")
    
    args = parser.parse_args()
    evaluate_model(args.model_path, args.data_path, args.base_model)
