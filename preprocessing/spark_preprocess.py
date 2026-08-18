import argparse
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, rand, when, concat, lit
from pyspark.sql.types import ArrayType, IntegerType
from transformers import AutoTokenizer

def create_spark_session(app_name="FineTuneHub-Preprocessing"):
    return SparkSession.builder \
        .appName(app_name) \
        .config("spark.executor.memory", "4g") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()

def generate_mock_data(spark, num_records=2500000):
    """Generates a mock dataset of 2M+ records for demonstration."""
    print(f"Generating {num_records} mock records...")
    # Create a simple dataframe with an ID
    df = spark.range(0, num_records)
    
    # Add mock text and labels
    df = df.withColumn(
        "text", 
        when(rand() > 0.5, "This is a positive example of a movie review. I really loved it!")
        .otherwise("This is a negative example. The experience was terrible and I hated it.")
    ).withColumn(
        "label",
        when(col("text").like("%positive%"), 1).otherwise(0)
    )
    return df

def process_data(input_path, output_path, model_name="bert-base-uncased", use_mock=False):
    spark = create_spark_session()
    
    if use_mock:
        df = generate_mock_data(spark)
    else:
        print(f"Reading data from {input_path}")
        df = spark.read.parquet(input_path)
        
    print(f"Total records to process: {df.count()}")
    
    # Broadcast tokenizer to workers
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def tokenize_text(text):
        if text is None:
            return []
        tokens = tokenizer(text, padding='max_length', truncation=True, max_length=128)
        return tokens['input_ids']

    # Define UDF
    tokenize_udf = udf(tokenize_text, ArrayType(IntegerType()))
    
    print("Applying tokenization...")
    processed_df = df.withColumn("input_ids", tokenize_udf(col("text")))
    
    print(f"Writing processed data to {output_path}")
    processed_df.write.mode("overwrite").parquet(output_path)
    print("Preprocessing completed successfully.")
    
    spark.stop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PySpark Data Preprocessing for FineTune-Hub")
    parser.add_argument("--input", type=str, default="data/raw", help="Path to raw input data")
    parser.add_argument("--output", type=str, default="data/processed", help="Path to save processed data")
    parser.add_argument("--model", type=str, default="bert-base-uncased", help="HuggingFace model tokenizer")
    parser.add_argument("--mock", action="store_true", help="Use mock data generation (2M+ records)")
    
    args = parser.parse_args()
    process_data(args.input, args.output, args.model, args.mock)
