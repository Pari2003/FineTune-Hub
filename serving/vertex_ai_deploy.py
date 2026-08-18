import argparse
from google.cloud import aiplatform

def deploy_model(project_id, region, model_path, endpoint_name="finetune-hub-endpoint"):
    """
    Registers the fine-tuned model in Vertex AI Model Registry and deploys it to an endpoint.
    """
    print(f"Initializing Vertex AI SDK for project {project_id} in {region}...")
    aiplatform.init(project=project_id, location=region)
    
    print(f"Uploading model from {model_path} to Vertex AI Model Registry...")
    # In a real scenario, the model would be in a GCS bucket, e.g., gs://my-bucket/model_output
    # and we would use a pre-built container image for serving.
    model = aiplatform.Model.upload(
        display_name="finetune-hub-model",
        artifact_uri=model_path,
        serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/pytorch-cpu.1-12:latest",
    )
    
    print("Model uploaded successfully. Creating Endpoint...")
    endpoint = aiplatform.Endpoint.create(display_name=endpoint_name)
    
    print("Deploying model to endpoint. This may take several minutes...")
    model.deploy(
        endpoint=endpoint,
        machine_type="n1-standard-4",
        min_replica_count=2,
        max_replica_count=10, # Auto-scaling
        traffic_split={"0": 100},
        sync=True
    )
    
    print(f"Model deployed successfully! Endpoint Resource Name: {endpoint.resource_name}")
    return endpoint

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vertex AI Model Deployment")
    parser.add_argument("--project_id", type=str, required=True, help="GCP Project ID")
    parser.add_argument("--region", type=str, default="us-central1", help="GCP Region")
    parser.add_argument("--model_path", type=str, default="gs://my-bucket/model_output", help="GCS path to model")
    
    args = parser.parse_args()
    deploy_model(args.project_id, args.region, args.model_path)
