FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY training/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY training/ ./training/
COPY serving/ ./serving/

# Expose port for Vertex AI serving
EXPOSE 8080

# Command to run training or serving based on env var
# In K8s, we can override this command.
CMD ["python", "serving/vertex_ai_deploy.py"]
