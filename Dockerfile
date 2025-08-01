# Use a specific, stable, and recent version of Python on linux/amd64 architecture.
# python:3.11-slim is a good choice for stability and library compatibility.
FROM --platform=linux/amd64 python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# --- FIX: Install system dependencies required by LightGBM/Scikit-learn ---
# First, update the package lists, then install libgomp1, then clean up.
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*

# Copy the requirements file first to leverage Docker layer caching
COPY requirements.txt .

# Install the Python dependencies
# --no-cache-dir reduces image size
RUN pip install --no-cache-dir -r requirements.txt

# Copy all your project files into the container's working directory
# This includes all .py files, .joblib model files, etc.
COPY . .

# This is the command that will be run when the container starts.
# It executes the main.py script, which will process all PDFs in /app/input
CMD ["python", "main.py"]
