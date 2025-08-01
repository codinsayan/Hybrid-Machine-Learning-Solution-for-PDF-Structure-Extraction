# **PDF Outline Extraction using Machine Learning**

This repository contains the complete solution for Challenge 1a. It uses a LightGBM machine learning model to accurately extract a structured outline from various PDF documents, running entirely offline within a Docker container.

## **How to Build and Run**

The entire solution is containerized for easy and consistent execution.

### **1\. Build the Docker Image**

Navigate to the root directory of this repository and run the following command:

```md
docker build --platform linux/amd64 -t heading-extractor:latest .
```
### **2\. Run the Container**

Place your test PDFs in an pdfs directory and create an empty outputs directory in the project root. Then, run the command below.

```md
docker run --rm -v ${pwd}/pdfs:/app/input -v ${pwd}/outputs:/app/output --network none heading-extractor:latest
```

## **Solution Overview**

### **Approach**

This solution uses a data-driven approach instead of hard-coded rules. A machine learning model was trained to classify each line of a PDF into categories like **Title, H1, H2, H3, Body, or Other**. This allows the system to accurately handle diverse and complex document layouts.

### **Features Used for Training**

The model's intelligence comes from a set of features engineered for every line of text:

* **Font Features**: font\_size, is\_bold, is\_italic, font\_color.  
* **Derived Font Features**: relative\_font\_size (size compared to body text), size\_rank\_on\_page.  
* **Layout Features**: is\_centered\_x, x\_pos\_normalized, y\_pos\_normalized, block\_width\_normalized, block\_height\_normalized.  
* **Content Features**: word\_count, char\_count, starts\_with\_numbering, is\_all\_caps\_ratio, is\_title\_case.  
* **Contextual Features**: vertical\_space\_above/below, size\_diff\_with\_next/prev, is\_font\_style\_change\_next/prev, is\_new\_block\_group.

### **Model and Key Libraries**

* **Model**: **LightGBM Classifier**, chosen for its high speed, accuracy, and low memory footprint.  
* **Libraries**:  
  * PyMuPDF for PDF data extraction  
  * pandas for data handling  
  * scikit-learn for ML utilities  
  * joblib for model serialization

### **Role of Each Script**

* **main.py**: The main entry point for the Docker container. It finds all PDFs in /app/input, orchestrates the prediction process for each, and saves the final JSON files to /app/output.  
* **predict.py**: Contains the core prediction logic. It loads the trained LightGBM model and label encoder, processes the features for a new PDF, and generates the structured outline.  
* **feature\_extractor.py**: A utility script responsible for reading a PDF file and extracting the detailed feature vectors for each line of text.  
* **train\_model.py**: The script used during development to train the LightGBM model on the manually labeled dataset. It produces the .joblib model files used for prediction.



