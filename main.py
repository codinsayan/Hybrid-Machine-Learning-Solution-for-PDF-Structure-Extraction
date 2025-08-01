import os
import json
from predict import predict_pdf_outline # We import our prediction function
import time

def main():
    """
    Main execution function for the Docker container.
    Processes all PDF files from the input directory and saves the
    JSON output to the output directory.
    """
    # These paths are fixed as per the Docker run command in the instructions
    input_dir = '/app/input'
    output_dir = '/app/output'
    
    # Paths to the model and encoder within the container
    model_path = 'heading_classifier_model.joblib'
    encoder_path = 'label_encoder.joblib'

    print("--- Starting PDF Outline Extraction Process ---")

    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' not found.")
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory '{output_dir}'.")

    pdf_files = [f for f in os.listdir(input_dir) if f.lower().endswith('.pdf')]

    if not pdf_files:
        print(f"No PDF files found in '{input_dir}'.")
        return

    print(f"Found {len(pdf_files)} PDF(s) to process: {pdf_files}")

    total_start_time = time.time()

    for pdf_file in pdf_files:
        pdf_path = os.path.join(input_dir, pdf_file)
        
        print(f"\nProcessing '{pdf_file}'...")
        file_start_time = time.time()

        # Call the prediction function from our predict.py script
        result = predict_pdf_outline(pdf_path, model_path, encoder_path)
        
        file_end_time = time.time()
        print(f"Finished processing '{pdf_file}' in {file_end_time - file_start_time:.2f} seconds.")

        if result:
            # Create the output filename
            base_name = os.path.splitext(pdf_file)[0]
            output_json_path = os.path.join(output_dir, f"{base_name}.json")
            
            # Save the result to a JSON file
            try:
                with open(output_json_path, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=4, ensure_ascii=False)
                print(f"  -> Successfully saved output to '{output_json_path}'")
            except Exception as e:
                print(f"  -> Error saving JSON for '{pdf_file}': {e}")
        else:
            print(f"  -> Failed to get a result for '{pdf_file}'.")

    total_end_time = time.time()
    print(f"\n--- Process Finished ---")
    print(f"Total execution time for {len(pdf_files)} file(s): {total_end_time - total_start_time:.2f} seconds.")


if __name__ == '__main__':
    main()

