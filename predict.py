import os
import json
import joblib
import pandas as pd
from feature_extractor import extract_features_from_pdf # Assuming feature_extractor.py is in the same directory
import argparse

def find_and_set_title(predicted_lines):
    """
    A dedicated, cautious heuristic to find the document title based on its unique properties,
    overriding the model's prediction only if certain strict criteria are met.
    """
    df = pd.DataFrame(predicted_lines)
    if df.empty or 'page_num' not in df.columns:
        return predicted_lines

    # Find the first page that actually has text content
    first_page_num = df['page_num'].min()
    df_first_page = df[df['page_num'] == first_page_num]

    if df_first_page.empty:
        return predicted_lines

    # Find the largest and second-largest font sizes on the page
    unique_sizes = sorted(df_first_page['font_size'].unique(), reverse=True)
    if not unique_sizes:
        return predicted_lines
        
    largest_size = unique_sizes[0]
    second_largest_size = unique_sizes[1] if len(unique_sizes) > 1 else 0

    # --- REFINED TITLE HEURISTIC ---
    # A line is a strong title candidate only if it meets ALL these criteria:
    # 1. Its font size is significantly larger than other text on the page.
    # 2. It appears high up on the page.
    is_significantly_larger = largest_size > second_largest_size * 1.25
    
    # Find all lines with the largest font size
    candidates = df_first_page[df_first_page['font_size'] == largest_size]
    
    for index, candidate in candidates.iterrows():
        is_high_on_page = candidate.get('y_pos_normalized', 1.0) < 0.20 # Top 20%
        
        # This combination of checks prevents incorrect promotions in recipe books or forms.
        if is_significantly_larger and is_high_on_page:
            # We found a strong title candidate. Override its label.
            print(f"Info: Heuristically identified line '{candidate['text']}' as part of the document Title.")
            # Find the original dictionary in the list to modify it
            original_index = next((idx for (idx, d) in enumerate(predicted_lines) if d['text'] == candidate['text'] and d['page_num'] == candidate['page_num']), None)
            if original_index is not None:
                predicted_lines[original_index]['label'] = 'Title'

    # The grouping logic in the next step will merge consecutive 'Title' lines.
    return predicted_lines


def post_process_predictions(predicted_lines):
    """
    Refines the raw model predictions using a set of logical rules to correct
    common structural errors, including grouping multi-line headings.
    """
    if not predicted_lines:
        return []

    # --- Run the dedicated title-finder first ---
    predicted_lines = find_and_set_title(predicted_lines)

    # --- Rule 1: Group consecutive lines with the same heading label ---
    print("Info: Checking for and grouping multi-line headings...")
    grouped_lines = []
    i = 0
    while i < len(predicted_lines):
        current_line = predicted_lines[i]
        if current_line['label'] in ['Title', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6']:
            j = i + 1
            while j < len(predicted_lines):
                next_line = predicted_lines[j]
                is_same_label = next_line['label'] == current_line['label']
                is_same_page = next_line['page_num'] == current_line['page_num']
                
                is_close = False
                if 'y_pos_normalized' in current_line and 'y_pos_normalized' in next_line:
                    normalized_gap = next_line['y_pos_normalized'] - current_line['y_pos_normalized']
                    
                    # --- FIX: Use a much more forgiving threshold for titles ---
                    # Titles can have significant spacing. Allow up to 8% of page height.
                    threshold = 0.08 if current_line['label'] == 'Title' else 0.025
                    
                    if normalized_gap < threshold:
                        is_close = True

                if is_same_label and is_same_page and is_close:
                    current_line['text'] += f" {next_line['text']}"
                    j += 1
                else:
                    break
            grouped_lines.append(current_line)
            i = j
        else:
            grouped_lines.append(current_line)
            i += 1
    
    predicted_lines = grouped_lines

    # --- Rule 2: Correct heading hierarchy (e.g., H1 -> H3 becomes H1 -> H2) ---
    headings = [line for line in predicted_lines if line['label'].startswith('H')]
    if len(headings) < 2:
        return predicted_lines

    level_map = {'H1': 1, 'H2': 2, 'H3': 3, 'H4': 4, 'H5': 5, 'H6': 6}
    
    for i in range(1, len(headings)):
        prev_heading = headings[i-1]
        current_heading = headings[i]

        prev_level = level_map.get(prev_heading['label'], 0)
        current_level = level_map.get(current_heading['label'], 0)

        if current_level > prev_level + 1:
            new_level = prev_level + 1
            new_label = f'H{new_level}'
            print(f"Info: Correcting hierarchy. Promoting '{current_heading['text']}' from {current_heading['label']} to {new_label}.")
            original_index = next((idx for (idx, d) in enumerate(predicted_lines) if d == current_heading), None)
            if original_index is not None:
                predicted_lines[original_index]['label'] = new_label
                current_heading['label'] = new_label

    return predicted_lines


def predict_pdf_outline(pdf_path, model_path, encoder_path):
    """
    Analyzes a PDF file using a trained model and post-processing to extract
    its title and outline.
    """
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        print(f"Error: Model ('{model_path}') or encoder ('{encoder_path}') not found.")
        return None

    try:
        model = joblib.load(model_path)
        label_encoder = joblib.load(encoder_path)
    except Exception as e:
        print(f"Error loading model/encoder: {e}")
        return None

    print(f"Processing '{os.path.basename(pdf_path)}'...")
    
    features_list = extract_features_from_pdf(pdf_path)
    if not features_list:
        print("Could not extract any features from the PDF.")
        return {"title": "", "outline": []}

    df = pd.DataFrame(features_list)
    
    feature_cols = model.feature_name_
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    X_predict = df[feature_cols]

    predictions_encoded = model.predict(X_predict)
    predictions_labels = label_encoder.inverse_transform(predictions_encoded)
    df['label'] = predictions_labels

    predicted_lines = df.to_dict('records')

    print("\nApplying post-processing rules to refine predictions...")
    refined_lines = post_process_predictions(predicted_lines)
    
    final_output = {"title": "", "outline": []}
    title_text = ""

    for line in refined_lines:
        if line['label'] == 'Title':
            final_output['title'] = line['text']
            title_text = line['text']
            break 

    if not final_output['title']:
        final_output['title'] = os.path.splitext(os.path.basename(pdf_path))[0]
        print("Warning: No title identified. Using filename as a fallback.")

    for line in refined_lines:
        if line['label'].startswith('H'):
            if line['text'] == title_text:
                continue
            
            outline_item = {
                "level": line['label'],
                "text": line['text'],
                "page": int(line['page_num'])
            }
            final_output['outline'].append(outline_item)

    return final_output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract a structured outline from a PDF file using a trained ML model.")
    parser.add_argument("pdf_file", help="The path to the PDF file you want to process.")
    
    args = parser.parse_args()

    pdf_input_path = args.pdf_file
    model_file = 'heading_classifier_model.joblib'
    encoder_file = 'label_encoder.joblib'

    if not os.path.exists(pdf_input_path):
        print(f"Error: Input PDF file not found at '{pdf_input_path}'")
    else:
        result = predict_pdf_outline(pdf_input_path, model_file, encoder_file)
        
        if result:
            base_name = os.path.splitext(os.path.basename(pdf_input_path))[0]
            output_json_path = f"{base_name}_output.json"
            
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=4, ensure_ascii=False)
            
            print(f"\nSuccessfully created structured outline at: '{output_json_path}'")
