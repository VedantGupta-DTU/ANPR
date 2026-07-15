"""
gemini_label_data.py — Use Gemini Vision to extract license plate text

This script processes cropped license plate images and uses the Gemini API
to extract the exact alphanumeric text, providing better contextual awareness
than standard OCR.

Usage:
    export GEMINI_API_KEY="your_api_key_here"
    python gemini_label_data.py \
        --input-dir trocr_training_data/crops \
        --output-csv trocr_training_data/gemini_labels.csv
"""

import os
import csv
import time
import argparse
from pathlib import Path
from tqdm import tqdm
import google.generativeai as genai

# Add project root to path
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indian_plate_formatter import IndianPlateFormatter

def setup_gemini():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY environment variable not set.")
        print("Please run: export GEMINI_API_KEY='your_api_key'")
        print("Get an API key here: https://aistudio.google.com/app/apikey")
        sys.exit(1)
        
    genai.configure(api_key=api_key)
    # Use gemini-1.5-flash as it is fast and excellent at vision tasks
    model = genai.GenerativeModel('gemini-1.5-flash')
    return model

def get_plate_text(model, image_path, max_retries=3):
    """Call Gemini API with retries for rate limits."""
    prompt = (
        "You are an expert at reading Indian license plates. "
        "Extract the text from this license plate crop. "
        "Return ONLY the exact alphanumeric text on the plate, with NO spaces and NO special characters. "
        "If the image is completely unreadable or is not a license plate, return 'UNREADABLE'."
    )
    
    for attempt in range(max_retries):
        try:
            # Upload the image using the File API (best for vision tasks)
            img_file = genai.upload_file(image_path)
            
            # Generate content
            response = model.generate_content([img_file, prompt])
            
            # Clean up the file from Google's servers
            img_file.delete()
            
            result = response.text.strip().upper()
            result = ''.join(e for e in result if e.isalnum())
            
            return result
            
        except Exception as e:
            error_msg = str(e).lower()
            if "429" in error_msg or "quota" in error_msg or "rate limit" in error_msg:
                wait_time = (attempt + 1) * 15
                print(f"\nRate limit hit. Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            else:
                print(f"\nError processing {image_path}: {e}")
                return "UNREADABLE"
                
    return "UNREADABLE"

def main():
    parser = argparse.ArgumentParser(description="Label plates using Gemini Vision API")
    parser.add_argument("--input-dir", required=True, help="Directory containing plate crops")
    parser.add_argument("--output-csv", required=True, help="Output CSV path")
    parser.add_argument("--resume", action="store_true", help="Resume from existing CSV if interrupted")
    parser.add_argument("--delay", type=float, default=4.1, 
                        help="Delay in seconds between calls (Free tier is 15 RPM -> 4s delay)")
    args = parser.parse_args()

    model = setup_gemini()
    formatter = IndianPlateFormatter()

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    # Get all images
    all_images = []
    if os.path.exists(args.input_dir):
        all_images = sorted([
            f for f in os.listdir(args.input_dir)
            if os.path.splitext(f)[1].lower() in image_extensions
        ])
    
    print(f"Found {len(all_images)} images to process.")

    # Handle resume
    processed_files = set()
    mode = 'w'
    if args.resume and os.path.exists(args.output_csv):
        mode = 'a'
        with open(args.output_csv, 'r') as f:
            reader = csv.reader(f)
            # Skip header
            next(reader, None)
            for row in reader:
                if row:
                    processed_files.add(os.path.basename(row[0]))
        print(f"Resuming: found {len(processed_files)} already processed images.")

    images_to_process = [img for img in all_images if img not in processed_files]
    print(f"Images left to process: {len(images_to_process)}")

    if not images_to_process:
        print("All images processed!")
        return

    # Process images
    os.makedirs(os.path.dirname(args.output_csv) or '.', exist_ok=True)
    
    valid_count = 0
    
    with open(args.output_csv, mode, newline='') as f:
        writer = csv.writer(f)
        if mode == 'w':
            writer.writerow(['image_path', 'text'])

        for img_file in tqdm(images_to_process, desc="Labeling with Gemini"):
            img_path = os.path.join(args.input_dir, img_file)
            
            raw_text = get_plate_text(model, img_path)
            
            # Use our existing formatter just to ensure syntax structure 
            # (Gemini gives us the raw context, Formatter ensures strict formatting)
            is_valid = False
            final_text = raw_text
            
            if raw_text != "UNREADABLE":
                is_valid, formatted = formatter.validate_plate(raw_text)
                if is_valid:
                    final_text = formatted.replace(' ', '')
            
            # Only save valid Indian plates or very close matches
            if is_valid or (len(raw_text) >= 8 and len(raw_text) <= 12 and raw_text != "UNREADABLE"):
                writer.writerow([img_path, final_text])
                f.flush()  # Force write to disk so we don't lose progress
                valid_count += 1
                
            # Respect rate limits
            time.sleep(args.delay)

    print("\n" + "="*50)
    print("Labeling Complete!")
    print(f"Successfully generated {valid_count} high-quality labels.")
    print(f"Results saved to: {args.output_csv}")
    print("="*50)

if __name__ == "__main__":
    main()
