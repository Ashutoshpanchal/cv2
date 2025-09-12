#!/usr/bin/env python3
"""
Enhanced License Plate OCR with multiple preprocessing techniques
"""

import cv2
import pytesseract
import numpy as np
import sys

def preprocess_image(image):
    """Apply various preprocessing techniques"""
    processed_images = []
    
    # Original grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    processed_images.append(("grayscale", gray))
    
    # Gaussian blur + threshold
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh1 = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed_images.append(("gaussian_thresh", thresh1))
    
    # Adaptive threshold
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    processed_images.append(("adaptive", adaptive))
    
    # Morphological operations
    kernel = np.ones((2, 2), np.uint8)
    morph = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel)
    processed_images.append(("morphological", morph))
    
    # Edge detection + dilation
    edges = cv2.Canny(gray, 50, 150)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    processed_images.append(("edges_dilated", dilated))
    
    # Inverted images (white text on black background)
    for name, img in processed_images[:]:
        inverted = cv2.bitwise_not(img)
        processed_images.append((f"{name}_inverted", inverted))
    
    return processed_images

def extract_text_comprehensive(image_path):
    """Extract text using comprehensive preprocessing and OCR settings"""
    
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return []
    
    # Get all preprocessed versions
    processed_images = preprocess_image(img)
    
    # OCR configurations to try
    configs = [
        '--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
        '--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
        '--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
        '--psm 13 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
        '--psm 6',  # No character whitelist
        '--psm 8',  # No character whitelist
    ]
    
    results = []
    
    for name, processed_img in processed_images:
        for i, config in enumerate(configs):
            try:
                text = pytesseract.image_to_string(processed_img, config=config).strip()
                if text and len(text) > 1:  # Only keep results with more than 1 character
                    results.append(f"{name}_config{i+1}: {text}")
            except Exception as e:
                continue
    
    return results

def clean_and_score_results(results):
    """Clean results and score them for license plate likelihood"""
    scored_results = []
    
    for result in results:
        method, text = result.split(': ', 1)
        
        # Clean the text
        cleaned = ''.join(c for c in text.upper() if c.isalnum())
        
        if not cleaned:
            continue
            
        # Score based on license plate characteristics
        score = 0
        
        # Length preference (Indian plates are typically 8-10 chars)
        if 8 <= len(cleaned) <= 10:
            score += 10
        elif 6 <= len(cleaned) <= 12:
            score += 5
        
        # Character pattern (letters + numbers)
        has_letters = any(c.isalpha() for c in cleaned)
        has_numbers = any(c.isdigit() for c in cleaned)
        if has_letters and has_numbers:
            score += 8
        
        # Common Indian state codes
        state_codes = ['AP', 'AR', 'AS', 'BR', 'CG', 'GA', 'GJ', 'HR', 'HP', 'JK', 'JH', 'KA', 'KL', 'MP', 'MH', 'MN', 'ML', 'MZ', 'NL', 'OR', 'PB', 'RJ', 'SK', 'TN', 'TS', 'TR', 'UP', 'UK', 'WB', 'DL', 'PY', 'CH', 'AN', 'DN', 'DD', 'LD']
        if any(cleaned.startswith(code) for code in state_codes):
            score += 15
        
        # Avoid obviously wrong patterns
        if cleaned.isdigit() or cleaned.isalpha():
            score -= 5
        
        scored_results.append((score, cleaned, method, text))
    
    # Sort by score (highest first)
    scored_results.sort(reverse=True)
    return scored_results

def format_license_plate(text):
    """Format as Indian license plate"""
    clean = ''.join(c for c in text.upper() if c.isalnum())
    
    if len(clean) >= 8:
        # Format as XX-##-XX-####
        return f"{clean[:2]}-{clean[2:4]}-{clean[4:6]}-{clean[6:]}"
    elif len(clean) >= 6:
        # Shorter format
        return f"{clean[:2]}-{clean[2:4]}-{clean[4:]}"
    
    return clean

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 enhanced_ocr.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    print(f"Processing: {image_path}")
    print("=" * 60)
    
    # Extract text using comprehensive methods
    results = extract_text_comprehensive(image_path)
    
    if not results:
        print("No text detected in the image.")
        sys.exit(1)
    
    # Score and rank results
    scored_results = clean_and_score_results(results)
    
    print(f"Found {len(results)} OCR results, showing top candidates:\n")
    
    # Show top 5 results
    for i, (score, cleaned, method, original) in enumerate(scored_results[:5]):
        formatted = format_license_plate(cleaned)
        print(f"{i+1}. Score: {score:2d} | {formatted:12s} | {method:20s} | Raw: '{original}'")
    
    if scored_results:
        best_result = scored_results[0][1]
        best_formatted = format_license_plate(best_result)
        print(f"\nBest guess: {best_formatted}")
    
    print(f"\nTotal attempts: {len(results)}")
