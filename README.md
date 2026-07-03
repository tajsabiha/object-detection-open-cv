# object-detection-open-cv

import cv2
import numpy as np

def detect_square_objects(image_path):
    # --- 1. Preparation & Acquisition ---
    img = cv2.imread(image_path)
    if img is None:
        return f"Error: Image not found at {image_path}"
    
    # Define Filter Parameters (You must tune these for your specific object)
    MIN_AREA = 1000   # Minimum pixel area to consider
    MAX_AREA = 50000  # Maximum pixel area
    TARGET_AR = 1.0   # Target Aspect Ratio (1.0 = square)
    AR_TOLERANCE = 0.2 # Max deviation (20%) from target AR

    # --- 2. Pre-processing (Image Cleaning) ---
    
    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Blur (Noise Reduction)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Canny Edge Detection (Binarization)
    edges = cv2.Canny(blurred, 50, 150) 
    
    # --- 3. Core Logic (Find Outlines) ---
    # Finds all boundaries in the black and white image
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    output_img = img.copy()

    # --- 4. Analysis & Filtering ---
    for contour in contours:
        # Calculate Area
        area = cv2.contourArea(contour)
        
        # Filter 1: Area Check (eliminates noise and background)
        if area < MIN_AREA or area > MAX_AREA:
            continue

        # Calculate Bounding Box and Aspect Ratio
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h != 0 else 0
        
        # Filter 2: Shape Check
        # Check if the ratio is close to the target AR (1.0)
        if abs(aspect_ratio - TARGET_AR) > AR_TOLERANCE:
            continue
            
        # --- 5. Output (Show Results) ---
        
        # Draw the Bounding Box (Red)
        cv2.rectangle(output_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        
        # Draw the Contour Outline (Green)
        cv2.drawContours(output_img, [contour], -1, (0, 255, 0), 3)
        
        # Display Info
        cv2.putText(output_img, 
                    f"Area: {int(area)} | AR: {aspect_ratio:.2f}", 
                    (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    return output_img

# --- Execution Example ---
if __name__ == '__main__':
    # REMINDER: You must place an image file named 'test_image.jpg' in the same directory
    final_image = detect_square_objects('test_image.jpg')
    
    if isinstance(final_image, str):
        print(final_image)
    else:
        cv2.imshow("Detected Objects", final_image)
        cv2.waitKey(0) # Press any key to close the window
        cv2.destroyAllWindows()

