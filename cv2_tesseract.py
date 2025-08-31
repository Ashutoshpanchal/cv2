import cv2
import pytesseract
import numpy as np

# Set Tesseract path for macOS M4
pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"

# Open webcam
cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Resize frame for faster processing
    frame = cv2.resize(frame, (640, 480))

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Optional: define ROI (Region of Interest) to focus on handwritten area
    # Here we take central portion of the frame (adjust as needed)
    h, w = gray.shape
    roi = gray[h//4:h*3//4, w//4:w*3//4]

    # Apply adaptive thresholding for better contrast
    thresh = cv2.adaptiveThreshold(roi, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)

    # Reduce noise
    thresh = cv2.medianBlur(thresh, 3)

    # Optional: resize to improve OCR accuracy
    thresh = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # OCR using pytesseract
    text = pytesseract.image_to_string(thresh, lang='eng+hin')

    # Print detected text if not empty
    if text.strip() != "":
        print("Detected Text:", text.strip())

    # Show ROI with threshold applied
    cv2.imshow("Handwritten Text Detection", thresh)

    # Draw rectangle around ROI on original frame for reference
    cv2.rectangle(frame, (w//4, h//4), (w*3//4, h*3//4), (0, 255, 0), 2)
    cv2.imshow("Webcam Feed", frame)

    # Quit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
