import cv2
import easyocr

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'])

# Open system camera (0 for default webcam)
cap = cv2.VideoCapture(0)

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Resize frame for faster processing
    frame_resized = cv2.resize(frame, (640, 480))

    # Run OCR on frame
    results = reader.readtext(frame_resized)

    # Loop through detected text
    for (bbox, text, prob) in results:
        # Filter by probability if needed
        if prob > 0.4:
            # Draw rectangle around detected text
            (top_left, top_right, bottom_right, bottom_left) = bbox
            top_left = tuple([int(val) for val in top_left])
            bottom_right = tuple([int(val) for val in bottom_right])
            cv2.rectangle(frame_resized, top_left, bottom_right, (0, 255, 0), 2)
            # Print detected number plate text
            print("Detected Plate:", text)
            cv2.putText(frame_resized, text, (top_left[0], top_left[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # Show the video feed
    cv2.imshow("License Plate Detection", frame_resized)

    # Quit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
