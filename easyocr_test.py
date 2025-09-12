# import cv2

# # Read image
# img = cv2.imread('./i.jpeg')

# # Convert to grayscale
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# # Apply thresholding to make letters stand out
# _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

# # Save preprocessed image
# cv2.imwrite('./i_preprocessed.jpeg', thresh)
import easyocr

reader = easyocr.Reader(['en'], gpu=True)

result = reader.readtext('./i_preprocessed.jpeg', 
                         allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
texts = [item[1] for item in result]
print(texts)
