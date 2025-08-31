# Install dependencies if not already done
# pip install pytesseract pillow

from PIL import Image
import pytesseract

# Path to the Tesseract executable (update according to your system)
pytesseract.pytesseract.tesseract_cmd = r'/opt/homebrew/bin/tesseract'  # MacOS Homebrew path

# Load image
image_path = "./i.jpeg"  # Replace with your image file
img = Image.open(image_path)

# Extract text
text = pytesseract.image_to_string(img, lang='eng')  # English


# Print result
print("Extracted Text:")
print(text)
