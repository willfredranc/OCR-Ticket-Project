import pytesseract
import cv2

image = cv2.imread("Data/sample_mgh.JPG")
image_h, image_w, image_d = image.shape
base_image = image.copy()

# Preprocessing
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (7,7), 0)
thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

# Create rectangluar structing element and dilate
kernal = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 10)) #(50, 10) helps find long and thin features
dilate = cv2.dilate(thresh, kernal, iterations=1)

cv2.imwrite("temp2/sample_dilate.png", dilate)

# Find contours and draw rectangle
cnts = cv2.findContours(dilate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts = cnts[0] if len(cnts) == 2 else cnts[1]
cnts = sorted(cnts, key=lambda x: cv2.boundingRect(x)[1])

for c in cnts:
    x, y, w, h = cv2.boundingRect(c)
    if h < 20 and w > 250: # Contour under 20 pixels (long and thin)
        roi = base_image[0:y+h, 0:x+image_w]
        cv2.rectangle(image, (x,y), (x+w, y+h), (36, 255, 12), 2)

cv2.imwrite("temp2/sample_boxes.png", image)
cv2.imwrite("temp2/sample_roi_no_footer.png", roi)


#ocr_result_new = pytesseract.image_to_string(roi)
#print(ocr_result_new)
