# Git hub: https://github.com/willfredranc/OCR-Ticket-Project
# Owner: William F. Ranc

import pytesseract
import cv2

fileName = "test_resume.jpg"
newFileNameHeader = "resume"
image = cv2.imread("Data/" + fileName)

# Graying
print("Graying...\n")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv2.imwrite("Temp/"+ newFileNameHeader +"_gray.png", gray)

# Gaussian Bluring
# 2nd varible (int, int) controls blur effect
print("Bluring...\n")
blur = cv2.GaussianBlur(gray, (7,7), 0)
cv2.imwrite("Temp/"+ newFileNameHeader +"_blur.png", blur)

# Creating Threshhold
print("Threshing...\n")
thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
cv2.imwrite("Temp/"+ newFileNameHeader +"_thresh.png", thresh)

# Constructing kernals
# getStructureElement([Shape-you-are-going-for], [bounds-of-shape-x,y] 
print("Kernal shaping...\n")
kernal = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 10))
cv2.imwrite("Temp/"+ newFileNameHeader +"_kernal.png", kernal)

# Dilating iamge
print("Dilating...\n")
dilate = cv2.dilate(thresh, kernal, iterations=1)
cv2.imwrite("Temp/"+ newFileNameHeader +"_dilate.png", dilate)

# Making Contours
print("Contouring...\n")
cnts = cv2.findContours(dilate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts = cnts[0] if len(cnts) == 2 else cnts[1]
cnts = sorted(cnts, key=lambda x: cv2.boundingRect(x)[0])
for c in cnts:
    x, y, w, h = cv2.boundingRect(c)
    # Edit values being compared to h and w here to alter how small bounding boxes can be accepted
    if h > 20 and w > 100:
        roi = image[y:y+h, x:x+w]
        #cv2.imwrite(f"roi/{newFileNameHeader}_{x}_{y}_roi.png", roi)
        cv2.rectangle(image, (x, y), (x+w, y+h), (36, 255, 12), 2)
        ocr_result = pytesseract.image_to_string(roi)
        print(f"{ocr_result}")
cv2.imwrite("Temp/"+ newFileNameHeader +"_bbox.png", image)
print("Done!\n")
