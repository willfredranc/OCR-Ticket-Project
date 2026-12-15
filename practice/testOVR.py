# Git hub: https://github.com/willfredranc/OCR-Ticket-Project
# Owner: William F. Ranc

import pytesseract
import cv2

fileName = "index.JPG"
newFileNameHeader = "index"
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
kernal = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 13))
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

results = []
for c in cnts:
    x, y, w, h = cv2.boundingRect(c)
    # Edit values being compared to h and w here to alter how small bounding boxes can be accepted
    if h > 200 and w > 20:
        roi = image[y:y+h, x:x+w]
        #cv2.imwrite(f"roi/{newFileNameHeader}_{x}_{y}_roi.png", roi)
        cv2.rectangle(image, (x, y), (x+w, y+h), (36, 255, 12), 2)
        ocr_result = pytesseract.image_to_string(roi)
        ocr_result = ocr_result.split("\n")
        # This loop is taking the chuncks of text and seperateing them line by line
        # Then grabbing the first word of each line
        for item in ocr_result:
            results.append(item)
cv2.imwrite("Temp/"+ newFileNameHeader +"_bbox.png", image)

#print(results)

# Purpose of this loop is iterating through each section of text and 
# manipulating the text to only get the text we want.
# What algorithm can be made to best grab the text you are looking for?
entities = []
for item in results:
    item = item.strip().replace("\n", "")
    item = item.split(" ")[0]
    if len(item) > 2 and item[0] == 'A' and "-" not in item:
        item = item.split(".")[0].replace(",", "").replace(";", "")
        entities.append(item)
entities = list(set(entities))
entities.sort()
print(entities)

print("\nDone!\n")
