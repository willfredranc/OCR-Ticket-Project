import pytesseract
import cv2
from ticket_regions import ticket_regions
import ocr_engine

fileName = "test_ticket_2.jpg"
newFileNameHeader = "ticket_2"
image = cv2.imread("data/" + fileName)
base_image = image.copy()
image_h, image_w, image_d = image.shape

# Graying
# print("Graying...\n")
# gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# cv2.imwrite("temp/"+ newFileNameHeader +"_gray.png", gray)

# Gaussian Bluring
# 2nd varible (int, int) controls blur effect
# print("Bluring...\n")
# blur = cv2.GaussianBlur(gray, (7,7), 0)
# cv2.imwrite("temp/"+ newFileNameHeader +"_blur.png", blur)

# Creating Threshhold
# print("Threshing...\n")
# thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
# cv2.imwrite("temp/"+ newFileNameHeader +"_thresh.png", thresh)

# Constructing kernals
# getStructureElement([Shape-you-are-going-for], [bounds-of-shape-x,y] 
# print("Kernal shaping...\n")
# kernal = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 13))
# cv2.imwrite("temp/"+ newFileNameHeader +"_kernal.png", kernal)

# Dilating iamge
# print("Dilating...\n")
# dilate = cv2.dilate(thresh, kernal, iterations=1)
# cv2.imwrite("temp/"+ newFileNameHeader +"_dilate.png", dilate)

# Making Contours
# print("Contouring...\n")
#cnts = cv2.findContours(dilate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#cnts = cnts[0] if len(cnts) == 2 else cnts[1]
#cnts = sorted(cnts, key=lambda x: cv2.boundingRect(x)[0])

fixed = ocr_engine.deskew(image)
#getSkewAngle(fixed)
cv2.imwrite("temp2/rotated_fixed.jpg", fixed)

# Adding ticket bounding boxes
for item in ticket_regions:
    x1, y1, x2, y2 = ticket_regions[item]
    roi = image[int(y1*image_h):int(y2*image_h), int(x1*image_w):int(x2*image_w)]
    cv2.rectangle(image, (int(x1*image_w),int(y1*image_h)),(int(x2*image_w),int(y2*image_h)),(36,255,12), 2)
    ocr_result = pytesseract.image_to_string(roi)
    #print(f"{item},{ticket_regions[item][0]}")
    #print(ocr_result)

cv2.imwrite("temp/"+ newFileNameHeader +"_bbox.png", image)
print("\nDone!\n")
