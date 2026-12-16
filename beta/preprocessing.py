import pytesseract
import cv2
from ticket_regions import ticket_regions
import ocr_engine

# Image File Data Settings
fileName = "test_ticket.jpg"
newFileNameHeader = "ticket_fixed_angle"
image = cv2.imread("data/" + fileName)
base_image = image.copy()
image_h, image_w, image_d = image.shape 
# End Image File Data Settings

# Adjust rotation of image to straighten the contents of image
fixedImage = ocr_engine.deskew(image)
cv2.imwrite("temp2/rotated_fixed.jpg", fixedImage)

# Crop image to center and focus on ticket area of scan


# Adding ticket bounding boxes
for item in ticket_regions:
    x1, y1, x2, y2 = ticket_regions[item]
    roi = fixedImage[int(y1*image_h):int(y2*image_h), int(x1*image_w):int(x2*image_w)]
    cv2.rectangle(fixedImage, (int(x1*image_w),int(y1*image_h)),(int(x2*image_w),int(y2*image_h)),(36,255,12), 2)
    #ocr_result = pytesseract.image_to_string(roi)
    #print(f"{item},{ticket_regions[item][0]}")
    #print(ocr_result)

cv2.imwrite("temp/"+ newFileNameHeader +"_bbox.png", fixedImage)
print("\nDone!\n")
