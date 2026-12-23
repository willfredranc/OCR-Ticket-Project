import pytesseract
import cv2
from ticket_templates import ticket_template_1
import ocr_engine

# Image File Data Settings
fileName = "test_ticket.jpg"
newFileNameHeader = "ticket_fixed_angle"
image = cv2.imread("data/" + fileName)
base_image = image.copy() 
# End Image File Data Settings

# Adjust rotation of image to straighten the contents of image
rotatedImage = ocr_engine.deskew(image)
cv2.imwrite("temp2/rotated_fixed.jpg", rotatedImage)

# Crop image to center and focus on ticket area of scan
#croppedImage = ocr_engine.cropTicket(rotatedImage)
#cv2.imwrite("temp2/ticket_cropped.png", croppedImage)

# Adding ticket bounding boxes
boundedImage = ocr_engine.addBoundingBoxes(rotatedImage,ticket_template_1) 
cv2.imwrite("temp2/"+ newFileNameHeader +"_bbox.png", boundedImage)

print("\nDone!\n")
