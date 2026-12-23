# File: ocr_engine.py
# Author: William F. Ranc
#
# Helpful functions for assisting in more accurate OCR scans

import cv2
from matplotlib import pyplot
import numpy as np

def getSkewAngle(cvImage) -> float:
    newImage = cvImage.copy()
    gray = cv2.cvtColor(newImage, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(5, 10))
    dilate = cv2.dilate(thresh, kernel, iterations=1)

    contours, hierarchy = cv2.findContours(dilate, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key = cv2.contourArea, reverse = True)
    for c in contours:
        rect = cv2.boundingRect(c)
        x,y,w,h = rect
        cv2.rectangle(newImage, (x,y), (x*w, y*h), (0,255,0),2)

    largestContour = contours[0]
   # print(len(contours))
   # print(largestContour)
    minAreaRect = cv2.minAreaRect(largestContour)
    cv2.imwrite("temp2/boxes.jpg", newImage)

    angle = minAreaRect[-1]
    print(f"Angle: {angle}")
    if angle < -45:
        return angle + 90
    return angle * -1

# Rotate the image around its center
def rotateImage(cvImage, angle:float):
    newImage = cvImage.copy()
    (h, w) = newImage.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    newImage = cv2.warpAffine(newImage, M, (w, h), flags=cv2.INTER_CUBIC, borderMode = cv2.BORDER_REPLICATE)
    return newImage

# Deskew image
def deskew(cvImage):
    angle = getSkewAngle(cvImage)
    return rotateImage(cvImage, -1.0 * angle)

def cropTicket(ogImage):
    copyImage = ogImage.copy()
    

    height, width = copyImage.shape[:2]
    scale = 1000 / max(height, width)
    resized = cv2.resize(copyImage, None, fx=scale, fy=scale)
    cv2.imwrite("temp2/resized.jpg", resized)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    cv2.imwrite("temp2/edges.jpg", edges)
    kernal = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
    cv2.imwrite("temp2/kernal.jpg", kernal)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernal, iterations = 2)
    cv2.imwrite("temp2/closed.jpg", closed)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise ValueError("No document boundaries detected")

    # Find the largest contour
    largest = contours[0]
    largeNum = 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        roi = ogImage[y:y+h, x:x+w]
        area = h*w

        if (area >= largeNum):
            #print(area)
            largeNum = area
            largest = c
            cv2.imwrite(f"roi/largest_contour_{area}.jpg", roi)

    #cv2.imwrite("temp2/largest.jpg", largest)
    x, y, w, h = cv2.boundingRect(largest)
    cropped = copyImage[y:y+h, x:x+w]
    return cropped

def addBoundingBoxes(ogImage, template):
    image_h, image_w, image_d = ogImage.shape 

    for item in template:
        x1, y1, x2, y2 = template[item]
        roi = ogImage[int(y1*image_h):int(y2*image_h), int(x1*image_w):int(x2*image_w)]
        cv2.rectangle(ogImage, (int(x1*image_w),int(y1*image_h)),(int(x2*image_w),int(y2*image_h)),(36,255,12), 2)
    return ogImage
