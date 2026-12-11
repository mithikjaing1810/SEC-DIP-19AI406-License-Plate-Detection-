# License Plate Detection using OpenCV and Haar Cascade Classifier
### Name : Mithik jain G
### Register Number: 212224240087


## Aim
To implement a License Plate Detection system using OpenCV and Haar Cascade Classifier, draw bounding boxes, crop the detected region, and blur the license plate to improve privacy. The detection accuracy is improved by tuning Haar Cascade parameters.

## Software Used
Python 3.7 or above
OpenCV (opencv-python)
NumPy
Matplotlib
Jupyter Notebook (Anaconda)
Haar Cascade File: haarcascade_russian_plate_number.xml

## Algorithm
Import necessary libraries such as OpenCV and Matplotlib
Read the input vehicle image
Convert the original image to grayscale for faster computation
Load the Haar Cascade classifier for license plate detection
Detect license plate using detectMultiScale function
Draw rectangle around detected area
Crop the detected region using numpy slicing with (x, y, w, h) values
Apply median blurring on the cropped region
Replace the original region with blurred version
Display final result using Matplotlib

## Program
```

import cv2
import matplotlib.pyplot as plt

def display(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10,6))
    plt.imshow(img_rgb)
    plt.axis('off')

img = cv2.imread("DATA/car_plate.jpg")
plate_cascade = cv2.CascadeClassifier("DATA/haarcascades/haarcascade_russian_plate_number.xml")

def detect_and_blur_plate(img):
    img_copy = img.copy()
    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)
    plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

    for (x, y, w, h) in plates:
        roi = img_copy[y:y+h, x:x+w]
        blurred_roi = cv2.medianBlur(roi, 15)
        img_copy[y:y+h, x:x+w] = blurred_roi

    return img_copy

result = detect_and_blur_plate(img)
display(result)

```

## Output 

<img width="666" height="355" alt="656288105-23878f34-163d-4828-a3fc-b498aa1f8d16" src="https://github.com/user-attachments/assets/456ea504-175f-4602-8571-9e2b53528e50" />

<img width="657" height="298" alt="656288228-65b9d35e-c69c-4ac2-8597-e0575662e795" src="https://github.com/user-attachments/assets/b79a9367-9ab4-4557-8a42-c4694d1bb754" />

<img width="710" height="328" alt="656288399-de27213b-4fc5-46cd-b942-d60b8adf4193" src="https://github.com/user-attachments/assets/018b697a-a9e9-434b-ac14-a55fba13c529" />


## Modification Done
Parameter tuning was performed by adjusting scaleFactor and minNeighbors values in detectMultiScale to improve accuracy and reduce false detections. Median blur was applied to protect license plate information.

## Result
The License Plate Detection system was successfully implemented using OpenCV and Haar Cascade. The detected license plate region was blurred using median filtering. The modified values improved overall detection performance and output quality.

## Conclusion
This workshop demonstrates how classical computer vision methods like Haar Cascades can be used for real-time applications such as automated toll systems, smart parking, and traffic surveillance. Proper preprocessing and parameter tuning significantly improve detection results.


