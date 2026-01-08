import cv2
import numpy as np

image = cv2.imread(r"C:\Users\george\Desktop\python_open_cv\New folder\manycircles.jpg", 0)
params = cv2.SimpleBlobDetector_Params()
params.filterByArea = True
params.minArea = 50
params.filterByCircularity = True
params.minCircularity = 0.8
params.filterByConvexity = True
params.minConvexity = 0.2
params.filterByInertia = True
params.minInertiaRatio = 0.01

detector = cv2.SimpleBlobDetector_create(params)
keypoints = detector.detect(image)
blank = np.zeros((1, 1))
blobs = cv2.drawKeypoints(image, keypoints, blank, (0, 0, 255), cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
print("Number of Blobs", len(keypoints))
cv2.imshow("image with blobs", blobs)
cv2.waitKey(0)
cv2.DestroyAllWindows()










