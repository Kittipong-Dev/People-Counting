import cv2

image_path = "frame.jpg"
img = cv2.imread(image_path)

points = []

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(points)

        cv2.circle(img, (x, y), 5, (0, 255, 0), -1)

        if len(points) > 1:
            cv2.line(img, points[-2], points[-1], (0, 255, 0), 2)

        cv2.imshow("select roi", img)

cv2.imshow("select roi", img)
cv2.setMouseCallback("select roi", mouse_callback)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Final points:")
print(points)