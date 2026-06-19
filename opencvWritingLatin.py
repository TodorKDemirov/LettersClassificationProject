import cv2
import numpy as np
import tensorflow as tf

def prepare_image(canvas):
    contours, _ = cv2.findContours(
        canvas,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None

    contour = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(contour)

    letter = canvas[y:y+h, x:x+w]

    # Create square image
    size = max(w, h)
    square = np.zeros((size, size), dtype=np.uint8)

    x_offset = (size - w) // 2
    y_offset = (size - h) // 2

    square[y_offset:y_offset+h,
           x_offset:x_offset+w] = letter

    # Add padding
    square = cv2.copyMakeBorder(
        square,
        20, 20, 20, 20,
        cv2.BORDER_CONSTANT,
        value=0
    )

    # Resize to EMNIST dimensions
    img = cv2.resize(
        square,
        (28,28),
        interpolation=cv2.INTER_AREA
    )

    # Convert into raw EMNIST orientation
    img = cv2.flip(img, 1)
    img = cv2.rotate(
        img,
        cv2.ROTATE_90_COUNTERCLOCKWISE
    )

    img = tf.convert_to_tensor(img)
    img = img.numpy().reshape((1, 28, 28, 1)).astype("float32") / 255

    return img

model = tf.keras.models.load_model("latin_model.keras")
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Canvas settings
WIDTH = 600
HEIGHT = 600
BRUSH_SIZE = 10

canvas = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

drawing = False


def draw(event, x, y, flags, param):
    global drawing

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            cv2.circle(
                canvas,
                (x, y),
                BRUSH_SIZE,
                255,
                -1
            )

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False


cv2.namedWindow("Draw Letter")
cv2.setMouseCallback("Draw Letter", draw)

while True:

    display = canvas.copy()

    cv2.putText(
        display,
        "Draw | C=Clear | P=Predict | Q=Quit",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        150,
        2
    )

    cv2.imshow("Draw Letter", display)

    key = cv2.waitKey(1) & 0xFF

    # Clear
    if key == ord('c'):
        canvas[:] = 0

    # Save image
    elif key == ord('p'):
        img = prepare_image(canvas)

        if img is not None:
            prediction = model.predict(img, verbose=0)[0]
            index = np.argmax(prediction)

            print("Prediction:", letters[index])
            print("Confidence:", prediction[index])

    # Quit
    elif key == ord('q'):
        break

cv2.destroyAllWindows()