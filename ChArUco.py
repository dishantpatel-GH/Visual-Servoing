import cv2
from cv2 import aruco
import numpy as np
from PIL import Image

# 1. Define standard A4 dimensions at 300 DPI
DPI = 300
MM_TO_INCH = 1 / 25.4
a4_width_px = int(210 * MM_TO_INCH * DPI)
a4_height_px = int(297 * MM_TO_INCH * DPI)

# 2. Calculate the exact pixel size of a 15mm square at 300 DPI
square_px = int(15 * MM_TO_INCH * DPI)
board_width_px = 7 * square_px
board_height_px = 5 * square_px

# 3. Generate the 7x5 board
dictionary = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
board = aruco.CharucoBoard((7, 5), 0.015, 0.011, dictionary)
board_img = board.generateImage((board_width_px, board_height_px), marginSize=0)

# 4. Create a blank white A4 canvas
a4_canvas = np.ones((a4_height_px, a4_width_px), dtype=np.uint8) * 255

# 5. Paste the board perfectly in the center of the A4 canvas
x_offset = (a4_width_px - board_width_px) // 2
y_offset = (a4_height_px - board_height_px) // 2
a4_canvas[y_offset:y_offset+board_height_px, x_offset:x_offset+board_width_px] = board_img

# 6. Convert to PIL Image and save as a physical PDF
pil_image = Image.fromarray(a4_canvas)
pil_image.save("charuco_A4_15mm.pdf", "PDF", resolution=300.0)
print("Generated PDF: charuco_A4_15mm.pdf")