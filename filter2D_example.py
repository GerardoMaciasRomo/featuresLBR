import numpy as np

import cv2 as cv




if __name__ == "__main__":

    # Reading the image

    img = cv.imread("C:/Users/alber/OneDrive/Documentos/00_AgIntel2025/Verano2025/cracked_0066.jpg", cv.IMREAD_COLOR)


    kernel_x = np.array([[1, 0, -1]])
    kernel_y = np.array([[1],
                         [0],
                         [-1]])

    output_x = cv.filter2D(src=img, ddepth=-1, kernel=kernel_x)
    output_y = cv.filter2D(src=img, ddepth=-1, kernel=kernel_y)

    output_x = output_x.astype(np.float32)
    output_y = output_y.astype(np.float32)

    out_mag = np.sqrt(output_x**2 + output_y**2)
    out_mag_1 = cv.normalize(out_mag, None, 0, 255, cv.NORM_MINMAX)
    out_mag_1 = out_mag_1.astype(np.uint8)


    cv.imshow("Original", img)
    #cv.imshow("Convolved x", output_x)
    #cv.imshow("Convolved y", output_y)
    cv.imshow("MAg", out_mag_1)

    cv.waitKey()