import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


import cv2 as cv



def sumhisto(image, dist=2):
    """
    Calculate Sum histogram
    :param image:
    :param dist:
    :return:
    """
    sum_histo = np.zeros(512, dtype=np.float32)

    for r in range(image.shape[0]):
        for c in range(image.shape[1] - dist):
            value = image[r, c] + image[r, c + dist]
            sum_histo[value] += 1

    return sum_histo / np.sum(sum_histo)


def diff_histo(image, dist=2):
    """
    Calculate Diff histogram
    :param image:
    :param dist:
    :return:
    """
    dif_histo = np.zeros(512, dtype=np.float32)

    for r in range(image.shape[0]):
        for c in range(image.shape[1] - dist):
            value = (image[r, c] - image[r, c + dist]) + 255
            dif_histo[value] += 1

    return dif_histo / np.sum(dif_histo)

def unser_features(sum_h, dif_h):
    """
    To compute the features
    :param sum_h:
    :param dif_h:
    :return:
    """
    entropy = 0
    homogeneity = 0

    dimension = len(sum_h)
    termino_sum = 0
    for i in range(dimension):
        termino_sum += sum_h[i] * np.log(sum_h[i] + 0.000001)

    termino_dif = 0
    for i in range(dimension):
        termino_dif += dif_h[i] * np.log(dif_h[i] + 0.000001)

    entropy = -1 * termino_sum - termino_dif


    for i in range(dimension):
        homogeneity += (1.0 / (1.0 + i**2)) * dif_h[i]


    return entropy, homogeneity


if __name__ == "__main__":


    img = cv.imread("C:/Users/alber/OneDrive/Documentos/00_AgIntel2025/Verano2025/cracked_0066.jpg", cv.IMREAD_GRAYSCALE)
    img = img.astype(np.int32)

    img2 = cv.imread("C:/Users/alber/OneDrive/Documentos/00_AgIntel2025/Verano2025/bubbly_0053.jpg",
                    cv.IMREAD_GRAYSCALE)
    img2 = img2.astype(np.int32)

    s_h = sumhisto(img, 21)
    d_h = diff_histo(img, 21)

    ent1, homo1 = unser_features(s_h, d_h)
    print("image 1: Entropy= ", ent1, " Homogeneity = ", homo1)

    s_h2 = sumhisto(img2, 21)
    d_h2 = diff_histo(img2, 21)

    ent2, homo2 = unser_features(s_h2, d_h2)
    print("image 2: Entropy= ", ent2, " Homogeneity = ", homo2)





    #img = img.astype(np.uint8)
    #cv.imshow("Image", img)
    #cv.waitKey()