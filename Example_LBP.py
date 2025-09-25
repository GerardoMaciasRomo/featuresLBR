import numpy as np
import pandas as pd
import cv2 as cv


from matplotlib import pyplot as plt
from skimage.feature import local_binary_pattern

def spiderman():
    img_arr = plt.imread('C:/Users/alber/OneDrive/Documentos/Classification_Example/images/spiderman.jpeg')
    img_arr = img_arr[:, :, 0]

    img_lbp_41 = local_binary_pattern(img_arr, 8, 1)
    img_lbp_41_ror = local_binary_pattern(img_arr, 4, 10, method='ror')
    img_lbp_41_uniform = local_binary_pattern(img_arr, 4, 10, method='uniform')
    img_lbp_41_nri_uniform = local_binary_pattern(img_arr, 4, 10, method='nri_uniform')


    # Crear una figura con 2 subgráficos
    plt.figure(figsize=(12, 12))

    # Mostrar imagen original
    plt.subplot(2, 3, 1)
    plt.imshow(img_arr, cmap='gray')
    plt.title('Imagen Original')
    plt.axis('off')

    # Mostrar imagen LBP
    plt.subplot(2, 3, 2)
    plt.imshow(img_lbp_41, cmap='gray')
    plt.title('LBP (P=4, R=1)')
    plt.axis('off')

    plt.subplot(2, 3, 3)
    plt.imshow(img_lbp_41_ror, cmap='gray')
    plt.title('LBP ror (P=4, R=1)')
    plt.axis('off')

    plt.subplot(2, 3, 4)
    plt.imshow(img_lbp_41_uniform, cmap='gray')
    plt.title('LBP uniform (P=4, R=1)', pad=2)
    plt.axis('off')

    plt.subplot(2, 3, 5)
    plt.imshow(img_lbp_41_uniform, cmap='gray')
    plt.title('LBP uniform nri uniform (P=4, R=1)', pad=0)
    plt.axis('off')

    # Ajustar espaciado y mostrar
    plt.tight_layout()
    plt.show()


    return print("Spiderman has been finished")