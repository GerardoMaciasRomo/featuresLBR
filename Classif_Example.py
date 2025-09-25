#Importing Libraries
import tensorflow as tf
import keras
import matplotlib.pyplot as plt


import numpy as np
from numpy import genfromtxt
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score

from sklearn.multiclass import OneVsRestClassifier
from sklearn.feature_selection import VarianceThreshold

from Lib_LBP import LocalBinaryPattern, LBP_Feat, CreateX

def classif_MNIsT():

    #Loading Dataset
    tf.keras.datasets.mnist.load_data(path="mnist.npz")

    #Train Test Split
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    print(X_train.shape, y_train.shape, X_test.shape, y_test.shape )

    # Semilla para reproducibilidad
    np.random.seed(42)

    # Seleccionar aleatoriamente 1/4 de los índices
    train_indices = np.random.choice(len(X_train), size=len(X_train) // 20, replace=False)
    test_indices = np.random.choice(len(X_test), size=len(X_test) // 20, replace=False)

    x_train_quarter = X_train[train_indices]
    y_train_quarter = y_train[train_indices]

    x_test_quarter = X_test[test_indices]
    y_test_quarter = y_test[test_indices]

    print(x_train_quarter.shape, y_train_quarter.shape, x_test_quarter.shape, y_test_quarter.shape)

    #  APLANAR LAS IMÁGENES (DATA Shape)
    # Cambiar de (n, 28, 28) a (n, 784)
    n_train_samples = x_train_quarter.shape[0]
    n_test_samples = x_test_quarter.shape[0]

    x_train_flat = x_train_quarter.reshape(n_train_samples, -1)  # (n, 784)
    x_test_flat = x_test_quarter.reshape(n_test_samples, -1)  # (n, 784)

    print(f"Después de aplanar: X_train{x_train_flat.shape}, X_test{x_test_flat.shape}")

    # Training Model with Decision Tree
    clf = DecisionTreeClassifier(random_state=0)
    clf.fit(x_train_flat, y_train_quarter)  # Usar los datos aplanados
    y_predict = clf.predict(x_test_flat)  # Usar los datos aplanados

    # Métricas
    cm = confusion_matrix(y_test_quarter, y_predict)
    DT_F_Score = f1_score(y_test_quarter, y_predict, average='weighted')

    print("Matriz de confusión:")
    print(cm)
    print(f"\nF1-Score (weighted): {DT_F_Score:.4f}")

    print("\nReporte de clasificación completo:")
    print(classification_report(y_test_quarter, y_predict))

    return "Clasificación MNIST completada"






