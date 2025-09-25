import numpy as np


#Local Binary Pattern
def LocalBinaryPattern(img1):

    result1 = np.zeros((img1.shape[0], img1.shape[1]))

    for i in range(1, img1.shape[0]-1):
        for j in range(1, img1.shape[1]-1):
            val = [0]*8
            val[0] = img1[i, j-1]>img1[i,j]
            val[1] = img1[i-1, j-1]>img1[i,j]
            val[2] = img1[i-1, j]>img1[i,j]

            val[3] = img1[i - 1, j + 1] > img1[i, j]
            val[4] = img1[i, j + 1] > img1[i, j]
            val[5] = img1[i + 1, j + 1] > img1[i, j]
            val[6] = img1[i + 1, j] > img1[i, j]
            val[7] = img1[i + 1, j - 1] > img1[i, j]
            sum1 = 0
            for k in range(8):
                sum1 += val[k] * (2 ** k)

            result1[i, j] = sum1

    return result1


def LBP_Feat(LBP_image):

    feat= [0]*256
    num, count1 = np.unique(LBP_image, return_counts=True)

    LBP_Features1 = dict(zip(num, count1))

    for i in range(256):
        if i in LBP_Features1:
            feat[i]= LBP_Features1[i]
        else:
            feat[i]= 0

    return feat


#Applying Local Binary Pattern on X_train and X_test
def CreateX(X_images):
    X = np.zeros((1, 256))
    for i in range(X_images.shape[0]):
        image1 = X_images[i, :, :]

        LBP_image = LocalBinaryPattern(image1)

        feat = LBP_Feat(LBP_image)
        feat1 = np.reshape(feat, (1, 256))

        X = np.vstack((X, feat1))

        if(i%100 == 0):
            print('Iteration ',i)

        X= X[1:,:]

    return (X)
