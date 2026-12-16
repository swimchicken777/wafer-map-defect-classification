
import os
import numpy as np
import pandas as pd
import math

import tensorflow as tf
import keras
from keras import layers, Input, models
from keras.utils import layer_utils, to_categorical, plot_model
from keras.wrappers.scikit_learn import KerasClassifier 
from keras.preprocessing import image
from keras.utils.data_utils import get_file
from keras.applications.imagenet_utils import preprocess_input
from keras.utils.vis_utils import model_to_dot
from keras import regularizers, optimizers
from keras.layers import Dropout

from IPython.display import SVG
import matplotlib.pyplot as plt
from scipy import ndimage, misc

from keras import backend as K
K.clear_session()

from matplotlib import gridspec

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.utils.multiclass import unique_labels
import cv2


df = pd.read_pickle("WM811K.pkl")

df.info()

print(df)

waferMap_size = df["dieSize"]  #大小
waferMap_type = df["failureType"]  #種類  (共有8種,其中包含none)
waferMap_lotname = df["lotName"]  #WMSR(排序)
waferMap_trainTest = df["trainTestLabel"]  #訓練種類  (包含:train,test,null)
waferMap_index = df["waferIndex"]  #失敗類型(1~25)
waferMap_img = df["waferMap"]  #晶圓圖(0,1,2 組成)


def replace_arrays(x):
    if isinstance(x, np.ndarray):
        return 9
    else:
        return x
waferMap_trainTest = waferMap_trainTest.apply(replace_arrays)
waferMap_type = waferMap_type.apply(replace_arrays)

def size(x):
    size_row = np.size(x,axis=0)
    size_col = np.size(x,axis=1)
    
    
    return size_row,size_col  #output is turple

df["wafermap_size"] = df.waferMap.apply(size)   #圖形尺寸


df['failure_num'] = waferMap_type
df['trainTest_num'] = waferMap_trainTest

mapping_type = {'Center' : 0,'Donut' : 1,'Edge-Loc' : 2,'Edge-Ring' : 3,'Loc' : 4,'Random' : 5,'Scratch' : 6,'Near-full' : 7,'none' : 8}

mapping_train_test = {'Training' : 0,'Test' : 1}

df = df.replace({'failure_num':mapping_type, 'trainTest_num':mapping_train_test})



tol_wafers = df.shape[0]

print(df['failure_num'])

df_with_label = df[(df['failure_num'] >= 0 ) & (df['failure_num'] <= 8)]  #80萬筆資料中,有17萬張為錯誤晶圓資料,其餘為[0,0]==>正解
df_with_label = df_with_label.reset_index()
df_with_patter = df[(df['failure_num'] >= 0 ) & (df['failure_num'] <= 7)]  #去除none==> 類型
df_with_patter = df_with_patter.reset_index()
df_none_patter = df[(df['failure_num'] == 8)]  #只有none==>分辨不出來

print(df_with_label.shape[0])
print(df_with_patter.shape[0])
print(df_none_patter.shape[0])

print(df)

sub_df = df.loc[df["wafermap_size"] == (25, 27)]
sub_wafer = sub_df["waferMap"].values

print(sub_df)
print(sub_df.shape[0])
print(sub_wafer.shape[0])
print(sub_df["failureType"])

plt.imshow(sub_df["waferMap"][742518])

def replace_arrays_1(x):
    if isinstance(x, np.ndarray):
        return []
    else:
        return x

sub_df["failureType"] = sub_df["failureType"].apply(replace_arrays_1)
sub_df["trainTestLabel"] = sub_df["trainTestLabel"].apply(replace_arrays_1)

print(sub_df)

sw = np.ones((1, 25, 27))
label = list()

for i in range(len(sub_df)):
    if len(sub_df.iloc[i,:]["failureType"]) == 0:
        continue
    sw = np.concatenate((sw, sub_df.iloc[i,:]["waferMap"].reshape(1, 25, 27)))
    label.append(sub_df.iloc[i,:]["failureType"])
    
print(sw.shape[0])
print(label)



x1 = sw[1:]
x9 = np.pad(x1, ((0,0),(1,1),(0,0)), mode="constant", constant_values = (0,0))
y9 = np.array(label).reshape((-1,1))
print("x shape : {}, y shape : {}".format(x9.shape, y9.shape))

print(x9)
print(y9)

sub_df_2 = df.loc[df['wafermap_size'] == (26, 26)]
sub_wafer_2 = sub_df_2['waferMap'].values
print(sub_df_2)
print(sub_wafer_2)

def replace_arrays_1(x):
    if isinstance(x, np.ndarray):
        return []
    else:
        return x

sub_df_2["failureType"] = sub_df_2["failureType"].apply(replace_arrays_1)
sub_df_2["trainTestLabel"] = sub_df_2["trainTestLabel"].apply(replace_arrays_1)

print(sub_df_2)

sw_2 = np.ones((1, 26, 26))
label_2 = list()

for i in range(len(sub_df_2)):
    if len(sub_df_2.iloc[i,:]['failureType']) == 0:
        continue
    sw_2 = np.concatenate((sw_2, sub_df_2.iloc[i,:]['waferMap'].reshape(1, 26, 26)))
    label_2.append(sub_df_2.iloc[i,:]['failureType'])
    
z = sw_2[1:]
x3 = np.pad(z, ((0,0),(1,0),(1,0)), mode='constant', constant_values = (0,0))
y2 = np.array(label_2).reshape((-1,1))
print('x3 shape : {}, y2 shape : {}'.format(x3.shape, y2.shape))
print(y2)

sub_df_3 = df.loc[df['wafermap_size'] == (27, 25)]
sub_wafer_3 = sub_df_3['waferMap'].values

def replace_arrays_1(x):
    if isinstance(x, np.ndarray):
        return []
    else:
        return x

sub_df_3["failureType"] = sub_df_3["failureType"].apply(replace_arrays_1)
sub_df_3["trainTestLabel"] = sub_df_3["trainTestLabel"].apply(replace_arrays_1)

print(sub_df_3)

sw_3 = np.ones((1, 27, 25))
label_3= list()

for i in range(len(sub_df_3)):
    if len(sub_df_3.iloc[i,:]['failureType']) == 0:
        continue
    sw_3 = np.concatenate((sw_3, sub_df_3.iloc[i,:]['waferMap'].reshape(1, 27, 25)))
    label_3.append(sub_df_3.iloc[i,:]['failureType'])
    
z1 = sw_3[1:]
x5 = np.pad(z1, ((0,0),(0,0),(1,1)), mode='constant', constant_values = (0,0))
y3 = np.array(label_3).reshape((-1,1))


print(x5)
print(y3)
print(x5.shape[0])

x3 = np.concatenate((x3, x5[0:]))
y2 = np.concatenate((y2, y3))
x = np.concatenate((x9, x3[0:]))
y = np.concatenate((y9, y2))

print('x shape : {}, y shape : {}'.format(x.shape, y.shape))

print('Faulty case : {} '.format(y[0]))

total = np.unique(y)
for i in total :
    print('{} : {}'.format(i, len(y[y==i])))
    
none_idx = np.where(y=='none')[0][np.random.choice(len(np.where(y=='none')[0]), size=25000, replace=False)]

new_x = np.delete(x, none_idx, axis=0)
new_y = np.delete(y, none_idx, axis=0)


print(y)
print(none_idx)

print("y-long: ",new_y.shape[0])

for i in total:
    print('{} : {}'.format(i, len(new_y[new_y==i])))
  
x_train, x_test, y_train, y_test = train_test_split(new_x, new_y, test_size=0.2, random_state=24)

print("x-train: ",x_train.shape[0])
print("y-train: ",y_train.shape[0])
print("x-test: ",x_test.shape[0])
print("y-test: ",y_test.shape[0])

for i in total:
    print('{} : {}'.format(i, len(y_train[y_train==i])))
  
for i in total:
    print('{} : {}'.format(i, len(y_test[y_test==i])))
    

print(x_test)

x_test = x_test.reshape((-1, 27, 27, 1))
print(x_test[0])

one_hot_x_test = np.zeros((len(x_test), 27, 27, 3))

for i in range(len(x_test)):
    for j in range(27):
        for k in range(27):
            one_hot_x_test[i,j,k,int(x_test[i,j,k])] = 1

print(one_hot_x_test[0][0])
print(one_hot_x_test.shape)

print(one_hot_x_test.shape)

for i,j in enumerate(total):
    y_test[y_test==j] = i
print(y_test)

y_test = to_categorical(y_test)

print(y_test)

one_hot_x_train = np.zeros((len(x_train), 27, 27, 3))

for i in range(len(x_train)):
    for j in range(27):
        for k in range(27):
            one_hot_x_train[i,j,k,int(x_train[i,j,k])] = 1

print(one_hot_x_train[0][0])
print(one_hot_x_train.shape)

from keras.layers import Input, Add, Dense, Activation, ZeroPadding2D, BatchNormalization, Flatten, Conv2D, AveragePooling2D, MaxPooling2D, GlobalMaxPooling2D
from keras.initializers import glorot_uniform
import tensorflow as tf


def identity_block(X,f,filters,stage,block):
    conv_name_base = "res" + str(stage) + block + "_branch"
    bn_name_base = "bn" + str(stage) + block + "_branch"

    F1,F2,F3 = filters

    X_shortcut = X


    X = Conv2D(filters = F1,kernel_size = (1,1),strides = (1,1),padding = "valid",name = conv_name_base + "2a",kernel_initializer = glorot_uniform(seed = 0))(X)
    X = BatchNormalization(axis = 3,name = bn_name_base + "2a")(X)
    X = Activation("relu")(X)

    X = Conv2D(filters = F2,kernel_size = (f,f),strides = (1,1),padding = "same",name = conv_name_base + "2b",kernel_initializer = glorot_uniform(seed = 0))(X)
    X = BatchNormalization(axis = 3,name = bn_name_base + "2b")(X)
    X = Activation("relu")(X)

    X = Conv2D(filters = F3,kernel_size = (1,1),strides = (1,1),padding = "valid",name = conv_name_base + "2c",kernel_initializer = glorot_uniform(seed = 0))(X)
    X = BatchNormalization(axis = 3,name = bn_name_base + "2c")(X)

    X = layers.Add()([X,X_shortcut])
    X = Activation("relu")(X)

    return X


def convolutional_block(X,f,filters,stage,block,s = 2):

    conv_name_base = "res" + str(stage) + block + "_branch"
    bn_name_base = "bn" + str(stage) + block + "_branch"

    F1,F2,F3 = filters

    X_shortcut = X

    X = Conv2D(F1,(1,1),strides=(s,s),name = conv_name_base + "2a",kernel_initializer = glorot_uniform(seed = 0),padding="valid")(X)
    X = BatchNormalization(axis = 3,name = bn_name_base + "2a")(X)
    X = Activation("relu")(X)

    X = Conv2D(F2,(f,f),strides=(1,1),padding = "same",name = conv_name_base + "2b",kernel_initializer = glorot_uniform(seed = 0))(X)
    X = BatchNormalization(axis = 3,name = bn_name_base + "2b")(X)
    X = Activation("relu")(X)

    X = Conv2D(F3,(1,1),strides=(1,1),name = conv_name_base + "2c",kernel_initializer = glorot_uniform(seed = 0),padding="valid")(X)
    X = BatchNormalization(axis = 3,name = bn_name_base + "2c")(X)

    X_shortcut = Conv2D(F3,(1,1),strides=(s,s),name = conv_name_base + "1",kernel_initializer = glorot_uniform(seed = 0),padding="valid")(X_shortcut)
    X_shortcut = BatchNormalization(axis = 3,name = bn_name_base + "1")(X_shortcut)

    X = layers.Add()([X,X_shortcut])
    X = Activation("relu")(X)

    return X


def ResNet50(input_shape=(27,27,3),classes = 9):
    X_input = Input(input_shape)

    X = ZeroPadding2D((1,1))(X_input)

    X = Conv2D(64,(3,3),name = "conv1",kernel_initializer = glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis = 3,name = "bn_conv1")(X)
    X = Activation("relu")(X)
    X = MaxPooling2D((2,2))(X)

    X = convolutional_block(X,f = 3,filters = [32,32,128],stage = 2,block = "a",s = 1)
    X = identity_block(X,3,[32,32,128], stage = 2, block = "b")
    X = identity_block(X,3,[32,32,128], stage = 2, block = "c")

    X = convolutional_block(X,f = 3,filters = [64,64,256],stage = 3,block = "a",s = 2)
    X = identity_block(X,3,[64,64,256], stage = 3, block = "b")
    X = identity_block(X,3,[64,64,256], stage = 3, block = "c")
    X = identity_block(X,3,[64,64,256], stage = 3, block = "d")

    X = convolutional_block(X,f = 3,filters = [128,128,512],stage = 4,block = "a",s = 2)
    X = identity_block(X,3,[128,128,512], stage = 4, block = "b")
    X = identity_block(X,3,[128,128,512], stage = 4, block = "c")
    X = identity_block(X,3,[128,128,512], stage = 4, block = "d")
    X = identity_block(X,3,[128,128,512], stage = 4, block = "e")
    X = identity_block(X,3,[128,128,512], stage = 4, block = "f")

    X = convolutional_block(X,f = 3,filters = [256,256,1024],stage = 5,block = "a",s = 2)
    X = identity_block(X,3,[256,256,1024], stage = 5, block = "b")
    X = identity_block(X,3,[256,256,1024], stage = 5, block = "c")

    X = AveragePooling2D(pool_size = (2,2),name = "avg_pool")(X)  #平均池化

    X = Flatten()(X)
    X = Dense(classes,activation="softmax",name="fc" + str(classes),kernel_initializer = glorot_uniform(seed = 0))(X)

    model = models.Model(inputs = X_input,outputs = X,name = "ResNet50")

    return model

resnet50_model = ResNet50(input_shape = (27,27,3),classes = 9)
resnet50_model.compile(optimizer = optimizers.Adam(learning_rate=0.001),loss="categorical_crossentropy",metrics=["accuracy"])

print(one_hot_x_train)

one_hot_x_train = np.delete(one_hot_x_train,(0,0,0,0),1)

one_hot_x_train = np.delete(one_hot_x_train,(0,0,0,0),2)

one_hot_x_train = np.pad(one_hot_x_train, ((0,0),(1,0),(1,0),(0,0)), mode='constant', constant_values = (0,0))

print(one_hot_x_train.shape)

for i,j in enumerate(total):
    y_train[y_train==j] = i
print(y_train)
y_train = to_categorical(y_train)

history = resnet50_model.fit(one_hot_x_train,y_train,epochs=30,validation_batch_size=[one_hot_x_test,y_test],batch_size=600,shuffle=True)

