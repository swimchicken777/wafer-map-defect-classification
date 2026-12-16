import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import function as ft
from matplotlib import gridspec
import skimage

from skimage import measure
from skimage.transform import radon
from skimage.transform import probabilistic_hough_line
from skimage import measure
from scipy import interpolate
from scipy import stats

import theano

from theano import tensor as T
from sklearn.model_selection import train_test_split
from keras.utils import np_utils
from collections import Counter

from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsOneClassifier

import itertools
from sklearn.metrics import confusion_matrix

from matplotlib import gridspec


df = pd.read_pickle("WM811K.pkl")

#=========整理資料=========

waferMap_size = df["dieSize"]  #大小
waferMap_type = df["failureType"]  #種類  (共有8種,其中包含none)
waferMap_lotname = df["lotName"]  #WMSR(排序)
waferMap_trainTest = df["trainTestLabel"]  #訓練種類  (包含:train,test,null)
waferMap_index = df["waferIndex"]  #失敗類型(1~25)
waferMap_img = df["waferMap"]  #晶圓圖(0,1,2 組成)

df["wafermap_size"] = df.waferMap.apply(ft.size)   #圖形尺寸

#=========刪除錯誤資料===========

waferMap_trainTest = waferMap_trainTest.apply(ft.replace_arrays)
waferMap_type = waferMap_type.apply(ft.replace_arrays)

print(df)

#======================呈現途中的種類分布,以及針對錯誤資料去做分析篩選=====================

df['failure_num'] = waferMap_type
df['trainTest_num'] = waferMap_trainTest

mapping_type = {'Center' : 0,'Donut' : 1,'Edge-Loc' : 2,'Edge-Ring' : 3,'Loc' : 4,'Random' : 5,'Scratch' : 6,'Near-full' : 7,'none' : 8}

mapping_train_test = {'Training' : 0,'Test' : 1}

df = df.replace({'failure_num':mapping_type, 'trainTest_num':mapping_train_test})

tol_wafers = df.shape[0]

#print(tol_wafers)

df_with_label = df[(df['failure_num'] >= 0 ) & (df['failure_num'] <= 8)]  #80萬筆資料中,有17萬張為錯誤晶圓資料,其餘為[0,0]==>正解
df_with_label = df_with_label.reset_index()
df_with_patter = df[(df['failure_num'] >= 0 ) & (df['failure_num'] <= 7)]  #去除none==> 類型
df_with_patter = df_with_patter.reset_index()
df_none_patter = df[(df['failure_num'] == 8)]  #只有none==>分辨不出來

print("df_with_label = ",df_with_label.shape[0])
print("df_with_patter = ",df_with_patter.shape[0])
print("df_none_patter = ",df_none_patter.shape[0])

#print(df_with_patter)

df_with_patter_copy = df_with_patter.copy()
df_with_patter_copy['new_wafermap'] = df_with_patter_copy.waferMap.apply(ft.change_zero_reg)

df_with_patter_copy['fea_cub_mean'] = df_with_patter_copy.new_wafermap.apply(ft.cubic_inter_mean)
df_with_patter_copy['fea_cub_std'] = df_with_patter_copy.waferMap.apply(ft.cublic_inter_std)

#print(df_with_patter)


df_with_patter_copy['fea_geom'] = df_with_patter_copy.waferMap.apply(ft.fea_geom)

'''#噪聲處理,牽扯到幾何特徵，如面積、周長、長軸長度、短軸長度、堅固性和偏心率

x = [9,340,2,16,0,25,122,37]
labels2 = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Random','Scratch','Near-full']

fig, ax = plt.subplots(nrows = 2, ncols = 4, figsize=(20,10))
ax = ax.ravel(order='C')
for i in range(8):
    
    img = df_with_patter_copy.waferMap[x[i]]
    zero_img = np.zeros(img.shape)  #轉成0陣列
    
    img_labels = measure.label(img, connectivity=1, background=0)
    img_labels = img_labels - 1
    if (img_labels.max() == 0):
        no_region = 0
    else:
        info_region = stats.mode(img_labels[img_labels > -1],axis = None)
        no_region = info_region[0]
        
        
    zero_img[np.where(img_labels == no_region)] = 2
    ax[i].imshow(zero_img)
    ax[i].set_title(df_with_patter_copy.failureType[x[i]],fontsize = 10)
    ax[i].set_xticks([])
    
plt.tight_layout()
plt.show()


'''

print(df_with_patter_copy.fea_geom[340])

df_all = df_with_patter_copy.copy()
b = [df_all.fea_cub_mean[i] for i in range(df_all.shape[0])]
c = [df_all.fea_cub_std[i] for i in range(df_all.shape[0])]
d = [df_all.fea_geom[i] for i in range(df_all.shape[0])]

fea_all = np.concatenate((np.array(b),np.array(c),np.array(d)),axis=1)   #累加過後

label = [df_all.failure_num[i] for i in range(df_all.shape[0])]
label = np.array(label)


#資料分割

x = fea_all
y = label

x_train,x_test,y_train,y_test = train_test_split(x,y,random_state=42)
print("train :{}".format(Counter(y_train)))
print("train :{}".format(Counter(y_train)))


clf2 = OneVsOneClassifier(LinearSVC(random_state=42)).fit(x_test,y_train)
y_train_pred = clf2.predict(x_train)
y_test_pred = clf2.predict(x_test)

train_acc2 = np.sum(y_train == y_train_pred,axis = 0,dtype='float')

#建立模型

'''Radon-based  長條轉換

x = [9,340,2,16,0,25,122,37]
labels2 = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Random','Scratch','Near-full']

fig, ax = plt.subplots(nrows = 2, ncols = 4, figsize=(20,10))
ax = ax.ravel(order='C')
for i in range(8):
    ax[i].bar(np.linspace(1,20,20),df_with_patter_copy.fea_cub_mean[x[i]])
    ax[i].set_title(df_with_patter_copy.failureType[x[i]],fontsize = 10)
    ax[i].set_xticks([])
    ax[i].set_xlim([0,21])
    ax[i].set_ylim([0,1])
plt.tight_layout()
plt.show()


'''

''' radon圖形化
x = [9,340,2,16,0,25,122,37]
labels2 = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Random','Scratch','Near-full']

fig, ax = plt.subplots(nrows = 2, ncols = 4, figsize=(20,10))
ax = ax.ravel(order='C')
for i in range(8):
    img = df_with_patter_copy.waferMap[x[i]]
    
    #轉成radon圖形
    theta = np.linspace(0.,180.,max(img.shape),endpoint=False)
    sinogram = radon(img,theta=theta)
    
    ax[i].imshow(sinogram,cmap = plt.cm.hot,extent = (0,180,0,sinogram.shape[0]),aspect = 'auto')
    ax[i].set_title(df_with_patter.failureType[x[i]],fontsize = 15)
    ax[i].set_xticks([])
plt.tight_layout()
plt.show()

'''

'''  呈現出密度特徵(在8種特別圖形的強調性呈現)
x = [9,340,2,16,0,25,122,37]
labels2 = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Random','Scratch','Near-full']

fig, ax = plt.subplots(nrows = 2, ncols = 4, figsize=(20,10))
ax = ax.ravel(order='C')
for i in range(8):
    ax[i].bar(np.linspace(1,13,13),df_with_patter.cut_reg[x[i]])
    ax[i].set_title(df_with_patter.failureType[x[i]],fontsize = 15)
    ax[i].set_xticks([])
    ax[i].set_yticks([])
plt.tight_layout()
plt.show()


'''

'''呈現出100張有關於晶圓圖的樣子(位於25519張)

fig,ax = plt.subplots(nrows = 10,ncols = 10,figsize = (20,20))
ax = ax.ravel(order='C')

for i in range(100):
    img = df_with_patter.waferMap[i]
    ax[i].imshow(img)
    ax[i].set_title(df_with_patter.failureType[i][0][0],fontsize = 10)
    ax[i].set_xlabel(df_with_label.index[i],fontsize = 8)
    ax[i].set_xticks([])
    ax[i].set_yticks([])
plt.tight_layout()
plt.show()


'''

'''  在種類各十張中,選出最具有代表性的圖
x = [9,340,2,16,0,25,122,37]
labels2 = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Random','Scratch','Near-full']

fig, ax = plt.subplots(nrows = 2, ncols = 4, figsize=(20,10))
ax = ax.ravel(order='C')
for i in range(8):
    img = df_with_patter.waferMap[x[i]]
    ax[i].imshow(img)
    ax[i].set_title(df_with_patter.failureType[x[i]],fontsize = 24)
    ax[i].set_xticks([])
    ax[i].set_yticks([])
plt.tight_layout()
plt.show()

'''
   
'''#呈現出各10張有關於晶圓圖模式(位於25519張)
print(df_with_patter.failureType)

x = [0,1,2,3,4,5,6,7]
labels2 = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Random','Scratch','Near-full']

for i in x:
    fig, ax = plt.subplots(nrows = 1, ncols = 10, figsize=(18, 12))
    ax = ax.ravel(order='C')
    for j in [i]:
        img = df_with_patter.waferMap[df_with_patter.failureType==labels2[j]]
        for k in range(10):
            ax[k].imshow(img[img.index[k]])
            ax[k].set_title(df_with_patter.failureType[img.index[k]], fontsize=10)
            ax[k].set_xlabel(df_with_patter.index[img.index[k]], fontsize=10)
            ax[k].set_xticks([])
            ax[k].set_yticks([])
    plt.tight_layout()
    plt.show() 
   
'''

'''圖的呈現(主要只是表現出各個種類的數量分布)
fig = plt.figure(figsize=(20,4.5))
gs = gridspec.GridSpec(1,2,width_ratios=[1,2.5])
ax1 = plt.subplot(gs[0])
ax2 = plt.subplot(gs[1])

no_label = tol_wafers - df_with_label.shape[0]  #排除可被錯誤標記的資料==>正確晶圓資料

ax1.pie([no_label,df_with_patter.shape[0],df_none_patter.shape[0]], explode=(0.1,0,0), labels=['no-label','label && pattern','label && non-pattern'], colors=['silver', 'orange', 'gold'], autopct='%1.1f%%', shadow=True, startangle=140)

uni_patter = np.unique(df_with_patter.failure_num , return_counts=True)

labels2 = ['','Center','Donut','Edge-Loc','Edge-Ring','Loc','Random','Scratch','Near-full']
ax2.bar(uni_patter[0],uni_patter[1] / df_with_patter.shape[0],color='gold', align='center', alpha=0.9)
ax2.set_title("failure type frequency")
ax2.set_ylabel("% of pattern wafers")
ax2.set_xticklabels(labels2)

plt.show()

'''

''' 圖形處理並檢視
print("max = ",max(df.wafermap_size))
print("min = ",min(df.wafermap_size))
'''

'''  呈現index在長條圖上的數量
print(waferMap_index = df["waferIndex"])

uni_index = np.unique(waferMap_index,return_counts=True)
plt.bar(uni_index[0],uni_index[1],color="gold",align="center")
plt.title("wafer index")
plt.xlabel("xlabel #")
plt.ylabel("frequent")
plt.xlim(0.26)
plt.ylim(30000,40000)
plt.show()
'''

'''  基本圖形輸出
#print(waferMap_img[0])  ==> 針對在晶圓中pattern  去描述他的2維矩陣
#plt.imshow(waferMap_img[0])
#plt.show()
'''
