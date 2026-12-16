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

def size(x):
    size_row = np.size(x,axis=0)
    size_col = np.size(x,axis=1)
    
    
    return size_row,size_col  #output is turple

def clear_class(x):
    if (x == "Center"):
        return 0
    elif (x == "Edge-Loc"):
        return 1
    elif (x == "Edge-Ring"):
        return 2
    elif (x == "Loc"):
        return 3
    elif (x == "Random"):
        return 4
    elif (x == "Scratch"):
        return 5
    elif (x == "Near-full"):
        return 6
    elif (x == "none"):
        return 7
    
def clear_testtrain(x):
    if (x == "Training"):
        return 0
    elif (x == "Test"):
        return 1
    
    
    
def replace_arrays(x):
    if isinstance(x, np.ndarray):
        return 9
    else:
        return x
    
def cal_den(x):  #轉成密度特徵算法
    
    return 100 * (np.sum(x == 2) / np.size(x))


def regions(x):   #把晶圓圖分成13個部分(帶入並輸出)
    row = np.size(x,axis=0)
    col = np.size(x,axis=1)
    index_1 = np.arange(0,row,row // 5)
    index_2 = np.arange(0,col,col // 5)
    
    reg_1 = x[index_1[0] : index_1[1],:]
    reg_2 = x[:,index_2[4]]
    reg_3 = x[index_1[4],:]
    reg_4 = x[:,index_2[0] : index_2[1]]
    
    reg_5 = x[index_1[1] : index_1[2],index_2[1] : index_2[2]]
    reg_6 = x[index_1[1] : index_1[2],index_2[2] : index_2[3]]
    reg_7 = x[index_1[1] : index_1[2],index_2[3] : index_2[4]]
    reg_8 = x[index_1[2] : index_1[3],index_2[1] : index_2[2]]
    reg_9 = x[index_1[2] : index_1[3],index_2[2] : index_2[3]]
    reg_10 = x[index_1[2] : index_1[3],index_2[3] : index_2[4]]
    reg_11 = x[index_1[3] : index_1[4],index_2[1] : index_2[2]]
    reg_12 = x[index_1[3] : index_1[4],index_2[2] : index_2[3]]
    reg_13 = x[index_1[3] : index_1[4],index_2[3] : index_2[4]]
    
    array = []
    array = [cal_den(reg_1),cal_den(reg_2),cal_den(reg_3),cal_den(reg_4),cal_den(reg_5),cal_den(reg_6),cal_den(reg_7),
                   cal_den(reg_8),cal_den(reg_9),cal_den(reg_10),cal_den(reg_11),cal_den(reg_12),cal_den(reg_13)]
    
    
    return array


def change_zero_reg(img):   #把原本含有0,1的值變成全部都是0
    img[img == 1] = 0
    return img


def cubic_inter_mean(img):   #這個為三次插值
    theta = np.linspace(0.,180.,max(img.shape),endpoint=False)
    sinogram = radon(img,theta = theta,preserve_range=True)
    x_mean_row = np.mean(sinogram,axis = 1)
    x = np.linspace(1,x_mean_row.size,x_mean_row.size)
    y = x_mean_row
    f = interpolate.interp1d(x,y,kind='cubic')
    x_new = np.linspace(1,x_mean_row.size,20)
    y_new = f(x_new) / 100
    return y_new

def cublic_inter_std(img):
    theta = np.linspace(0.,180.,max(img.shape),endpoint=False)
    sinogram = radon(img,theta = theta,preserve_range=True)
    x_std_row = np.std(sinogram,axis=1)
    x = np.linspace(1,x_std_row.size,x_std_row.size)
    y = x_std_row
    f = interpolate.interp1d(x,y,kind='cubic')
    x_new = np.linspace(1,x_std_row.size,20)
    y_new = f(x_new) / 100
    
    return y_new


def cal_dist(img,x,y):  #距離計算
    dim0 = np.size(img,axis=0)
    dim1 = np.size(img,axis=1)
    dist = np.sqrt((x - dim0 / 2) ** 2 + (y - dim1 / 2) ** 2)
    return dist 


def fea_geom(img):
    norm_area = img.shape[0] * img.shape[1]
    norm_perimeter = np.sqrt((img.shape[0]) ** 2 + (img.shape[1] ** 2))
    
    img_labels = measure.label(img,connectivity=1,background=0)
    
    if (img_labels.max() == 0):
        img_labels[img_labels == 0] = 1
        no_region = 0
    else:
        info_region = stats.mode(img_labels[img_labels > 0],axis=None)
        no_region = info_region[0][0] - 1
        
    prop = measure.regionprops(img_labels)
    prop_area = prop[no_region].area / norm_area
    prop_perimeter = prop[no_region].perimeter / norm_perimeter
    
    prop_cent = prop[no_region].local_centroid
    prop_cent = cal_dist(img,prop_cent[0],prop_cent[1])
    
    prop_majaxis = prop[no_region].major_axis_length / norm_perimeter
    prop_minaxis = prop[no_region].minor_axis_length / norm_perimeter
    prop_ecc = prop[no_region].eccentricity
    prop_solidity = prop[no_region].solidity
    
    
    return prop_area,prop_perimeter,prop_majaxis,prop_minaxis,prop_ecc,prop_solidity



