import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
img_path="images/sample2.jpg"
OUTPUT_DIR = "outputs"
def load_image(path):
    img=cv2.imread(path)
    if img is None:
        print("Image not found")
        return None
    else:
        print("Image loaded successfully")
        return img

def preprocess_image(img,crop=False):
    resized=cv2.resize(img,(400,500))
    
    if crop:
        cropped=resized[50:300,50:400]
    else:
        cropped=resized
    normalized=cv2.normalize(cropped,None,0,255,cv2.NORM_MINMAX)
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.imshow(cv2.cvtColor(resized,cv2.COLOR_BGR2RGB))
    plt.title("Resized image")
    plt.subplot(1,3,2)
    plt.imshow(cv2.cvtColor(cropped,cv2.COLOR_BGR2RGB))
    plt.title("Cropped image")
    plt.subplot(1,3,3)
    plt.imshow(cv2.cvtColor(normalized,cv2.COLOR_BGR2RGB))
    plt.title("Normalized image")
    return normalized
def separate_channels(img):
    b,g,r=cv2.split(img)
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.imshow(r,cmap="gray")
    plt.title("Red Channel")
    plt.axis('off')
    plt.subplot(1,3,2)
    plt.imshow(g,cmap="gray")
    plt.title("Green Channel")
    plt.axis('off')
    plt.subplot(1,3,3)
    plt.imshow(b,cmap='gray')
    plt.title("Blue Channel")
    plt.axis('off')
    plt.show()
def grayscale(img):
    b=img[:,:,0]
    g=img[:,:,1]
    r=img[:,:,2]
    gray=0.299*r+0.587*g+0.114*b
    gray=gray.astype(np.uint8)
    plt.imshow(gray,cmap="gray")
    plt.title("Grayscale Image")
    plt.axis('off')
    plt.show()
    return gray

def hsv(img):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    h,s,v=cv2.split(hsv)
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.imshow(h,cmap="gray")
    plt.title("Hue")
    plt.subplot(1,3,2)
    plt.imshow(s,cmap="gray")
    plt.title("Saturation")
    plt.subplot(1,3,3)
    plt.imshow(v,cmap="gray")
    plt.title("Value")
    plt.show()
    return hsv
def extract_color(img,hsv,color):
    color_ranges={'green':([25,40,40],[95,255,255]),'blue':([90,100,100],[30,255,255]),'yellow':([20,100,100],[35,255,255])}
    if color=='red':
        lower1=np.array([0,100,100])
        upper1=np.array([10,255,255])
        lower2=np.array([170,100,100])
        upper2=np.array([179,255,255])
        mask1=cv2.inRange(hsv,lower1,upper1)
        mask2=cv2.inRange(hsv,lower2,upper2)
        mask=cv2.bitwise_or(mask1,mask2)
    elif color in color_ranges:
        lower,upper=color_ranges[color]
        lower=np.array(lower,dtype=np.uint8)
        upper=np.array(upper,dtype=np.uint8)
        mask=cv2.inRange(hsv,np.array(lower),np.array(upper))
    else:
        print("Color not suuported")
        return None
    extracted=cv2.bitwise_and(img,img,mask=mask)
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.imshow(mask,cmap="gray")
    plt.title("Color Mask")
    plt.subplot(1,2,2)
    plt.imshow(cv2.cvtColor(extracted,cv2.COLOR_BGR2RGB))
    plt.title("Extracted objects")
    plt.show()
    return extracted


     

def main():
    image=load_image(img_path)
    if image is None:
        return
    choice=input("Do you want to crop? (Y/N):").lower()
    if choice=='Y':
        preprocess_image(image,crop=True)
    else:
        preprocess_image(image,crop=False)
    separate_channels(image)
    gray_image=grayscale(image)
    hsv_image=hsv(image)
    color=input("Enter the color to extract:").lower()
    result=extract_color(image,hsv_image,color)
if __name__=="__main__":
    main()



    



