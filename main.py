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

def inspect_image(img):
    height,width,channels =img.shape
    print("Height:",height,"pixels")
    print("Width:",width,"pixels")
    print("No of channels:",channels)
    print("Data type:",img.dtype)
    print("Total array elements:",img.size)
    print("No of dimensions:",img.ndim)
    total_pixels=height*width
    print("Total no of pixels:",total_pixels)

def inspect_pixels(img,x,y):
    height,width=img.shape[:2]
    if not(0<=x<width and 0<=y<height):
        print("Invalid coordinates")
        return
    pixel_value=img[y,x]
    print("---pixel inspection---")
    print("Pixel Coordinates:",(x,y))
    print("Pixel intensity(BGR):",pixel_value)

def save_original(img):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    output_path=os.path.join(OUTPUT_DIR,'original_image.jpg')
    success = cv2.imwrite(output_path,img)
    if success:
        print("Original image saved at ",output_path)
    else:
        print("Unable to save original image")

def display_image(img):
    cv2.imshow("Original image:",img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    image=load_image(img_path)
    if image is None:
        return
    inspect_image(image)
    inspect_pixels(image,x=100,y=150)
    save_original(image)
    display_image(image)
if __name__=="__main__":
    main()



    



