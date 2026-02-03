# Image-processing
import torch
import torch.nn as nn


# =========================
# Double Convolution Block
# =========================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


# =========================
# U-Net Model
# =========================
class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()

        # Encoder
        self.down1 = DoubleConv(1, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.down3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.down4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(128, 64)

        # Output layer
        self.final = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):

        # Encoder
        d1 = self.down1(x)
        p1 = self.pool1(d1)

        d2 = self.down2(p1)
        p2 = self.pool2(d2)

        d3 = self.down3(p2)
        p3 = self.pool3(d3)

        d4 = self.down4(p3)
        p4 = self.pool4(d4)

        # Bottleneck
        bottleneck = self.bottleneck(p4)

        # Decoder
        up4 = self.up4(bottleneck)
        merge4 = torch.cat([up4, d4], dim=1)
        c4 = self.conv4(merge4)

        up3 = self.up3(c4)
        merge3 = torch.cat([up3, d3], dim=1)
        c3 = self.conv3(merge3)

        up2 = self.up2(c3)
        merge2 = torch.cat([up2, d2], dim=1)
        c2 = self.conv2(merge2)

        up1 = self.up1(c2)
        merge1 = torch.cat([up1, d1], dim=1)
        c1 = self.conv1(merge1)

        output = self.final(c1)

        return torch.sigmoid(output)

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =========================
# BASIC PREPROCESSING FUNCTIONS
# =========================

def resize_image_mask(image, mask, size=(256, 256)):
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return image, mask

def apply_clahe(image):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)

def denoise_image(image):
    return cv2.medianBlur(image, 3)

def normalize_image(image):
    return image.astype(np.float32) / 255.0

def binarize_mask(mask):
    mask = mask / 255.0
    mask = np.where(mask > 0.5, 1.0, 0.0)
    return mask.astype(np.float32)

def preprocess(image_path, mask_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Image not found: {image_path}")
    if mask is None:
        raise ValueError(f"Mask not found: {mask_path}")

    image, mask = resize_image_mask(image, mask)
    image = apply_clahe(image)
    image = denoise_image(image)

    image = normalize_image(image)
    mask = binarize_mask(mask)

    return image, mask


# =========================
# MAIN EXECUTION (STEP 6 FIXED)
# =========================

image_folder = "images"
mask_folder = "masks"

print("Running from:", os.getcwd())

if not os.path.exists(image_folder):
    print("Images folder not found!")
elif not os.path.exists(mask_folder):
    print("Masks folder not found!")
else:
    files = os.listdir(image_folder)

    if len(files) == 0:
        print("No images found in images folder!")
    else:
        filename = files[0]  # Automatically pick first image

        image_path = os.path.join(image_folder, filename)
        mask_path = os.path.join(mask_folder, filename)

        print("Using file:", filename)

        image, mask = preprocess(image_path, mask_path)

        print("Preprocessing successful.")

        # Show results
        plt.figure(figsize=(10, 4))

        plt.subplot(1, 3, 1)
        plt.title("Preprocessed Image")
        plt.imshow(image, cmap="gray")

        plt.subplot(1, 3, 2)
        plt.title("Mask")
        plt.imshow(mask, cmap="gray")

        plt.subplot(1, 3, 3)
        plt.title("Overlay")
        plt.imshow(image, cmap="gray")
        plt.imshow(mask, cmap="jet", alpha=0.5)

        plt.tight_layout()
        plt.show()
import torch
from model import UNet

model = UNet()

x = torch.randn((1, 1, 256, 256))  # batch=1, grayscale image
y = model(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)
