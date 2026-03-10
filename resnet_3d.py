
# Import Libraries
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset, random_split
import matplotlib.pyplot as plt
from IPython import display
display.set_matplotlib_formats('svg')
import os
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from collections import defaultdict
from PIL import Image

print("INFORMAÇÕES DESTA EXECUÇÃO:\n")

train_pct, valid_pct = 0.6, 0.2  # e.g., 60% train, 20% validation, 20% test
batchsize = 1  # Batch size is now 1 because each batch will have 91 slices from the same patient

# PARA UTILIZAR GPU
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(device)

# -----IMPORTANDO BASE DE DADOS-----
data_path = '/home/lucas.voelcker/TCC/ResNet18_Input_Completo' # caminho da base de dados no LAD
#data_path = 'C:/Users/lucas/OneDrive/Área de Trabalho/PUCRS/TCC/Alzheimer/BasesDeDados/ResNet18_Input_Completo'

# Organize data into a dictionary where each key is a patient ID and the value is a list of paths to their images
patients = defaultdict(list)


# Iterate over the three folders (AD, CN, and MCI)
for label in ["AD", "CN", "MCI"]:
    for filename in os.listdir(os.path.join(data_path, label)):
        # Split filename to extract patient_id and exam_id
        parts = filename.split('_')
        patient_id = '_'.join(parts[:-3])  # Join all parts except the last 3
        exam_id = parts[-3].split('-')[-1]  # Get the exam id from the third last part
        patients[(patient_id, exam_id)].append(os.path.join(data_path, label, filename))

# The rest of the code remains unchanged...


# Sort the images for each patient's exam so they are in the correct order
for patient_exam in patients.keys():
    patients[patient_exam].sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))

# Split the patients into training, validation, and test sets
def split_patients(patient_dict, train_pct, valid_pct):
    patient_list = list(patient_dict.keys())
    train_size = int(train_pct * len(patient_list))
    valid_size = int(valid_pct * len(patient_list))
    test_size = len(patient_list) - train_size - valid_size
    train_patients, valid_test_patients = random_split(patient_list, [train_size, valid_size + test_size])
    valid_patients, test_patients = random_split(valid_test_patients, [valid_size, test_size])
    return train_patients, valid_patients, test_patients

train_patients, valid_patients, test_patients = split_patients(patients, train_pct, valid_pct)

# Assuming 0 for CN, 1 for AD, and 2 for MCI
def get_label_from_path(image_path):
    if "CN" in image_path:
        return 0
    elif "AD" in image_path:
        return 1
    else:  # MCI
        return 2

# Create a PyTorch custom dataset that handles 91 slices as a single unit
import logging

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, patient_list):
        self.patient_list = patient_list

    def __len__(self):
        return len(self.patient_list)

    def __getitem__(self, idx):
        patient_exam = self.patient_list[idx]
        images = []

        for img_path in patients[patient_exam]:
            try:
                image = Image.open(img_path).convert("L")  # Convert to grayscale
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                ])
                transformed_image = transform(image)
                images.append(transformed_image)
            except Exception as e:
                logging.error(f"Error processing image {img_path}: {e}")
                continue

        # Check if the number of images is correct (91 in this case)
        if len(images) != 91:
            logging.warning(f"Patient exam {patient_exam} does not have 91 images, but {len(images)} images.")
            # Handle this case as needed, e.g., skip this batch or use default data

        # Stack the images
        try:
            stack = torch.stack(images, dim=0)
            stack = stack.squeeze(1)
        except Exception as e:
            logging.error(f"Error stacking images for patient exam {patient_exam}: {e}")
            # Handle this error as needed

        label = get_label_from_path(patients[patient_exam][0])
        return stack, label

    

# Create DataLoaders for each set
train_data = CustomDataset(train_patients)
valid_data = CustomDataset(valid_patients)
test_data = CustomDataset(test_patients)

train_loader = DataLoader(train_data, batch_size=batchsize, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=batchsize)
test_loader = DataLoader(test_data, batch_size=batchsize)


import torch.nn as nn
import torchvision.models as models

# Load ResNet18
resnet18 = models.resnet18(pretrained=True)  # load a pretrained version
num_ftrs = resnet18.fc.in_features

# Change the final layer to match your binary classification problem
resnet18.fc = nn.Linear(num_ftrs, 3)  # 3 classes: AD, CN, MCI

#"""

# Modify the first convolutional layer
# The new conv1 layer will have 91 input channels and the same output channels (64)
# The kernel size, stride, padding, and bias will remain the same
resnet18.conv1 = nn.Conv2d(91, 64, kernel_size=7, stride=2, padding=3, bias=False)

# Initialize the weights for the new conv1 layer
# Here you can use a method like xavier initialization or simply copy the weights from one of the channels and repeat it
# For example, let's repeat the weights of the original first channel
original_weights = resnet18.conv1.weight.data.clone()
new_weights = original_weights.repeat(1, 91//3, 1, 1)[:,:91,:,:]
resnet18.conv1.weight.data = new_weights


# Define the adaptation layer to reduce the 91 input channels to 64 output channels
adaptation_layer = nn.Conv2d(91, 64, kernel_size=1, stride=1, bias=False)

# Initialize the weights of the adaptation layer using Kaiming (He) initialization
nn.init.kaiming_normal_(adaptation_layer.weight, mode='fan_out', nonlinearity='relu')

# Replace the first few layers with a new Sequential model that includes the adaptation layer right after the modified conv1
resnet18.features = nn.Sequential(
    adaptation_layer,  # Adaptation layer right after the modified conv1
    resnet18.conv1,
    resnet18.bn1,
    nn.ReLU(inplace=True),
    nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
)

resnet18 = resnet18.to(device)

import torch
from torch import nn, optim

# Assuming you have already modified your ResNet-18 model
# and it is named 'resnet18'.

# Define your loss function
criterion = nn.CrossEntropyLoss()

# Define your optimizer
#optimizer = optim.Adam(resnet18.parameters(), lr=0.001)
optimizer = optim.SGD(resnet18.parameters(), lr=0.001, momentum=0.9) # igual ao do artigo base

# Define the number of epochs
num_epochs = 30

print("\n\n----A rede neural está pronta para treinar o modelo----\n\n")

# Training and validation loop
for epoch in range(num_epochs):
    # Training phase
    resnet18.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    for i, data in enumerate(train_loader):
        inputs, labels = data[0].to(device), data[1].to(device)
        optimizer.zero_grad()
        outputs = resnet18(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        # Get the predictions from the maximum value
        _, predicted = torch.max(outputs.data, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

    # Calculate training loss and accuracy
    training_loss = running_loss / len(train_loader)
    training_accuracy = correct_predictions / total_predictions * 100
    
    # Print training loss and accuracy
    print(f'Epoch {epoch+1}, Training loss: {training_loss:.4f}, Training accuracy: {training_accuracy:.2f}%')
    
    # Validation phase
    resnet18.eval()
    val_running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data in valid_loader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = resnet18(images)
            loss = criterion(outputs, labels)
            val_running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    # Print validation results
    val_loss = val_running_loss / len(valid_loader)
    val_accuracy = correct / total * 100
    print(f'Epoch {epoch+1}, Validation loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.2f}%')

print('Finished Training')


# Test phase
resnet18.eval()  # Set the model to evaluation mode
test_running_loss = 0.0
correct = 0
total = 0

# No gradient updates needed for testing
with torch.no_grad():
    for data in test_loader:
        images, labels = data[0].to(device), data[1].to(device)  # Move images and labels to GPU
        outputs = resnet18(images)
        loss = criterion(outputs, labels)
        test_running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

# Calculate and print test results
test_loss = test_running_loss / len(test_loader)
test_accuracy = correct / total * 100
print(f'Test loss: {test_loss:.4f}, Test accuracy: {test_accuracy:.2f}%')


# Assuming class labels are: 0 for CN, 1 for AD, and 2 for MCI
num_classes = 3
confusion_matrix = torch.zeros(num_classes, num_classes)

# Iterate over test data to fill the confusion matrix
for data in test_loader:
    images, labels = data[0].to(device), data[1].to(device)
    outputs = resnet18(images)
    _, predictions = torch.max(outputs, 1)
    for t, p in zip(labels.view(-1), predictions.view(-1)):
        confusion_matrix[t.long(), p.long()] += 1

# Calculating TP, FN, TN, FP for each class
TP = confusion_matrix.diag()
for c in range(num_classes):
    idx = torch.ones(num_classes).byte()
    idx[c] = 0
    # All non-class elements
    TN = confusion_matrix[idx.nonzero()[:,None], idx.nonzero()].sum()
    FP = confusion_matrix[c, idx].sum()
    FN = confusion_matrix[idx, c].sum()

    TPR = TP[c] / (TP[c] + FN)  # True Positive Rate
    TNR = TN / (TN + FP)        # True Negative Rate
    FPR = FP / (FP + TN)        # False Positive Rate
    FNR = FN / (FN + TP[c])     # False Negative Rate

    print(f"Class {c} - True Positive Rate: {TPR:.2f}, True Negative Rate: {TNR:.2f}, False Positive Rate: {FPR:.2f}, False Negative Rate: {FNR:.2f}")
