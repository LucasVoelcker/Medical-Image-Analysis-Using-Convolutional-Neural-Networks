# Import Libraries
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader,Subset,random_split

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

mish = 0
train_pct, valid_pct = 0.6, 0.2  # e.g., 60% train, 20% validation, 20% test
batchsize = 273
n_splits = 3
num_epochs = 10

print("Classes: AD, CN")
print("mish = " + str(mish))
print("train_pct, valid_pct = " + str(train_pct) + ", " + str(valid_pct))
print("batchsize = " + str(batchsize))
print("n_splits" + str(n_splits))
print("num_epochs" + str(num_epochs))
print("optimizer: SGD")

print()

# ------------------------------------------------------------------------------------------------------------

# PARA UTILIZAR GPU

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(device)

# ------------------------------------------------------------------------------------------------------------

# -----IMPORTANDO BASE DE DADOS-----

#data_path = '/content/drive/MyDrive/2023/TCC/Alzheimer/Códigos/Dataset_PrimeiraParte' # caminho da base de dados no Google Drive
data_path = '/home/lucas.voelcker/TCC/ResNet18_Input_Completo' # caminho da base de dados no LAD

# Step 1: Organize data
patients = defaultdict(list)

# Iterate over the three folders (AD, CN, and MCI)
for label in ["AD", "CN"]:
    for filename in os.listdir(os.path.join(data_path, label)):
        patient_id = filename.split(f"_{label}")[0]
        patients[patient_id].append(os.path.join(data_path, label, filename))

# Convert dictionary values to list (AD, CN, and MCI patients lists)
ad_patients = [key for key, values in patients.items() if any("AD" in value for value in values)]
cn_patients = [key for key, values in patients.items() if any("CN" in value for value in values)]
#mci_patients = [key for key, values in patients.items() if any("MCI" in value for value in values)]

# Step 2: Split data
#train_pct, valid_pct = 0.8, 0.1  # e.g., 70% train, 15% validation, 15% test # declarado no inicio

# For AD patients
ad_train_size = int(train_pct * len(ad_patients))
ad_valid_size = int(valid_pct * len(ad_patients))
ad_test_size = len(ad_patients) - ad_train_size - ad_valid_size
ad_train_patients, ad_valid_patients, ad_test_patients = random_split(ad_patients, [ad_train_size, ad_valid_size, ad_test_size])

# For CN patients
cn_train_size = int(train_pct * len(cn_patients))
cn_valid_size = int(valid_pct * len(cn_patients))
cn_test_size = len(cn_patients) - cn_train_size - cn_valid_size
cn_train_patients, cn_valid_patients, cn_test_patients = random_split(cn_patients, [cn_train_size, cn_valid_size, cn_test_size])

print("\nTamanho dos dados:\n")
print("ad_train_size: " + str(ad_train_size))
print("ad_valid_size: " + str(ad_valid_size))
print("ad_test_size: " + str(ad_test_size))
print("cn_train_size: " + str(cn_train_size))
print("cn_valid_size: " + str(cn_valid_size))
print("cn_test_size: " + str(cn_test_size))

print("\n-----\n\n")

# For MCI patients
#mci_train_size = int(train_pct * len(mci_patients))
#mci_valid_size = int(valid_pct * len(mci_patients))
#mci_test_size = len(mci_patients) - mci_train_size - mci_valid_size
#mci_train_patients, mci_valid_patients, mci_test_patients = random_split(mci_patients, [mci_train_size, mci_valid_size, mci_test_size])

# Assuming 0 for CN, 1 for AD, and 2 for MCI
def get_label_from_path(image_path):
    if "CN" in image_path:
        return 0
    else: #AD
        return 1


# Create a PyTorch custom dataset
class CustomDataset:
    def __init__(self, patient_list):
        self.file_list = []
        for patient in patient_list:
            self.file_list.extend(patients[patient])

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        image_path = self.file_list[idx]
        # Get filename and patient ID
        filename = os.path.basename(image_path)
        #patient_id = filename.split('_')[0]
        patient_id = filename[:10]
        # Assuming you are using PIL to open and torchvision transforms
        image = Image.open(image_path).convert("RGB")
        transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        image = transform(image)
        label = get_label_from_path(image_path)
        return image, label, filename, patient_id

    def get_image_by_filename(self, filename):
        image_path = None
        for f in self.file_list:
            if filename in f:
                image_path = f
                break
        if image_path:
            image = Image.open(image_path).convert("RGB")
            transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
            image = transform(image)
            label = get_label_from_path(image_path)
            return image, label
        else:
            print("Filename not found in the dataset.")
            return None

# Create DataLoaders
#train_data = CustomDataset(ad_train_patients + cn_train_patients)
#valid_data = CustomDataset(ad_valid_patients + cn_valid_patients)
test_data = CustomDataset(ad_test_patients + cn_test_patients)

#batchsize = 91 # declarado no inicio
#train_loader = DataLoader(train_data, batch_size=batchsize, shuffle=True)
#valid_loader = DataLoader(valid_data, batch_size=batchsize)
test_loader = DataLoader(test_data, batch_size=batchsize)


# APLICANDO A TRANSFORMAÇÃO 
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Now, you can use these loaders to train/validate/test your ResNet18 model.

# ------------------------------------------------------------------------------------------------------------

# APLICANDO K-FOLD

from sklearn.model_selection import KFold

# Combine the test and validation datasets
combined_data = CustomDataset(ad_valid_patients + cn_valid_patients + ad_train_patients + cn_train_patients)

# Number of splits
#n_splits = 5 # declarado no inicio

# Initialize KFold
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
print("\n\nKFOLD: \n")
count = 0
# Iterate over each fold
for train_idx, valid_idx in kf.split(combined_data):
    print("\n\n\nCOMEÇANDO\n")
    print("Iteração: " + str(count))
    count = count + 1
    # Create Subset of data for this fold's train and validation
    train_subset = Subset(combined_data, train_idx)
    valid_subset = Subset(combined_data, valid_idx)
    print("Tamanho do group de treino: " + str(len(train_subset)))
    print("Tamanho do group de validação: " + str(len(valid_subset)))
    print()
    # Create DataLoader for this fold's train and validation data
    train_loader = DataLoader(train_subset, batch_size=batchsize, shuffle=True)
    valid_loader = DataLoader(valid_subset, batch_size=batchsize)

    # You can now use train_loader_fold and valid_loader_fold in your training loop
    # for data, label, filename, patient_id in train_loader_fold:
    #     ...

    # ------------------------------------------------------------------------------------------------------------

    # PREPARANDO A REDE NEURAL

    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torchvision.models import resnet18

    # Load ResNet18
    model = resnet18(pretrained=True)  # load a pretrained version
    num_ftrs = model.fc.in_features

    # Change the final layer to match your binary classification problem
    model.fc = nn.Linear(num_ftrs, 2)  # 2 classes: AD, CN
    model = model.to(device)

    # Define the Loss Function and Optimizer
    criterion = nn.CrossEntropyLoss()
    #optimizer = optim.Adam(model.parameters(), lr=0.001)
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9) # igual ao do artigo base

    
    # MISH ACTIVATION FUNCTION
    import torch.nn.functional as F

    class Mish(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x):
            return x * torch.tanh(F.softplus(x))

    if (mish == 1):
        # Replace the ReLU activation of the last convolutional layer with Mish
        model.layer4[1].relu = Mish()

    print("\n\n----A rede neural está pronta para treinar o modelo----\n\n")
    

    # ------------------------------------------------------------------------------------------------------------

    # TREINANDO O MODELO

    # Training Loop
    #num_epochs = 10 #declarado no inicio
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        for i, (inputs, labels, _, _) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        avg_train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * train_correct / train_total
        print(f"Epoch [{epoch + 1}/{num_epochs}] Loss: {avg_train_loss:.4f}, Training Accuracy: {train_accuracy:.2f}%")
        #print(f"Epoch [{epoch + 1}/{num_epochs}] Loss: {avg_train_loss:.4f}")

        # Validation
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels, _, _ in valid_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(valid_loader)
        print(f"Validation Accuracy: {100 * correct / total:.2f}%, Validation Loss: {avg_val_loss:.4f}")
        #print(f"Validation Accuracy: {100 * correct / total:.2f}%")

    print("Finished Training")

    print("\n------------\n")

    # Optionally, you can save the trained model
    # torch.save(model.state_dict(), 'resnet18_finetuned.pth')


    # ------------------------------------------------------------------------------------------------------------

    # TESTE VERSÃO CHAT GPT

    # TESTANDO O MODELO CONSIDERANDO CADA SLICE COMO UM ÚNICO OUTPUT

    model.eval()  # Set the model to evaluation mode
    slice_correct = 0
    slice_total = 0

    with torch.no_grad():  # No need to compute gradients during evaluation
        for inputs, labels, _, _ in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            slice_total += labels.size(0)
            slice_correct += (predicted == labels).sum().item()

    print(f"Test Accuracy (each slice one output): {100 * slice_correct / slice_total:.2f}%")

    # TESTANDO O MODELO CONSIDERANDO CADA PACIENTE COMO UM ÚNICO OUTPUT

    patient_votes = defaultdict(lambda: [0, 0])  # Initializing counts for each class: [CN_count, AD_count]
    patient_correct = 0
    patient_total = 0

    with torch.no_grad():
        for inputs, labels, _, patient_ids in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            # Update patient votes based on predictions
            for i in range(len(patient_ids)):
                patient_votes[patient_ids[i]][predicted[i].item()] += 1

        # Decide the final prediction for each patient and compare with true label
        for patient_id, counts in patient_votes.items():
            final_prediction = counts.index(max(counts))
            true_label = get_label_from_path(patients[patient_id][0])  # Using the first slice to get the true label
            patient_total += 1
            if final_prediction == true_label:
                patient_correct += 1

    print(f"Patient-level Test Accuracy (each patient one output): {100 * patient_correct / patient_total:.2f}%")

    # ------------------------------------------------------------------------------------------------------------

    # TESTE ORIGINAL
    # TESTANDO O MODELO CONSIDERANDO CADA PACIENTE COMO UM ÚNICO OUTPUT


    """
    model.eval()  # Set the model to evaluation mode
    correct = 0
    total = 0
    patient_votes = defaultdict(lambda: [0, 0, 0])  # Initializing counts for each class: [CN_count, AD_count, MCI_count]

    with torch.no_grad():  # No need to compute gradients during evaluation
        for inputs, labels, filenames, patient_ids in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Update patient votes based on predictions
            for i in range(len(patient_ids)):
                patient_votes[patient_ids[i]][predicted[i].item()] += 1

            # Optional: Printing slice-level details
            # You can comment this block if you don't need slice-level information
            probabilities = nn.functional.softmax(outputs, dim=1)
            #for i in range(len(filenames)):
            #    print(f"Filename: {filenames[i]}")
            #    print(f"Patient ID: {patient_ids[i]}")
            #    print(f"Probability of Classes: {probabilities[i].tolist()}")
            #    print(f"Predicted Class for slice: {predicted[i].item()}")
            #    print(f"Real Class for slice: {labels[i].item()}\n")

    print(f"Test Accuracy (each slice one output): {100 * correct / total:.2f}%")

    # Now, decide the final prediction for each patient
    for patient_id, counts in patient_votes.items():
        final_prediction = counts.index(max(counts))
        # Here, you should also have the true label for each patient.
        # You can get it from one of the slices (since all slices for a patient have the same label)
        true_label = get_label_from_path(patients[patient_id][0])  # Using the first slice to get the true label
        total += 1
        if final_prediction == true_label:
            correct += 1
        #print(f"Patient ID: {patient_id}")
        #print(f"Votes for classes [CN, AD, MCI]: {counts}")
        #print(f"Final Predicted Class for patient: {final_prediction}")
        #print(f"Real Class for patient: {true_label}\n")

    print(f"Patient-level Test Accuracy (each patient one output): {100 * correct / total:.2f}%")
    print("\n-----------\n")
    """

    # ------------------------------------------------------------------------------------------------------------

    # MATRIZ DE CONFUSÃO

    # CONSIDERANDO CADA PACIENTE (GRUPO DE SLICES) COMO UMA ÚNICA SAÍDA (3 CLASSES)
    from collections import defaultdict

    # AVALIANDO O MODELO PARA 2 CLASSES

    # Create a dictionary for each class
    metrics = {
        "AD": {"TP": 0, "TN": 0, "FP": 0, "FN": 0},
        "CN": {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    }

    # Create a dictionary to collect slice-level predictions and labels for each patient
    patient_votes = defaultdict(lambda: [0, 0])
    true_patient_labels = {}

    with torch.no_grad():
        for inputs, labels, _, patient_ids in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            # Aggregate slice-level predictions and labels per patient
            for i in range(len(predicted)):
                patient_votes[patient_ids[i]][predicted[i].item()] += 1
                true_patient_labels[patient_ids[i]] = labels[i].item()

    # Evaluate patients based on majority vote
    for patient_id, counts in patient_votes.items():
        pred_label = counts.index(max(counts))
        true_label = true_patient_labels[patient_id]

        for class_idx, class_name in enumerate(["CN", "AD"]):
            if true_label == pred_label == class_idx:
                metrics[class_name]["TP"] += 1
            elif true_label == class_idx:
                metrics[class_name]["FN"] += 1
            elif pred_label == class_idx:
                metrics[class_name]["FP"] += 1
            else:
                metrics[class_name]["TN"] += 1

    # Print metrics
    for class_name, class_metrics in metrics.items():
        print(f"Metrics for class: {class_name}")
        print("Total True Positive:", class_metrics["TP"])
        print("Total True Negative:", class_metrics["TN"])
        print("Total False Positive:", class_metrics["FP"])
        print("Total False Negative:", class_metrics["FN"])

        # Compute rates
        TPR = class_metrics["TP"] / (class_metrics["TP"] + class_metrics["FN"]) if (class_metrics["TP"] + class_metrics["FN"]) != 0 else 0
        TNR = class_metrics["TN"] / (class_metrics["TN"] + class_metrics["FP"]) if (class_metrics["TN"] + class_metrics["FP"]) != 0 else 0
        FPR = class_metrics["FP"] / (class_metrics["FP"] + class_metrics["TN"]) if (class_metrics["FP"] + class_metrics["TN"]) != 0 else 0
        FNR = class_metrics["FN"] / (class_metrics["TP"] + class_metrics["FN"]) if (class_metrics["TP"] + class_metrics["FN"]) != 0 else 0

        # Print rates
        print(f"True Positive Rate (Sensitivity/Recall): {TPR:.4f}")
        print(f"True Negative Rate (Specificity): {TNR:.4f}")
        print(f"False Positive Rate: {FPR:.4f}")
        print(f"False Negative Rate: {FNR:.4f}")
        print("\n------------\n")


    # ------------------------------------------------------------------------------------------------------------

    # DEBUG - VENDO A PROBABILIDADE PARA UM SLICE ESPECÍFICO

    import random

    def get_random_image_name(test_data):
        random_index = random.randint(0, len(test_data) - 1)
        image_path = test_data.file_list[random_index]
        filename = os.path.basename(image_path)
        #print(f"Randomly selected image name from test set: {filename}")
        return filename

    def print_image_probability(filename, model, dataset, i):
        image, label = dataset.get_image_by_filename(filename)
        if image is not None:
            # Add an extra batch dimension and move the image tensor to the same device as the model
            image = image.unsqueeze(0).to(device)

            # Compute the model outputs
            with torch.no_grad():
                outputs = model(image)

            # Convert the outputs to probabilities using softmax
            probabilities = F.softmax(outputs, dim=1)
            prob_AD, prob_CN = probabilities[0][1].item(), probabilities[0][0].item()

            # Print probabilities
            print("\nTestando slice específico! - " + str(i))
            print(filename)
            print(f"Probability of image {filename} being AD: {prob_AD*100:.2f}%")
            print(f"Probability of image {filename} being CN: {prob_CN*100:.2f}%")

    # Use the function to print a random image name from the test set
    for i in range(3):
        filename = get_random_image_name(test_data)
        print_image_probability(filename, model, test_data, i)