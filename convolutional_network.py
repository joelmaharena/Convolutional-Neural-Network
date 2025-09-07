import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim

DUMMY_BATCH_SIZE = 64
APPLY_RELU = torch.nn.ReLU()

def train_model(model, train_loader, criterion, optimizer, scheduler, device, num_epochs):
    model.train() # Set model to training mode
    for epoch in range(num_epochs):
        running_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_predictions += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()

        scheduler.step()
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct_predictions / total_predictions
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}")


def evaluate_model(model, test_loader, criterion, device):
    model.eval() # Set model to evaluation mode
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    with torch.no_grad():
        for inputs, labels in test_loader: 
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_predictions += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()

    avg_loss = running_loss / len(test_loader.dataset)
    accuracy = correct_predictions / total_predictions
    print(f"Test Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.4f}")
    return avg_loss, accuracy


class VGG_Net(nn.Module):
    def __init__(self):
        FILTER_SIZE = (2, 2)
        PADDING_SIZE = 1
        super().__init__()
        self.maxpool = nn.MaxPool2d(2, stride = 2)
        self.flattener = nn.Flatten()
        
        self.convolution_1_1 = nn.Conv2d(in_channels = 3, out_channels =  64, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn1_1 = nn.BatchNorm2d(64)
        self.convolution_1_2 = nn.Conv2d(in_channels = 64, out_channels = 64, kernel_size = FILTER_SIZE, padding = PADDING_SIZE)
        self.bn1_2 = nn.BatchNorm2d(64) 
        self.dropout = nn.Dropout(p=0.2)

        self.convolution_2_1 = nn.Conv2d(in_channels = 64, out_channels = 128, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn2_1 = nn.BatchNorm2d(128) 
        self.convolution_2_2 = nn.Conv2d(in_channels = 128, out_channels = 128, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn2_2 = nn.BatchNorm2d(128) 
        self.dropout2 = nn.Dropout(p=0.26)
        
        self.convolution_3_1 = nn.Conv2d(in_channels = 128, out_channels = 256, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn3_1 = nn.BatchNorm2d(256)
        self.convolution_3_2 = nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn3_2 = nn.BatchNorm2d(256)
        self.convolution_3_3 = nn.Conv2d(in_channels = 256, out_channels = 256, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn3_3 = nn.BatchNorm2d(256)
        self.dropout3 = nn.Dropout(p=0.32)

        self.convolution_4_1 = nn.Conv2d(in_channels = 256, out_channels = 512, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn4_1 = nn.BatchNorm2d(512)
        self.convolution_4_2 = nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn4_2 = nn.BatchNorm2d(512)
        self.convolution_4_3 = nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn4_3 = nn.BatchNorm2d(512)
        self.dropout4 = nn.Dropout(p=0.38)


        self.convolution_5_1 = nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn5_1 = nn.BatchNorm2d(512)
        self.convolution_5_2 = nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn5_2 = nn.BatchNorm2d(512)
        self.convolution_5_3 = nn.Conv2d(in_channels = 512, out_channels = 512, kernel_size = FILTER_SIZE, padding = PADDING_SIZE) 
        self.bn5_3 = nn.BatchNorm2d(512)
        self.dropout5 = nn.Dropout(p=0.44)

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        self.fc6 = nn.Linear(in_features=4608, out_features = 4096) 
        self.bn6 = nn.BatchNorm1d(4096)
        self.dropout6 = nn.Dropout(p=0.5)
        self.fc7 = nn.Linear(in_features=512, out_features = 4096) 
        self.fc8 = nn.Linear(in_features = 4096, out_features = 10)


    def forward(self, x):

        output_tensor = x

        # Conv1
        output_tensor = self.convolution_1_1(output_tensor)
        output_tensor = self.bn1_1(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.convolution_1_2(output_tensor)
        output_tensor = self.bn1_2(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.maxpool(output_tensor)
        output_tensor = self.dropout(output_tensor)

        #Conv2
        output_tensor = self.convolution_2_1(output_tensor)
        output_tensor = self.bn2_1(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.convolution_2_2(output_tensor)
        output_tensor = self.bn2_2(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.maxpool(output_tensor)
        output_tensor = self.dropout2(output_tensor)
        
        # ## Conv3
        output_tensor = self.convolution_3_1(output_tensor)
        output_tensor = self.bn3_1(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.convolution_3_2(output_tensor)
        output_tensor = self.bn3_2(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.convolution_3_3(output_tensor)
        output_tensor = self.bn3_3(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.maxpool(output_tensor)
        output_tensor = self.dropout3(output_tensor)
        
        #Conv4
        output_tensor = self.convolution_4_1(output_tensor)
        output_tensor = self.bn4_1(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.convolution_4_2(output_tensor)
        output_tensor = self.bn4_2(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.convolution_4_3(output_tensor)
        output_tensor = self.bn4_3(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.maxpool(output_tensor)
        output_tensor = self.dropout4(output_tensor)

        #Conv5
        output_tensor = self.convolution_5_1(output_tensor)
        output_tensor = self.bn5_1(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.convolution_5_2(output_tensor)
        output_tensor = self.bn5_2(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.convolution_5_3(output_tensor)
        output_tensor = self.bn5_3(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.maxpool(output_tensor)
        output_tensor = self.dropout5(output_tensor)

        #Flatten
        #output_tensor = self.flattener(output_tensor)
        output_tensor = self.global_avg_pool(output_tensor)
        output_tensor = torch.flatten(output_tensor, 1) 

        #FC6
        #output_tensor = self.fc6(output_tensor)
        #output_tensor = self.bn6(output_tensor)
        #output_tensor = APPLY_RELU(output_tensor) 
        #output_tensor = self.dropout6(output_tensor)

        #FC7
        output_tensor = self.fc7(output_tensor)
        output_tensor = APPLY_RELU(output_tensor)
        output_tensor = self.dropout6(output_tensor)

        #FC8 
        final_output = self.fc8(output_tensor) 
        return final_output 


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5), # 50% chance to flip horizontally
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1)
        ),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform)

    # Adjust batch_size 
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=DUMMY_BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=DUMMY_BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = VGG_Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001) # Changed to AdamW. If using multiple regularization techniques raise the lr.
    warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=5)
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35)
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[5]
    )


    
    num_epochs = 40 
    warmup_epochs = 5
    print("Starting training...")
    train_model(model, train_loader, criterion, optimizer, scheduler, device, num_epochs)
    
    print("\nStarting evaluation...")
    evaluate_model(model, test_loader, criterion, device)