import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from Common import device, get_test_dataset


# ResNet-18
def build_resnet(num_classes=43, weights_path=None, pretrained=False):
    m = models.resnet18(pretrained=pretrained)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    if weights_path is not None:
        m.load_state_dict(torch.load(weights_path, map_location=device))
    return m.to(device)


# train ResNet
def train_model(
    model,
    train_loader,
    valid_loader,
    optimizer,
    loss_fn,
    device,
    nepochs,
    save_path="weights/Resnet_clean.pth",
):
    best_val_loss = float("inf")
    best_epoch = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in range(nepochs):
        model.train()
        train_loss = 0.0
        train_correct = 0.0
        total_train = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            _, preds = torch.max(outputs, 1)
            loss.backward()

            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
            train_correct += torch.sum(preds == labels.data)
            total_train += inputs.size(0)
        epoch_train_loss = train_loss / total_train
        epoch_train_acc = train_correct.float() / total_train

        model.eval()
        val_loss = 0.0
        val_correct = 0.0
        total_val = 0
        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                loss = loss_fn(outputs, labels)
                _, preds = torch.max(outputs, 1)
                val_loss += loss.item() * inputs.size(0)
                val_correct += torch.sum(preds == labels.data)
                total_val += inputs.size(0)

        epoch_val_loss = val_loss / total_val
        epoch_val_acc = val_correct.float() / total_val

        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(float(epoch_train_acc))
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(float(epoch_val_acc))
        print(
            f"Epoch {epoch+1}/{nepochs}, Train loss: {epoch_train_loss:.3f}, "
            f"Train acc: {epoch_train_acc:.3f}, Val loss: {epoch_val_loss:.3f}, "
            f"Val acc: {epoch_val_acc:.3f}"
        )
        # save best val loss
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), save_path)
    print(
        f"Best epoch {best_epoch}, total epoch {nepochs}, best val loss {best_val_loss:.3f}."
    )
    return history


def evaluate(model, batch_size=128):
    model.eval()
    loader = DataLoader(
        get_test_dataset(), batch_size=batch_size, shuffle=False, num_workers=0
    )
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total


class TSRCNN(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()

        def block(c_in, c_out):
            b = nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
            )
            return b

        self.features = nn.Sequential(
            block(3, 64),
            block(64, 128),
            block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_cnn(num_classes=43, weights_path=None):
    m = TSRCNN(num_classes=num_classes)
    if weights_path is not None:
        m.load_state_dict(torch.load(weights_path, map_location=device))
    return m.to(device)
