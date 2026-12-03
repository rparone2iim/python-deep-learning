"""Briques communes aux notebooks : chemins, données, transformations et modèles."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

SEED = 1337
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
CHECKPOINTS_DIR = ROOT / "checkpoints"

CLASSES = ("real", "fake")
CROP = 128
BATCH_SIZE = 64
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"


def load_data():
    return torch.load(DATA_DIR / "dataset.pt")


class ImageDataset(Dataset):
    def __init__(self, X, y, indices, transform):
        self.X, self.y, self.indices, self.transform = X, y, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        return self.transform(self.X[j]), self.y[j]


augmentation = v2.Compose([v2.RandomCrop(CROP), v2.RandomHorizontalFlip()])


def make_transform(mean, std, augment=False):
    crop = augmentation if augment else v2.CenterCrop(CROP)
    return v2.Compose([crop, v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])


def make_loader(data, split, pretrained, augment=False, shuffle=False):
    """Les modèles pré-entraînés gardent la normalisation d'ImageNet, les autres celle de notre train."""
    if pretrained:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        mean, std = data["mean"].tolist(), data["std"].tolist()
    dataset = ImageDataset(data["X"], data["y"], data[f"{split}_idx"], make_transform(mean, std, augment))
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


class SmallCNN(nn.Module):
    """Le CNN du cours, avec un bloc de plus car les images font 128×128 au lieu de 32×32."""

    def __init__(self, dropout=0.3):
        super().__init__()
        blocks = []
        for c_in, c_out in ((3, 32), (32, 64), (64, 128), (128, 256)):
            blocks += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def resnet18(pretrained):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(512, 2)
    return model


class FrozenResNet18(nn.Module):
    """ResNet-18 pré-entraîné gelé : seule la tête linéaire apprend."""

    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        self.head = nn.Linear(512, 2)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # sinon les BatchNorm du backbone continuent de bouger
        return self

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        return self.head(features)


def efficientnet_b0():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(1280, 2)
    return model


EXPERIMENTS = {
    "cnn_maison": dict(build=SmallCNN, pretrained=False, lr=1e-3),
    "resnet18_finetune": dict(build=lambda: resnet18(pretrained=True), pretrained=True, lr=1e-4),
    "efficientnet_b0_finetune": dict(build=efficientnet_b0, pretrained=True, lr=1e-4),
    "resnet18_de_zero": dict(build=lambda: resnet18(pretrained=False), pretrained=False, lr=1e-3),
    "resnet18_gele": dict(build=FrozenResNet18, pretrained=True, lr=1e-3),
    "resnet18_finetune_sans_aug": dict(build=lambda: resnet18(pretrained=True), pretrained=True, lr=1e-4, augment=False),
}


def load_model(name):
    model = EXPERIMENTS[name]["build"]()
    model.load_state_dict(torch.load(CHECKPOINTS_DIR / f"{name}.pt", map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def predict(model, loader):
    """Probabilité « fake » et vrai label pour chaque image du loader."""
    model.eval()
    probs, labels = [], []
    for X, y in loader:
        probs.append(model(X.to(device)).softmax(1)[:, 1].cpu())
        labels.append(y)
    return torch.cat(probs), torch.cat(labels)
