import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Dataset, Dataloader
class GTSRBDataset(Dataset):
    def __init__(self, main_dir, csv_file, transform):
        self.main_dir = main_dir
        self.df = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        img_path = os.path.join(self.main_dir, self.df.iloc[index]["Path"])
        image = Image.open(img_path).convert("RGB")
        x1 = self.df.iloc[index]["Roi.X1"]
        y1 = self.df.iloc[index]["Roi.Y1"]
        x2 = self.df.iloc[index]["Roi.X2"]
        y2 = self.df.iloc[index]["Roi.Y2"]
        image = image.crop((x1, y1, x2, y2))
        image = self.transform(image)
        class_id = torch.tensor(int(self.df.iloc[index]["ClassId"]))
        return image, class_id


data_transforms = transforms.Compose(
    [
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

data_dir = "./GTSRB"
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
clip_min = (0 - mean) / std
clip_max = (1 - mean) / std


def clip_valid(x):
    return torch.max(torch.min(x, clip_max), clip_min)


def get_train_val_loaders(batch_size=64, val_ratio=0.2, seed=0):
    ds = GTSRBDataset(data_dir, "./GTSRB/Train.csv", data_transforms)
    val_size = int(val_ratio * len(ds))
    train_size = len(ds) - val_size
    g = torch.Generator().manual_seed(seed)
    tr, va = random_split(ds, [train_size, val_size], generator=g)
    train_loader = DataLoader(tr, batch_size=batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(va, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, valid_loader


def get_test_dataset():
    return GTSRBDataset(data_dir, "./GTSRB/Test.csv", data_transforms)


def get_test_loader(batch_size=64):
    return DataLoader(
        get_test_dataset(), batch_size=batch_size, shuffle=False, num_workers=0
    )


# Cache
CACHE_DIR = "Cache"


def save_obj(obj, name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    torch.save(obj, os.path.join(CACHE_DIR, name + ".pt"))
    print(f"[cache] saved {name}")


def load_obj(name):
    return torch.load(os.path.join(CACHE_DIR, name + ".pt"), map_location="cpu")


def has_cache(name):
    return os.path.exists(os.path.join(CACHE_DIR, name + ".pt"))


def cached(name, compute_fn):
    if has_cache(name):
        print(f"[cache] load {name}")
        return load_obj(name)
    print(f"[cache] compute {name} ...")
    obj = compute_fn()
    save_obj(obj, name)
    return obj
