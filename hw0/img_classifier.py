import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image
import pandas as pd
import argparse
import wandb

img_size = (256,256)
num_labels = 3
normalize_mean = [0.485, 0.456, 0.406]
normalize_std = [0.229, 0.224, 0.225]

# Get cpu, gpu or mps device for training.
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

wandb_project_name = "gen_ai"

class CsvImageDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data_frame = pd.read_csv(csv_file)
        self.transform = transform
        self.label_to_name_mapping = {
            0: "parrot",
            1: "narwhal",
            2: "axolotl"
        }

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if idx >= self.__len__(): raise IndexError()
        img_name = self.data_frame.loc[idx, "image"]
        image = Image.open(img_name).convert("RGB")  # Assuming RGB images
        label = self.data_frame.loc[idx, "label_idx"]

        if self.transform:
            image = self.transform(image)

        return image, label

def get_data(args):
    transform_img = T.Compose([
        T.ToTensor(), 
        T.Resize(min(img_size[0], img_size[1]), antialias=True),  # Resize the smallest side to 256 pixels
        T.CenterCrop(img_size),  # Center crop to 256x256
        T.Normalize(mean=normalize_mean, std=normalize_std), # Normalize each color dimension
        ])
    
    if args.grayscale:
        # Append grayscale transformation
        transform_img.transforms.append(T.Grayscale(num_output_channels=3))
        
    train_data = CsvImageDataset(
        csv_file='./data/img_train.csv',
        transform=transform_img,
    )
    val_data = CsvImageDataset(
        csv_file='./data/img_val.csv',
        transform=transform_img,
    )
    test_data = CsvImageDataset(
        csv_file='./data/img_test.csv',
        transform=transform_img,
    )

    train_dataloader = DataLoader(train_data, batch_size=args.batch_size)
    val_dataloader = DataLoader(val_data, batch_size=args.batch_size)
    test_dataloader = DataLoader(test_data, batch_size=args.batch_size)

    for X, y in train_dataloader:
        print(f"Shape of X [B, C, H, W]: {X.shape}")
        print(f"Shape of y: {y.shape} {y.dtype}")
        break
    
    return train_dataloader, val_dataloader, test_dataloader

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        # First layer input size must be the dimension of the image
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(img_size[0] * img_size[1] * 3, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, num_labels)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=128, kernel_size=4, stride=4),
            nn.LayerNorm([128, 64, 64]),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=7, padding=3),
            nn.LayerNorm([128, 64, 64]),
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(256, 128, 1),
            nn.AvgPool2d(kernel_size=2),
        )
        self.linear = nn.Linear(128*32*32, 3)

    def forward(self, x):
        x = self.cnn_stack(x)
        x = self.flatten(x)
        x = self.linear(x)

        return x

def train_one_epoch(dataloader, model, loss_fn, optimizer, t):
    size = len(dataloader.dataset)
    model.train()
    total_loss = 0

    sample_count = 0
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        batch_size = len(y)
        loss = loss.item() / batch_size
        total_loss += loss

        current = (batch + 1) * batch_size
        if batch % 10 == 0:
            print(f"Train batch avg loss = {loss:>7f}  [{current:>5d}/{size:>5d}]")

        sample_count += len(X)

        wandb.log({
            "num_samples": t * size + sample_count,
            "batch": current,
            "batch_train_loss": loss
        })
        
def evaluate(dataloader, dataname, model, loss_fn, epoch):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    avg_loss, correct = 0, 0

    flg = True
    mapping = dataloader.dataset.label_to_name_mapping

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            avg_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

            if flg and args.use_wandb and epoch == args.n_epochs-1:
                flg = False
                log_images_to_wandb(X, dataname, pred.cpu().numpy(), y.cpu().numpy(), mapping)

    avg_loss /= size
    correct /= size
    print(f"{dataname} accuracy = {(100*correct):>0.1f}%, {dataname} avg loss = {avg_loss:>8f}")

    wandb.log({
        f"{dataname}_loss": avg_loss,
        f"{dataname}_accuracy": correct,
        "Epoch": epoch
    })


def log_images_to_wandb(X, dataname, pred, y, mapping):
    denormalize = T.Normalize(mean=[-m/s for m, s in zip(normalize_mean, normalize_std)], std=[1/s for s in normalize_std])
    wandb.log({
        f"{dataname} examples": [
            wandb.Image(torch.clamp(denormalize(img), 0, 1), caption=f"{mapping[pred.argmax(1)[idx]]} | {mapping[y[idx]]}")
            for idx, img in enumerate(X)
        ]
    })
    
def main(args):
    torch.manual_seed(10999)
    
    if args.use_wandb:
        wandb.init(project=wandb_project_name, 
                name="neural-the-narwhal",
                config={"epochs": args.n_epochs, 
                        "batch_size": args.batch_size, 
                        "learning_rate": args.learning_rate, 
                        "model": args.model, 
                        "grayscale": args.grayscale})
    else:
        wandb.init(mode='disabled')
    
    print(f"Using {device} device")
    train_dataloader, val_dataloader, test_dataloader = get_data(args)
    
    if args.model == 'simple':
        model = NeuralNetwork().to(device)
    elif args.model == 'cnn':
        model = CNN().to(device)
    else:
        raise ValueError(f"Unknown model type: {args.model}")
    print(model)
    loss_fn = nn.CrossEntropyLoss(reduction='sum')
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)

    for t in range(args.n_epochs):
        print(f"\nEpoch {t+1}\n-------------------------------")
        train_one_epoch(train_dataloader, model, loss_fn, optimizer, t)
        evaluate(train_dataloader, "Train", model, loss_fn, t)
        evaluate(val_dataloader, "Val", model, loss_fn, t)
    evaluate(test_dataloader, "Test", model, loss_fn, t)
    print("Done!")

    # Save the model
    torch.save(model.state_dict(), "model.pth")
    print("Saved PyTorch Model State to model.pth")

    # Load the model (just for the sake of example)
    # model = NeuralNetwork().to(device)
    # model.load_state_dict(torch.load("model.pth", weights_only=True))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Image Classifier')
    parser.add_argument('--use_wandb', action='store_true', default=False, help='Use Weights and Biases for logging')
    parser.add_argument('--n_epochs', type=int, default=5, help='The number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='The batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='The learning rate for the optimizer')
    parser.add_argument('--model', type=str, choices=['simple', 'cnn'], default='simple', help='The model type')
    parser.add_argument('--grayscale', action='store_true', default=False, help='Use grayscale images instead of RGB')
    
    args = parser.parse_args()
    
    main(args)