import torch, torchvision
from torchvision import transforms
import torch.optim as optim, torch.nn as nn, torch.utils.data as data
import random, numpy as np

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
batch_size = 512
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class MultiViewDataset(data.Dataset):
    """ Wraps a torchvision dataset to return two augmented views """
    def __init__(self, dataset):
        self.dataset = dataset

        # define the random augmentations for training - your code
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])

    def __getitem__(self, index):
        img, _ = self.dataset[index] # Get image, ignore original label
        img = img.convert('RGB') # Assume conversion needed if not RGB

        # transforms the image into two augmented views - your code
        view1 = self.transform(img)
        view2 = self.transform(img)

        return view1, view2

    def __len__(self):
        return len(self.dataset)


def extract_images(model, loader):
    """ Extract all imges from loader via model. This function does not normalize the descriptors! """

    model.eval()

    des, labels = [], []
    with torch.no_grad():
        for data, target in loader:
            des.append(model(data.to(device)))
            labels.append(target)

    des = torch.cat(des, dim=0)
    labels = torch.cat(labels, dim=0)
    return des, labels


class SimCLR(nn.Module):
    """ SimCLR Network: Encoder + Projection head (MLP) """
    def __init__(self, backbone, backbone_dim=1280, projection_size=128, projection_hidden_size=2048):
        super().__init__()
        self.encoder = nn.Sequential(*list(backbone.children())[:-1], nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())

        # implement the MLP projection head - your code
        self.projector = nn.Sequential(
            nn.Linear(backbone_dim, projection_hidden_size),
            nn.BatchNorm1d(projection_hidden_size),
            nn.ReLU(),
            nn.Linear(projection_hidden_size, projection_size),
        )

    def forward(self, x):

        # encode and project the input images x - your code
        h = self.encoder(x)
        projections = self.projector(h)
        projections = nn.functional.normalize(projections, dim=1)

        return projections


def test(model, train_loader_knn, test_loader_knn, knn=1):
    """
    k-NN classification of the given model

    Args:
        model: backbone (encoder)
        train_loader_knn: DataLoader for the support set of the test dataset
        test_loader_knn: DataLoader for the query set of the test dataset
        knn: number of nearest neighbors to use for classification

    Returns:
        accuracy: a single value [0, 1] showcasing the model's performance
    """

    model.eval()

    train_features, train_labels = extract_images(model, train_loader_knn)
    test_features, test_labels = extract_images(model, test_loader_knn)

    # find the label of the 1-NN per test sample and compute accuracy - your code
    train_features = nn.functional.normalize(train_features, dim=1)
    test_features = nn.functional.normalize(test_features, dim=1)
    sim = test_features @ train_features.t()   # (N_test, N_train)
    _, top_k_inds = sim.topk(knn, dim=1)       # (N_test, knn)
    top_k_labels = train_labels[top_k_inds]    # (N_test, knn)
    predicted = top_k_labels.mode(dim=1)[0]
    accuracy = (predicted == test_labels).float().mean().item()

    return accuracy


def xent_loss(z1, z2, temperature=0.1):
    """
    NT-Xent loss (InfoNCE) for SimCLR

    Args:
        z1, z2: projections from the two views
        temperature: temperature parameter for scaling

    Returns:
        loss value
    """
    # compute the NT-Xent loss for the **full batch** - your code
    N = z1.size(0)
    z = torch.cat([z1, z2], dim=0)                  # (2N, D) — projections already L2-normalised
    z = nn.functional.normalize(z, dim=1)
    sim = (z @ z.t()) / temperature                  # (2N, 2N)

    # Mask out self-similarities on the diagonal
    mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float('-inf'))

    # Positive pair for row i in [0,N) is row N+i; for row N+i it is row i
    labels = torch.cat([torch.arange(N, 2 * N), torch.arange(N)], dim=0).to(z.device)
    loss = nn.functional.cross_entropy(sim, labels)

    return loss


def train(model, train_loader, optimizer, scheduler, temperature):
    """
    Training loop for one epoch

    Args:
        model: Class wrapper for the SimCLR architecture
        train_loader: DataLoader for the training set
        optimizer: optimizer for the model parameters
        scheduler: learning rate scheduler
        temperature: temperature parameter of the loss

    Returns:
        avg_loss: average loss scalar for the epoch
    """

    # training loop - your code
    model.train()
    total_loss = 0
    count = 0
    for view1, view2 in train_loader:
        view1, view2 = view1.to(device), view2.to(device)
        z1 = model(view1)
        z2 = model(view2)
        loss = xent_loss(z1, z2, temperature)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        count += 1
    avg_loss = total_loss / max(count, 1)

    return avg_loss


def main():

    transform_test = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    ## --- Hyperparameters ---
    lr = 0.3
    epochs = 20
    temperature = 0.1

    ## --- Load Data ---
    imagenette_train = torchvision.datasets.Imagenette(root='./data', download=False)
    trainset = MultiViewDataset(imagenette_train)

    cifar_train = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_test)
    cifar_test = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    ## --- Setup ---
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size // 2, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    knn_train_loader = torch.utils.data.DataLoader(cifar_train, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    knn_test_loader = torch.utils.data.DataLoader(cifar_test, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    backbone = torchvision.models.mobilenet_v2()
    model = SimCLR(backbone).to(device)

    initial_knn_acc = test(model.backbone, knn_train_loader, knn_test_loader)
    print(f'Before training, CIFAR-10 1-NN accuracy: {initial_knn_acc:.4f}', flush=True)
    best_knn_acc = initial_knn_acc

    optimizer = optim.AdamW(list(model.parameters()), lr=lr, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(trainloader))

    ## --- Training Loop ---
    for epoch in range(1, epochs + 1):
        print(f'Epoch {epoch}', flush=True)
        loss = train(model, trainloader, optimizer, scheduler, temperature)
        print(f'Epoch {epoch} average loss: {loss:.4f}')

        if epoch % 2 == 0 or epoch == epochs:
            knn_acc = test(model.encoder, knn_train_loader, knn_test_loader)
            print(f'Epoch {epoch}, CIFAR-10 1-NN accuracy: {knn_acc:.4f}', flush=True)

            # If the validation accuracy is higher, save the best performing model so far
            if knn_acc > best_knn_acc:
                best_knn_acc = knn_acc
                torch.save({'epoch': epoch,
                            'knn_acc': knn_acc,
                            'state_dict': model.encoder.state_dict()},
                            'model.pth')
if __name__ == '__main__':
    main()
