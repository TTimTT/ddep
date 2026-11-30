"""
Datasets used to train the dipole systems.

Every dataset returns ``(x, y)`` pairs where ``x`` is a flat input vector (one value per emitter
dipole) and ``y`` is a one-hot target vector (one entry per class).
"""

import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


class XORDataSet(Dataset):
    """Loader function for the XOR dataset (generic in-memory dataset of (data, target) tensors)
    :param data: tensor of inputs, one row per sample
    :type data: torch.Tensor
    :param targets: tensor of one-hot targets, one row per sample
    :type targets: torch.Tensor
    :param transform: optional function applied to each input sample
    :type transform: callable, optional

    :return: a torch Dataset returning (sample, target) pairs
    :rtype: torch.utils.data.Dataset
    """

    def __init__(self, data, targets, transform=None):
        self.data = data
        self.targets = targets
        self.transform = transform

    def __len__(self):
        # Number of samples
        return len(self.data)

    def __getitem__(self, idx):
        # Return the idx-th (input, target) pair, applying the optional transform on the input
        sample = self.data[idx]
        targets = self.targets[idx]

        if self.transform:
            sample = self.transform(sample)

        return sample, targets


class ToOneHot:
    """Target transform function for classification tasks: integer label -> one-hot vector
    :param num_classes: number of classes (length of the one-hot vector)
    :type num_classes: int

    :return: callable turning a label ``y`` into a one-hot tensor of size ``num_classes``
    :rtype: ToOneHot
    """

    def __init__(self, num_classes=10):
        self.num_classes = num_classes

    def __call__(self, y):
        return torch.nn.functional.one_hot(torch.tensor(y), num_classes=self.num_classes)


def DataLoader(artifacts_dir: str, config: dict):
    """
    Build the training and test datasets for a given project.

    NOTE: despite its name, this function returns ``Dataset`` objects, not ``torch.utils.data.DataLoader``.

    :param artifacts_dir: root folder where raw datasets (MNIST, ...) are downloaded
    :param config: experiment dictionary. Keys used: "project" ("DDEP-XOR", "DDEP-MNIST" or
                   "DDEP-FASHION") and, for images, "shape_in" and "num_classes".
    :return: (train_dataset, test_dataset)
    """

    # Map False -> [0, 1] and True -> [1, 0]
    if config["project"] == "DDEP-XOR":
        # The 4 XOR cases. Target [1, 0] means "XOR is True", [0, 1] means "XOR is False".
        # Training and test sets are identical (the problem only has 4 samples).
        train_dataset = XORDataSet(
            data=torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]).view(4, 2).cdouble(),
            targets=torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1]]).view(4, 2).double(),
            transform=None,
        )

        test_dataset = XORDataSet(
            data=torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]).view(4, 2).cdouble(),
            targets=torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1]]).view(4, 2).double(),
            transform=None,
        )
    elif config["project"] == "DDEP-MNIST":
        # Image pre-processing: tensor -> resize to shape_in -> centre values -> flatten to 1D.
        # The flattened image size must match the number of emitter dipoles of the system.
        data_transform = transforms.Compose(
            [
                transforms.ToTensor(),  # Scales pixels from [0, 255] to [0.0, 1.0]
                transforms.Resize(size=config["shape_in"], antialias=True),
                # Mixer(shape_in=shape_in, shape_out=shape_out, device=device),
                transforms.Normalize((0.5,), (1,)),  # Maps [0.0, 1.0] to [-0.5, 0.5]
                # Diffuser(img_size=img_size, D_smoothing=8, D_aperture=32),
                torch.flatten,
            ]
        )

        # Labels 0..9 -> one-hot vectors
        target_transform = ToOneHot(num_classes=config["num_classes"])

        train_dataset = datasets.MNIST(
            root=artifacts_dir + "dataraw",
            train=True,
            download=True,
            transform=data_transform,
            target_transform=target_transform,
        )

        test_dataset = datasets.MNIST(
            root=artifacts_dir + "dataraw",
            train=False,
            download=True,
            transform=data_transform,
            target_transform=target_transform,
        )
    elif config["project"] == "DDEP-FASHION":
        # Same pre-processing as MNIST, applied to Fashion-MNIST
        data_transform = transforms.Compose(
            [
                transforms.ToTensor(),  # Scales pixels from [0, 255] to [0.0, 1.0]
                transforms.Resize(size=config["shape_in"], antialias=True),
                # Mixer(shape_in=shape_in, shape_out=shape_out, device=device),
                transforms.Normalize((0.5,), (1,)),  # Maps [0.0, 1.0] to [-0.5, 0.5]
                # Diffuser(img_size=img_size, D_smoothing=8, D_aperture=32),
                torch.flatten,
            ]
        )

        target_transform = ToOneHot(num_classes=config["num_classes"])

        train_dataset = datasets.FashionMNIST(
            root=artifacts_dir + "dataraw",
            train=True,
            download=True,
            transform=data_transform,
            target_transform=target_transform,
        )

        test_dataset = datasets.FashionMNIST(
            root=artifacts_dir + "dataraw",
            train=False,
            download=True,
            transform=data_transform,
            target_transform=target_transform,
        )

    else:
        raise BaseException("Invalid dataset")
    # Uncomment to work on a small subset (quick debugging)
    # train_dataset.data = train_dataset.data[:512]
    # train_dataset.targets = train_dataset.targets[:512]

    # test_dataset.data = test_dataset.data[:512]
    # test_dataset.targets = test_dataset.targets[:512]

    return train_dataset, test_dataset
