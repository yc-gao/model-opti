#!/usr/bin/env python3
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

from model_opti.quant import TrtQuantizer, graphwise_analysis
from model_opti.quant.metric import CosineSimilarity, MSE


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output


def train_model(device, model, optimizer, dataloader):
    model.train()

    loss_sum = 0
    for data, target in dataloader:
        optimizer.zero_grad()
        data, target = data.to(device), target.to(device)
        output = model(data)
        loss = F.nll_loss(output, target, reduction='sum')
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
    return loss_sum / len(dataloader.dataset)


def validate_model(device, model, dataloader):
    model.eval()

    loss_sum = 0
    correct = 0
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss_sum += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    return loss_sum / len(dataloader.dataset), correct


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-dir')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--save-model')
    return parser.parse_args()


def main():
    options = parse_options()

    device = torch.device('cuda')

    train_loader, test_loader = [
        torch.utils.data.DataLoader(
            datasets.MNIST(
                options.dataset_dir,
                train=flag,
                download=True,
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,))
                ]),
            ),
            batch_size=options.batch_size,
        )
        for flag in [True, False]
    ]

    model = Net().to(device)
    optimizer = optim.Adadelta(model.parameters(), lr=1.0)

    for epoch in range(options.epochs):
        training_loss = train_model(device, model, optimizer, train_loader)
        val_loss, correct = validate_model(device, model, test_loader)
        print(
            "Epoch: {}, Training loss: {:.4f}, Validation loss: {:.4f}, Validation Accuracy: {}/{} ({:.0f}%)".format(
                epoch,
                training_loss,
                val_loss,
                correct,
                len(test_loader.dataset),
                100. * correct / len(test_loader.dataset)
            )
        )

    quantizer = TrtQuantizer()
    model = quantizer.quantize(model).to(device)

    metric = CosineSimilarity()
    model.eval()
    with torch.no_grad():
        graphwise_analysis(
            model,
            metric,
            train_loader,
            test_loader,
            lambda x: x[0].to(device)
        )
    for sess in metric.sessions():
        # disable some fqs
        print(sess.name, sess.metrics(reduction='min'))

    # do calibrate
    model.eval()
    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(device)
            model(data)
    model = quantizer.convert(model)
    val_loss, correct = validate_model(device, model, test_loader)
    print(
        "Quantized module, Validation loss: {:.4f}, Validation Accuracy: {}/{} ({:.0f}%)".format(
            val_loss,
            correct, len(test_loader.dataset),
            100. * correct / len(test_loader.dataset)
        )
    )
    # calibrate end

    if options.save_model:
        torch.onnx.export(
            model,
            (torch.rand(options.batch_size, 1, 28, 28).to(device),),
            options.save_model
        )


if __name__ == "__main__":
    main()
