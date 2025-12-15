import pandas as pd
import numpy as np
from Classifier import Classifier 
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

pos_arr = pd.read_csv('positive.csv', delimiter=',').to_numpy()[:,1:]
neg_arr = pd.read_csv('negative.csv', delimiter=',').to_numpy()[:,1:]

pos_arr = pos_arr.reshape((500, 16, 3))
neg_arr = neg_arr.reshape((500, 16, 3))
training_data = np.zeros((1000, 16, 3), dtype=np.float32)

training_data[0:500,] = pos_arr
training_data[500:,] = neg_arr

# start training
model = Classifier()
learning_rate = 1e-3
batch_size = 20
epochs = 100

loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# create the PyTorch dataset
X_np = training_data
Y_np = np.zeros((1000))
Y_np[0:500,] = np.ones((500))

X_train = torch.from_numpy(X_np)
Y_train = torch.from_numpy(Y_np).type(torch.FloatTensor)
dataset = TensorDataset(X_train, Y_train)

train_dataloader = DataLoader(dataset, batch_size=batch_size)

def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        # compute prediction and loss
        pred = model(X)
        pred = torch.reshape(pred, (len(pred), ))
        loss = loss_fn(pred, y)

        # backprop
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

for epoch in range(epochs):
    print(f"Epoch: {epoch+1}\n-----------------")
    train_loop(train_dataloader, model, loss_fn, optimizer)

print("Done!")
torch.save(model.state_dict(), 'Classifier.pt')



