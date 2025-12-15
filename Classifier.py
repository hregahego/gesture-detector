from torch import nn

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.relu_stack = nn.Sequential(
            nn.Linear(16*3, 16*6), 
            nn.ReLU(),
            nn.Linear(16*6, 16*6),
            nn.ReLU(),
            nn.Linear(16*6, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.flatten(x)
        logits = self.relu_stack(x)
        return self.sigmoid(logits)
