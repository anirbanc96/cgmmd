import torch
import torch.nn as nn

class NN_2(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(NN_2, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))  # First hidden layer with ReLU
        x = self.fc2(x)  # Output layer 
        return x
    
class NN_1(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(NN_1, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))  # First hidden layer with ReLU
        x = torch.tanh(self.fc2(x))  # Second hidden layer with ReLU
        x = self.fc3(x)  # Output layer 
        return x
