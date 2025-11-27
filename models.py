import torch.nn as nn
import torch.nn.functional as F
import torch

def save_model(path: str, model):
    """
    Save model to a file
    Input:
        path: path to save model to
        model: Pytorch model to save
    """
    torch.save({
        'model_state_dict': model.state_dict(),
    }, path)

def load_model(path: str, model):
    """
    Load model from file

    Note: you still need to provide a model (with the same architecture as the saved model))

    Input:
        path: path to load model from
        model: Pytorch model to load
    Output:
        model: Pytorch model loaded from file
    """
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

# class ValueNetwork(nn.Module):
#     def __init__(self, input_size):
#       super(ValueNetwork, self).__init__()

#       # TODO: What should the output size of a Value function be?
#       output_size = 0

#       # TODO: Add more layers, non-linear functions, etc.
#       self.linear = nn.Linear(input_size, output_size)

#     def forward(self, x):
#       """
#       Run forward pass of network

#       Input:
#         x: input to network
#       Output:
#         output of network
#       """
#       # TODO: Update as more layers are added
#       return self.linear(x)

class ValueNetwork(nn.Module):
    def __init__(self, input_size):
        super(ValueNetwork, self).__init__()

      # TODO: What should the output size of a Value function be?
        output_size = 1

      # TODO: Add more layers, non-linear activation functions, etc.
        self.linear1 = nn.Linear(input_size, 200)
        self.linear2 = nn.Linear(200, 100)
        self.linear3 = nn.Linear(100, 50)
        self.linear4 = nn.Linear(50, output_size)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        

    def forward(self, x):
        """
          Run forward pass of network
    
          Input:
            x: input to network
          Output:
            output of network
        """
        # TODO: Update as more layers are added
        l1 = self.linear1(x)
        t1 = self.tanh(l1)
        l2 = self.linear2(t1)
        s1 = self.sigmoid(l2)
        l3 = self.linear3(s1)
        s2 = self.sigmoid(l3)
        l4 = self.linear4(s2)
        output = self.sigmoid(l4)
        
        return output