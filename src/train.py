import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from config import Config
from fno_dataset import FNOSloshDataset
from fno_model import FNO3d


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    pass
if __name__ == "__main__":
    main()
    
