import torch 
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class SpectralConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.scale = 1.0 /(in_channels * out_channels)
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.complex64))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.complex64))
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.complex64))
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.complex64))

    def compl_mul3d(self, input, weights):
        # (batch, in_channel, x, y, z), (in_channel, out_channel, x, y, z) -> (batch, out_channel, x, y, z)
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)   # όποιο γράμμα "εξαφανίζεται" στο αποτέλεσμα, σημαίνει ότι κάνουμε άθροισμα (sum) πάνω σε αυτή τη διάσταση τώρα το i = input_channels 


    def forward(self, x):
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1],norm="forward")
        batchsize = x.shape[0]
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-3), x.size(-2), x_ft.size(-1),  dtype=torch.complex64, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = self.compl_mul3d(x_ft[:, :,  -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)

        return torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)), dim=[-3, -2, -1],norm="backward")

# Κλάση συνέλιξη είναι το "bypass" (ή skip connection)    
class FNOBlock(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super().__init__()
        self.fno_conv = SpectralConv3d(in_channels, out_channels, modes1, modes2, modes3)
        self.bypass = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        conv = self.fno_conv(x)
        bypass = self.bypass(x)
        add = conv + bypass
        activation = F.gelu(add)
        return activation
    
class FNO3d(nn.Module):
    def __init__(self):
        super().__init__()
        # Αντλούμε τις παραμέτρους κατευθείαν από το config.py
        in_channels = Config.IN_CHANNELS
        out_channels = Config.OUT_CHANNELS
        width = Config.WIDTH
        modes = Config.MODES_X  # Χρησιμοποιούμε το ίδιο για X, Y, Z
        num_layers = Config.NUM_LAYERS
        
        # 1. LIFT: (Batch, 11, X, Y, Z) -> (Batch, 32, X, Y, Z)
        self.lift = nn.Conv3d(in_channels, width, kernel_size=1)

        # 2. BLOCKS: Δημιουργία 4 FNOBlocks (Από 32 κανάλια σε 32 κανάλια)
        self.blocks = nn.ModuleList([
            FNOBlock(width, width, modes, modes, modes) for _ in range(num_layers)
        ])
        
        # 3. POOL: (Batch, 32, X, Y, Z) -> (Batch, 32, 1, 1, 1)
        self.pool = nn.AdaptiveAvgPool3d(1)
        
        # 4. PROJECT: (Batch, 32) -> (Batch, 6)
        self.project = nn.Linear(width, out_channels)

    def forward(self, x):
        # Βήμα 1: Lifting
        x = self.lift(x)
        
        # Βήμα 2: Πέρασμα μέσα από τα FNO Blocks
        for block in self.blocks:
            x = block(x)
            
        # Βήμα 3: Pooling (Συμπίεση του χώρου σε ένα σημείο)
        x = self.pool(x)
        
        # Βήμα 4: Flatten (Batch, 32, 1, 1, 1) -> (Batch, 32)
        x = torch.flatten(x, 1)
        
        # Βήμα 5: Projection (Τελική Πρόβλεψη των 6 αριθμών)
        x = self.project(x)

        return x
    