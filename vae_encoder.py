import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE_ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.groupnorm_1 = nn.GroupNorm(32, in_channels)
        self.conv_1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.groupnorm_2 = nn.GroupNorm(32, out_channels)
        self.conv_2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels == out_channels:
            self.residual_layer = nn.Identity()
        else:
            self.residual_layer = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
    
    def forward(self, x):
        # x: (Batch_Size, In_Channels, Height, Width)

        residue = x

        # (Batch_Size, In_Channels, Height, Width) -> (Batch_Size, In_Channels, Height, Width)
        x = self.groupnorm_1(x)
        
        # (Batch_Size, In_Channels, Height, Width) -> (Batch_Size, In_Channels, Height, Width)
        x = F.silu(x)
        
        # (Batch_Size, In_Channels, Height, Width) -> (Batch_Size, Out_Channels, Height, Width)
        x = self.conv_1(x)
        
        # (Batch_Size, Out_Channels, Height, Width) -> (Batch_Size, Out_Channels, Height, Width)
        x = self.groupnorm_2(x)
        
        # (Batch_Size, Out_Channels, Height, Width) -> (Batch_Size, Out_Channels, Height, Width)
        x = F.silu(x)
        
        # (Batch_Size, Out_Channels, Height, Width) -> (Batch_Size, Out_Channels, Height, Width)
        x = self.conv_2(x)
        
        # (Batch_Size, Out_Channels, Height, Width) -> (Batch_Size, Out_Channels, Height, Width)
        return x + self.residual_layer(residue)



class VAE_Encoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            #(B,C,H,W) => (B,32,H,W)
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            VAE_ResidualBlock(32, 32),
            VAE_ResidualBlock(32,32),
            # (B,32,H,W) => (B,32,H/2,W/2)
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=2),
            VAE_ResidualBlock(32,64),
            VAE_ResidualBlock(64,64),
            # (B,32,H/2,W/2) => (B,32,H/4,W/4)
            nn.Conv2d(64,64,kernel_size=3,padding=1, stride=2),
            VAE_ResidualBlock(64,128),
            VAE_ResidualBlock(128,128),
            nn.GroupNorm(8,128),
            nn.SiLU(),
            nn.Conv2d(128, 8, kernel_size=3, padding=1),
            nn.Conv2d(8,8,kernel_size=3,padding=1)   
        )
    
    def forward(self, input, noise):
        for module in self:
            if getattr(module, 'stride' ,None) == (2,2):
                input =  F.pad(input, (0, 1, 0, 1))
            input = module(input)
        mean , log_variance = torch.chunk(input, 2, dim = 1)
        log_variance = log_variance.clamp(min=-30, max= 20)
        variance = torch.exp(log_variance)
        std = torch.sqrt(variance)  
        z = mean + std * noise
        z = z * 0.18215
        return z