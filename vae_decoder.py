import torch
from torch import nn
from attn_block import SelfAttention, VAE_AttentionBlock
from vae_encoder import VAE_ResidualBlock
class VAE_Decoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            #(Batch_size, 4, height/8, width/8 ) => (Batch_size, 4, height/8, width/8)
            nn.Conv2d(4,4, kernel_size=1, padding=0),
            #(Batch_size, 4, height/8, width/8) => (Batch_size, 4, height/8, width/8)
            nn.Conv2d(4, 512, kernel_size=3, padding=1),
            #(Batch_size, 512, height/8, width/8) => (Batch_size, 512, height/8 width/8)
            VAE_ResidualBlock(512, 512),
            VAE_AttentionBlock(512),
            VAE_ResidualBlock(512, 512),
            VAE_ResidualBlock(512, 512),
            VAE_ResidualBlock(512, 512),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # (Batch_Size, 512, Height / 2, Width / 2) -> (Batch_Size, 512, Height / 2, Width / 2)
            nn.Conv2d(512, 512, kernel_size=3, padding=1), 
            
            # (Batch_Size, 512, Height / 2, Width / 2) -> (Batch_Size, 256, Height / 2, Width / 2)
            VAE_ResidualBlock(512, 256), 
            
            # (Batch_Size, 256, Height / 2, Width / 2) -> (Batch_Size, 256, Height / 2, Width / 2)
            VAE_ResidualBlock(256, 256), 
            
            # (Batch_Size, 256, Height / 2, Width / 2) -> (Batch_Size, 256, Height / 2, Width / 2)
            VAE_ResidualBlock(256, 256), 
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            VAE_ResidualBlock(256, 256),
            VAE_ResidualBlock(256, 128),
            VAE_ResidualBlock(128, 128),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            VAE_ResidualBlock(128, 64),
            VAE_ResidualBlock(64, 64),
            VAE_ResidualBlock(64,32),
            VAE_ResidualBlock(32,32),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 3, kernel_size=1, padding=0)


        )
        
    def forward(self, x):
        x = x/0.18215
        for module in self:
            x = module(x)

        # (Batch_Size, 3, Height, Width)
        return torch.sigmoid(x)