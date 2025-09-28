from torch import nn 
from torch.nn import functional as F
import torch
import math
class VAE_AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.groupnorm = nn.GroupNorm(32, channels)
        self.attention = SelfAttention(8, channels)

    def forward(self, x:torch.Tensor):
        residue = x # (Batch_size, Channels, Height, Width)
        x = self.groupnorm(x) # (Batch_size, Channels, Height, Width)
        b, c, h, w = x.shape
        x = x.view(b, c, h*w)
        x = x.transpose(-1,-2) #(Batch_size, Height*Width, Channels)
        x = self.attention(x)
        x = x.transpose(-1,-2)
        x = x.view(b, c, h, w)
        return x + residue


class SelfAttention(nn.Module):
    def __init__(self, n_heads, d_embed, in_proj_bias = True, out_proj_bias = True):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_embed // n_heads
        self.in_proj = nn.Linear(d_embed, 3 * d_embed, bias=in_proj_bias)
        self.out_proj = nn.Linear(d_embed, d_embed, bias=out_proj_bias)

    
    def forward(self, x):
        # (Batch_size, seq_len , dim)
        input_shape = x.shape
        # (Batch_size, seq_len, n_heads, d_head)
        batch_size, sequence_length, d_embed = input_shape
        q, k , v = self.in_proj(x).chunk(3, dim=-1)
        q = q.view(batch_size, sequence_length, self.n_heads, self.d_head)
        k = k.view(batch_size, sequence_length, self.n_heads, self.d_head)
        v = v.view(batch_size, sequence_length, self.n_heads, self.d_head)
        score = q @ k.transpose(-2, -1)
        mask = torch.ones_like(score, dtype=torch.bool).triu(1) 
            # Fill the upper triangle with -inf
        score.masked_fill_(mask, -torch.inf) 
        weight /= math.sqrt(self.d_head) 

        # (Batch_Size, H, Seq_Len, Seq_Len) -> (Batch_Size, H, Seq_Len, Seq_Len)
        weight = F.softmax(weight, dim=-1) 

        # (Batch_Size, H, Seq_Len, Seq_Len) @ (Batch_Size, H, Seq_Len, Dim / H) -> (Batch_Size, H, Seq_Len, Dim / H)
        output = weight @ v

        # (Batch_Size, H, Seq_Len, Dim / H) -> (Batch_Size, Seq_Len, H, Dim / H)
        output = output.transpose(1, 2) 

        # (Batch_Size, Seq_Len, H, Dim / H) -> (Batch_Size, Seq_Len, Dim)
        output = output.reshape(input_shape) 

        # (Batch_Size, Seq_Len, Dim) -> (Batch_Size, Seq_Len, Dim)
        output = self.out_proj(output) 
        
        # (Batch_Size, Seq_Len, Dim)
        return output
       
class CrossAttention(nn.Module):
    def __init__(self,n_heads, d_embed, d_cross, in_proj_bias = True, out_proj_bias = True):
        super().__init__()
        self.q_proj = nn.Linear(d_embed, d_embed, bias = in_proj_bias)
        self.k_proj = nn.Linear(d_cross, d_embed, bias = in_proj_bias)
        self.v_proj = nn.Linear(d_cross, d_embed, bias = in_proj_bias)
        self.out_proj = nn.Linear(d_embed, d_embed, bias = out_proj_bias)
        self.n_heads = n_heads
        self.d_head = d_embed // n_heads

    def forward(self, x, context):
        input_shape = x.shape
        batch_size, sequence_length, d_embed = input_shape
        q = self.q_proj(x).view(batch_size, sequence_length, self.n_heads, self.d_head) # (Batch_size, Seq_len, H, D/H)
        k = self.k_proj(context).view(batch_size, -1, self.n_heads, self.d_head) # (Batch_size, Seq_len, H, D/H)
        v = self.v_proj(context).view(batch_size, -1, self.n_heads, self.d_head) # (Batch_size, Seq_len, H, D/H)
        q = q.transpose(1, 2) # (Batch_size, H, Seq_len, D/H)
        k = k.transpose(1, 2) # (Batch_size, H, Seq_len, D/H)
        v = v.transpose(1, 2) # (Batch_size, H, Seq_len, D/H)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head) # (Batch_size, H, Seq_len, Seq_len)
        attn = F.softmax(scores, dim=-1) # (Batch_size, H, Seq_len, Seq_len)
        output = attn @ v # (Batch_size, H, Seq_len, D/H)
        output = output.transpose(1, 2) # (Batch_size, Seq_len, H, D/H)
        output = output.view(batch_size, sequence_length, d_embed) # (Batch_size, Seq_len, D)
        output = self.out_proj(output)
        return output