"""Small 64x64 Vision Transformer; all parameters initialized from scratch."""
import torch
from torch import nn

class ViT64(nn.Module):
    def __init__(self, patch_size=8, embed_dim=192, depth=6, heads=3,
                 mlp_dim=512, dropout=0.1, num_classes=10):
        super().__init__()
        assert 64 % patch_size == 0 and embed_dim % heads == 0
        self.patch_size = patch_size
        self.num_patches = (64 // patch_size) ** 2
        self.patch_projection = nn.Linear(3 * patch_size**2, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.num_patches+1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        # Construct independently; avoid identical cloned initial weights.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=heads,
                dim_feedforward=mlp_dim, dropout=dropout, activation="gelu",
                batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def patchify(self, x):
        b,c,h,w = x.shape
        p = self.patch_size
        assert (c,h,w)==(3,64,64)
        # (B,C,8,8,8,8) -> (B,8,8,C,8,8) -> (B,64,192)
        return x.reshape(b,c,h//p,p,w//p,p).permute(0,2,4,1,3,5).reshape(b,self.num_patches,c*p*p)

    def forward(self, x):
        x = self.patch_projection(self.patchify(x))
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = self.dropout(torch.cat((cls,x), dim=1) + self.pos_embedding)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:,0]))  # raw logits; CE applies log-softmax
