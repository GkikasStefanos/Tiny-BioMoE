# Tiny-BioMoE: a Lightweight Embedding Model for Biosignal Analysis

from collections import OrderedDict

import torch
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel


#%% Encoder-1
class SpectralGating(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.complex_weight = nn.Parameter(torch.randn(size, size // 2 + 1, dim, 2) * 0.02)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.view(B, H, W, C).to(torch.float32)
        x = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
        x = x * torch.view_as_complex(self.complex_weight.float())
        x = torch.fft.irfft2(x, s=(H, W), dim=(1, 2), norm='ortho')
        return x.reshape(B, N, C).to(self.complex_weight.dtype)


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k, v = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class ClassAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.kv = nn.Linear(dim, dim * 2)
        self.q = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        k, v = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q = self.q(x[:, :1]).reshape(B, self.num_heads, 1, C // self.num_heads)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, 1, C)
        return self.proj(x)


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        return self.dwconv(x).flatten(2).transpose(1, 2)


class ConvFFN(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = DWConv(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x, H, W):
        x = self.dwconv(self.fc1(x), H, W)
        return self.fc2(self.act(x))


class FFN(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, size, spectral):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = SpectralGating(dim, size) if spectral else Attention(dim, num_heads)
        self.mlp = ConvFFN(dim, dim * mlp_ratio)

    def forward(self, x, H, W):
        x = x + self.attn(self.norm1(x), H, W)
        x = x + self.mlp(self.norm2(x), H, W)
        return x


class ClassBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = ClassAttention(dim, num_heads)
        self.mlp = FFN(dim, dim * mlp_ratio)

    def forward(self, x):
        cls = x[:, :1]
        cls = cls + self.attn(self.norm1(x))
        cls = cls + self.mlp(self.norm2(cls))
        return cls


class Stem(nn.Module):
    def __init__(self, hidden_dim, out_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, hidden_dim, 7, 2, 3, bias=False), nn.BatchNorm2d(hidden_dim), nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, bias=False), nn.BatchNorm2d(hidden_dim), nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, bias=False), nn.BatchNorm2d(hidden_dim), nn.ReLU())
        self.proj = nn.Conv2d(hidden_dim, out_dim, 3, 2, 1)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x = self.proj(self.conv(x))
        H, W = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


class DownSample(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, out_dim, 3, 2, 1)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x = self.proj(x)
        H, W = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


class Encoder1(nn.Module):
    def __init__(self):
        super().__init__()
        dims, heads, ratios = [64, 128, 320, 96], [2, 4, 10, 16], [8, 8, 4, 4]
        for i in range(4):
            patch_embed = Stem(32, dims[0]) if i == 0 else DownSample(dims[i - 1], dims[i])
            block = nn.ModuleList([Block(dims[i], heads[i], ratios[i], size=56 // 2 ** i, spectral=i < 2)])
            setattr(self, f'patch_embed{i + 1}', patch_embed)
            setattr(self, f'block{i + 1}', block)
            setattr(self, f'norm{i + 1}', nn.LayerNorm(dims[i], eps=1e-6))
        self.post_network = nn.ModuleList([ClassBlock(dims[-1], heads[-1], ratios[-1])])

    def forward(self, x):
        B = x.shape[0]
        for i in range(4):
            x, H, W = getattr(self, f'patch_embed{i + 1}')(x)
            x = getattr(self, f'block{i + 1}')[0](x, H, W)
            if i < 3:
                x = getattr(self, f'norm{i + 1}')(x)
                x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        x = torch.cat((x.mean(dim=1, keepdim=True), x), dim=1)
        x = self.post_network[0](x)
        return self.norm4(x[:, 0])  # [B, 96]


#%% Encoder-2
def conv_bn(in_dim, out_dim, kernel=1, stride=1, groups=1):
    conv = nn.Conv2d(in_dim, out_dim, kernel, stride, kernel // 2, groups=groups, bias=False)
    return nn.Sequential(OrderedDict(c=conv, bn=nn.BatchNorm2d(out_dim)))


class Skip(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return x + self.m(x)


def spatial_mixer(dim):
    ffn = OrderedDict(pw1=conv_bn(dim, dim * 2), act=nn.ReLU(), pw2=conv_bn(dim * 2, dim))
    return Skip(conv_bn(dim, dim, 3, groups=dim)), Skip(nn.Sequential(ffn))


class WaterfallAttention(nn.Module):
    def __init__(self, dim, num_heads, window):
        super().__init__()
        self.window = window
        self.dims = [16, 16, dim // num_heads]  # q, k, v
        self.qkvs = nn.ModuleList([conv_bn(dim // num_heads, sum(self.dims)) for _ in range(num_heads)])
        self.dws = nn.ModuleList([conv_bn(16, 16, kernel, groups=16) for kernel in [7, 5, 3, 3][:num_heads]])
        self.proj = nn.Sequential(nn.ReLU(), conv_bn(dim, dim))

        # one learned bias for every distance between two positions
        pos = torch.arange(window ** 2)
        row, col = pos // window, pos % window
        distance = (row[:, None] - row).abs() * window + (col[:, None] - col).abs()
        self.attention_biases = nn.Parameter(torch.zeros(num_heads, window ** 2))
        self.register_buffer('attention_bias_idxs', distance)

    def head(self, i, x):
        q, k, v = self.qkvs[i](x).split(self.dims, dim=1)
        q, k, v = [t.flatten(2).transpose(1, 2) for t in (self.dws[i](q), k, v)]  # [windows, positions, dim]
        bias = self.attention_biases[i][self.attention_bias_idxs]
        attn = (q @ k.transpose(1, 2) / 16 ** 0.5 + bias).softmax(dim=-1)
        return (attn @ v).transpose(1, 2).reshape(x.shape)

    def forward(self, x):
        B, C, H, W = x.shape
        n, w = H // self.window, self.window
        x = x.reshape(B, C, n, w, n, w).permute(0, 2, 4, 1, 3, 5).flatten(0, 2)  # split into windows

        out, heads = 0, []
        for i, part in enumerate(x.chunk(len(self.qkvs), dim=1)):
            out = self.head(i, part + out)  # every head also gets the output of the previous one
            heads.append(out)

        x = self.proj(torch.cat(heads, dim=1))
        return x.reshape(B, n, n, C, w, w).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)


class ChannelGate(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, hidden_dim, 1)
        self.fc2 = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        gate = self.fc1(x.mean(dim=(2, 3), keepdim=True)).relu()
        return x * self.fc2(gate).sigmoid()


def attention_block(dim, num_heads, window):
    dw0, ffn0 = spatial_mixer(dim)
    dw1, ffn1 = spatial_mixer(dim)
    attn = OrderedDict(attn=WaterfallAttention(dim, num_heads, window))
    return nn.Sequential(OrderedDict(dw0=dw0, ffn0=ffn0, mixer=Skip(nn.Sequential(attn)), dw1=dw1, ffn1=ffn1))


def stage(in_dim, out_dim, num_heads, window):
    dim = in_dim * 4
    down = OrderedDict(conv1=conv_bn(in_dim, dim), act1=nn.ReLU(),
                       conv2=conv_bn(dim, dim, 3, 2, groups=dim), act2=nn.ReLU(),
                       se=ChannelGate(dim, in_dim), conv3=conv_bn(dim, out_dim))
    return nn.Sequential(nn.Sequential(*spatial_mixer(in_dim)), nn.Sequential(down),
                         nn.Sequential(*spatial_mixer(out_dim)), attention_block(out_dim, num_heads, window))


class Encoder2(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [3, 24, 48, 96, 192]
        layers = []
        for i in range(4):
            layers += [conv_bn(dims[i], dims[i + 1], 3, 2), nn.ReLU()]
        self.patch_embed = nn.Sequential(*layers[:-1])
        self.blocks1 = nn.Sequential(attention_block(192, 3, 7))
        self.blocks2 = stage(192, 288, 3, 7)
        self.blocks3 = stage(288, 96, 4, 4)

    def forward(self, x):
        x = self.patch_embed(x)    # [B, 192, 14, 14]
        x = self.blocks1(x)        # [B, 192, 14, 14]
        x = self.blocks2(x)        # [B, 288, 7, 7]
        x = self.blocks3(x)        # [B, 96, 4, 4]
        return x.mean(dim=(2, 3))  # [B, 96]


#%% Model
class TinyBioMoEConfig(PretrainedConfig):
    model_type = 'tinybiomoe'


class TinyBioMoE(PreTrainedModel):
    config_class = TinyBioMoEConfig
    _no_split_modules = ['Encoder1', 'Encoder2']  # each of these stays on one GPU

    def __init__(self, config):
        super().__init__(config)
        self.model_2 = Encoder1()
        self.model_4 = Encoder2()
        self.layer_norm_1 = nn.LayerNorm((3, 224, 224))
        self.layer_norm_2 = nn.LayerNorm(96)
        self.layer_norm_3 = nn.LayerNorm(96)
        self.layer_norm_4 = nn.LayerNorm(192)
        self.fcn = nn.Sequential(nn.ELU(), nn.Linear(96, 96), nn.Hardtanh(0, 1))
        self.post_init()

    def forward(self, pixel_values):  # [B, 3, 224, 224]
        x = self.layer_norm_1(pixel_values)
        out2 = self.layer_norm_2(self.model_2(x))
        out4 = self.layer_norm_2(self.model_4(x))
        out2 = self.layer_norm_3(out2 * self.fcn(out2))
        out4 = self.layer_norm_3(out4 * self.fcn(out4))
        return self.layer_norm_4(torch.cat((out2, out4), dim=1))  # [B, 192]
