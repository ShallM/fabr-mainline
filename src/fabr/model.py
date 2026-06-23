

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyRefinerUNet(nn.Module):






    def __init__(self, in_channels: int = 10, base_channels: int = 32, out_channels: int = 1) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c * 4, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)
        self.head = nn.Conv2d(c, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class TwoStreamRefinerUNet(nn.Module):


    def __init__(
        self,
        in_channels: int = 17,
        base_channels: int = 48,
        out_channels: int = 1,
        rgb_channels: int = 3,
    ) -> None:
        super().__init__()
        if in_channels <= rgb_channels:
            raise ValueError(f"TwoStreamRefinerUNet needs cue channels, got in_channels={in_channels}")
        c = base_channels
        rgb_c = max(8, c // 2)
        cue_c = c - rgb_c
        self.rgb_channels = rgb_channels
        self.rgb_stem = ConvBlock(rgb_channels, rgb_c)
        self.cue_stem = ConvBlock(in_channels - rgb_channels, cue_c)
        self.fuse = ConvBlock(c, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c * 4, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)
        self.head = nn.Conv2d(c, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x[:, : self.rgb_channels, :, :]
        cue = x[:, self.rgb_channels :, :, :]
        e1 = self.fuse(torch.cat([self.rgb_stem(rgb), self.cue_stem(cue)], dim=1))
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class SpatialAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        maxv = torch.amax(x, dim=1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat([avg, maxv], dim=1)))


class AttentionConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, attention: str = "se") -> None:
        super().__init__()
        self.block = ConvBlock(in_ch, out_ch)
        self.se = SqueezeExcite(out_ch) if attention in {"se", "cbam"} else nn.Identity()
        self.spatial = SpatialAttention() if attention == "cbam" else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.se(self.block(x)))


class BoundaryPriorGate(nn.Module):


    def __init__(self, prior_indices: tuple[int, ...], feature_channels: int) -> None:
        super().__init__()
        self.prior_indices = prior_indices
        hidden = min(32, max(8, feature_channels // 2))
        self.net = nn.Sequential(
            nn.Conv2d(len(prior_indices), hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, feature_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor, original_input: torch.Tensor) -> torch.Tensor:
        prior = original_input[:, self.prior_indices, :, :]
        gate = self.net(prior)
        return features * (0.75 + 0.50 * gate)


class InputSEBlock(nn.Module):


    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.se = SqueezeExcite(in_channels, reduction=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(x)


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, c)


def window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int, batch_size: int) -> torch.Tensor:
    x = windows.view(batch_size, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(batch_size, h, w, -1)


class WindowAttention(nn.Module):


    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        if dim % num_heads != 0:
            num_heads = max(1, min(8, dim // 32))
            while dim % num_heads != 0 and num_heads > 1:
                num_heads -= 1
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class SwinBlock(nn.Module):


    def __init__(self, dim: int, num_heads: int = 8, window_size: int = 8, shift_size: int = 0, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pad_h = (self.window_size - h % self.window_size) % self.window_size
        pad_w = (self.window_size - w % self.window_size) % self.window_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, hp, wp = x.shape
        x_hw = x.permute(0, 2, 3, 1).contiguous()
        shortcut = x_hw
        if self.shift_size > 0:
            x_hw = torch.roll(x_hw, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        windows = window_partition(self.norm1(x_hw), self.window_size)
        attn_windows = self.attn(windows)
        x_hw = window_reverse(attn_windows, self.window_size, hp, wp, b)
        if self.shift_size > 0:
            x_hw = torch.roll(x_hw, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        x_hw = shortcut + x_hw
        x_hw = x_hw + self.mlp(self.norm2(x_hw))
        x = x_hw.permute(0, 3, 1, 2).contiguous()
        return x[:, :, :h, :w]


class TransformerBottleneck(nn.Module):


    def __init__(self, dim: int, num_heads: int = 8, depth: int = 2) -> None:
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads if dim % num_heads == 0 else 4,
            dim_feedforward=dim * 3,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.pos = nn.Parameter(torch.zeros(1, 1024, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        if tokens.shape[1] <= self.pos.shape[1]:
            tokens = tokens + self.pos[:, : tokens.shape[1], :]
        tokens = self.encoder(tokens)
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class SwinUNetRefiner(nn.Module):


    def __init__(self, in_channels: int = 26, base_channels: int = 48, out_channels: int = 2, input_se: bool = False) -> None:
        super().__init__()
        c = base_channels
        self.input_gate = InputSEBlock(in_channels) if input_se else nn.Identity()
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c * 4, c * 8)
        self.swin = nn.Sequential(
            SwinBlock(c * 8, num_heads=8, window_size=8, shift_size=0),
            SwinBlock(c * 8, num_heads=8, window_size=8, shift_size=4),
        )
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)
        self.head = nn.Conv2d(c, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_gate(x)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.swin(self.bottleneck(self.pool(e3)))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class TransUNetRefiner(nn.Module):


    def __init__(self, in_channels: int = 26, base_channels: int = 48, out_channels: int = 2, input_se: bool = False) -> None:
        super().__init__()
        c = base_channels
        self.input_gate = InputSEBlock(in_channels) if input_se else nn.Identity()
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c * 4, c * 8)
        self.compress = nn.Conv2d(c * 8, c * 8, 3, stride=2, padding=1, bias=False)
        self.trans = TransformerBottleneck(c * 8, num_heads=8, depth=2)
        self.expand = nn.ConvTranspose2d(c * 8, c * 8, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)
        self.head = nn.Conv2d(c, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_gate(x)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        t = self.expand(self.trans(self.compress(b)))
        if t.shape[-2:] != b.shape[-2:]:
            t = F.interpolate(t, size=b.shape[-2:], mode="bilinear", align_corners=False)
        b = b + t
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class TinyAttentionRefinerUNet(nn.Module):


    def __init__(
        self,
        in_channels: int = 26,
        base_channels: int = 64,
        out_channels: int = 2,
        attention: str = "se",
        prior_indices: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        c = base_channels
        block_attention = "cbam" if attention == "cbam" else "se"
        self.enc1 = AttentionConvBlock(in_channels, c, block_attention)
        self.enc2 = AttentionConvBlock(c, c * 2, block_attention)
        self.enc3 = AttentionConvBlock(c * 2, c * 4, block_attention)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = AttentionConvBlock(c * 4, c * 8, block_attention)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = AttentionConvBlock(c * 8, c * 4, block_attention)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = AttentionConvBlock(c * 4, c * 2, block_attention)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = AttentionConvBlock(c * 2, c, block_attention)
        self.boundary_gate = None
        if attention == "boundary_gate":
            if prior_indices is None:
                prior_indices = default_boundary_prior_indices(in_channels)
            self.boundary_gate = BoundaryPriorGate(prior_indices, c)
        self.head = nn.Conv2d(c, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        if self.boundary_gate is not None:
            d1 = self.boundary_gate(d1, x)
        return self.head(d1)


def default_boundary_prior_indices(in_channels: int) -> tuple[int, ...]:
                                                     
                                                         
                                                   
    preferred = (9, 10, 13, 20, 21, 22, 23, 24, 25)
    return tuple(idx for idx in preferred if idx < in_channels)


def build_refiner_model(
    in_channels: int,
    base_channels: int,
    out_channels: int,
    model_variant: str = "tiny_unet",
) -> nn.Module:
    if model_variant == "tiny_unet":
        return TinyRefinerUNet(in_channels=in_channels, base_channels=base_channels, out_channels=out_channels)
    if model_variant == "two_stream_unet":
        return TwoStreamRefinerUNet(in_channels=in_channels, base_channels=base_channels, out_channels=out_channels)
    if model_variant == "se_unet":
        return TinyAttentionRefinerUNet(
            in_channels=in_channels,
            base_channels=base_channels,
            out_channels=out_channels,
            attention="se",
        )
    if model_variant == "cbam_unet":
        return TinyAttentionRefinerUNet(
            in_channels=in_channels,
            base_channels=base_channels,
            out_channels=out_channels,
            attention="cbam",
        )
    if model_variant == "boundary_gate_unet":
        return TinyAttentionRefinerUNet(
            in_channels=in_channels,
            base_channels=base_channels,
            out_channels=out_channels,
            attention="boundary_gate",
        )
    if model_variant == "swin_unet":
        return SwinUNetRefiner(
            in_channels=in_channels,
            base_channels=base_channels,
            out_channels=out_channels,
            input_se=False,
        )
    if model_variant == "swin_unet_input_se":
        return SwinUNetRefiner(
            in_channels=in_channels,
            base_channels=base_channels,
            out_channels=out_channels,
            input_se=True,
        )
    if model_variant == "transunet":
        return TransUNetRefiner(
            in_channels=in_channels,
            base_channels=base_channels,
            out_channels=out_channels,
            input_se=False,
        )
    if model_variant == "transunet_input_se":
        return TransUNetRefiner(
            in_channels=in_channels,
            base_channels=base_channels,
            out_channels=out_channels,
            input_se=True,
        )
    raise ValueError(f"Unknown model_variant={model_variant}")
