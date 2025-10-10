import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import torch.nn.functional as F
import math
from einops import rearrange
import torchvision
from torchvision.transforms.functional import to_pil_image


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    
class CINR(nn.Module):
    def __init__(self,in_channel,out_channel):
        super(CINR, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, 3, stride=1,padding=1)
        self.norm1 = nn.InstanceNorm2d(out_channel, affine=True)

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)))
        return y
      


def window_partition(x, window_size):#这个函数的目的是将输入张量 x 划分成窗口，然后将这些窗口按照一定的顺序重新组织成一个新的张量返回
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)#输入张量的形状，将其划分成多个窗口
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)#通过 view 操作将整个张量重新整形成所需的形状，即 (num_windows*B, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):#将划分成窗口的张量重新组织成原始的图像形状
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w],indexing='ij')) # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=True)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=True)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape

        temp = self.qkv_dwconv(self.qkv(x.permute(2,0,1))).permute(1,2,0)
        qkv = temp.reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)  #  * C
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SwinTransformerBlock(nn.Module):
    r""" Swin Transformer Block.

    Args:
        dim (int): Number of input channels.输入通道的数量
        input_resolution (tuple[int]): Input resulotion. 输入分辨率/尺寸
        num_heads (int): Number of attention heads.注意力头的数量
        window_size (int): Window size.窗口大小
        shift_size (int): Shift size for SW-MSA.对输入进行循环位移的大小
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.MLP隐藏层维度与嵌入维度的比率
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.查询和键的缩放因子（如果为None，则使用默认的缩放）
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm,modulator=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"
        if modulator:
            self.modulator = nn.Embedding(window_size*window_size, dim) # modulator
        else:
            self.modulator = None

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            # calculate attention mask for SW-MSA
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)
    
    def with_pos_embed(self, tensor, pos):        
        return tensor if pos is None else tensor + pos

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        # assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)#将其形状重塑为 (B, H, W, C)

        # cyclic shift
        if self.shift_size > 0:#对输入 x 进行循环位移
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # partition windows窗口划分
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

        # with_modulator
        if self.modulator is not None:
            wmsa_in = self.with_pos_embed(x_windows,self.modulator.weight)
        else:
            wmsa_in = x_windows

        # W-MSA/SW-MSA 窗口划分后的窗口化注意力模块（WindowAttention）被应用于划分的窗口
        attn_windows = self.attn(wmsa_in, mask=self.attn_mask)  # nW*B, window_size*window_size, C

        # merge windows 将窗口化的注意力特征 attn_windows 重新组合成原始形状，并通过 window_reverse 函数得到最终的输出 shifted_x
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)

        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift8* 根据 shift_size 的值，对输出 shifted_x 进行逆循环位移，得到最终的输出 x。
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)#第一个残差连接
        x = x + self.drop_path(self.mlp(self.norm2(x)))#第二个残差连接

        return x


class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args: 进行特征的合并 PatchMerging 层的作用是将输入特征进行拆分、合并和降维
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)#首先，将输入张量 x 的形状从 (B, H*W, C) 转换为 (B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C 将输入张量 x 沿着高度和宽度的维度进行切片
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm(x)
        x = self.reduction(x)

        return x

# Dual up-sample UpSample 模块有两种不同的上采样方式，取决于 scale_factor 的值
class UpSample(nn.Module):
    def __init__(self, input_resolution, in_channels, scale_factor):
        super(UpSample, self).__init__()
        self.input_resolution = input_resolution
        self.factor = scale_factor


        if self.factor == 2:#模块会采用两种不同的上采样方式（PixelShuffle 和 bilinear）后，将它们的结果进行拼接 conv 进行通道数的减半
            self.conv = nn.Conv2d(in_channels, in_channels//2, 1, 1, 0, bias=False)
            self.up_p = nn.Sequential(nn.Conv2d(in_channels, 2*in_channels, 1, 1, 0, bias=False),
                                      nn.PReLU(),
                                      nn.PixelShuffle(scale_factor),
                                      nn.Conv2d(in_channels//2, in_channels//2, 1, stride=1, padding=0, bias=False))

            self.up_b = nn.Sequential(nn.Conv2d(in_channels, in_channels, 1, 1, 0),
                                      nn.PReLU(),
                                      nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False),
                                      nn.Conv2d(in_channels, in_channels // 2, 1, stride=1, padding=0, bias=False))
        elif self.factor == 0: # enhance 采用 "enhance" 模式。在这种情况下，输入张量 x 被分别通过两种上采样方式（PixelShuffle 和 bilinear）后，结果进行拼接 conv 进行通道数的减半
            self.conv = nn.Conv2d(2*in_channels, in_channels, 1, 1, 0, bias=False)
            self.up_p = nn.Sequential(nn.Conv2d(in_channels, 4 * in_channels, 1, 1, 0, bias=False),
                                      nn.PReLU(),
                                      nn.PixelShuffle(2), # old: scale_factor
                                      nn.Conv2d(in_channels, in_channels, 1, 1, 0, bias=False))

            self.up_b = nn.Sequential(nn.Conv2d(in_channels, in_channels, 1, 1, 0),
                                      nn.PReLU(),
                                      nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                      nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        """
        x: B, L = H*W, C
        """
        if type(self.input_resolution) == int:
            H = self.input_resolution
            W = self.input_resolution

        elif type(self.input_resolution) == tuple:
            H, W = self.input_resolution

        B, L, C = x.shape
        x = x.view(B, H, W, C)  # B, H, W, C
        x = x.permute(0, 3, 1, 2)  # B, C, H, W
        x_p = self.up_p(x)  # pixel shuffle
        x_b = self.up_b(x)  # bilinear
        out = self.conv(torch.cat([x_p, x_b], dim=1))
        out = out.permute(0, 2, 3, 1)  # B, H, W, C
        if self.factor == 2:
            out = out.view(B, -1, C // 2)#最终，将结果的形状转换回 (B, H, W, C) 或 (B, H/2, W/2, C/2)（具体取决于是否为因子为 2 的上采样）

        return out


class BasicLayer(nn.Module):#包含了一个基本的 Swin Transformer 阶段的实现，构建了一个包含多个 SwinTransformerBlock 块的模块列表 
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer,modulator=False)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class BasicLayer_up(nn.Module):#与之前的 BasicLayer 不同，这里添加了一个上采样 (Upsample) 操作
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, upsample=None, use_checkpoint=False,modulator=True):#新增了 upsample 参数，用于指定在层的末尾是否应该进行上采样

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer,modulator=True)
            for i in range(depth)])

        # patch merging layer
        if upsample is not None:
            self.upsample = UpSample(input_resolution, in_channels=dim, scale_factor=2)
        else:
            self.upsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.upsample is not None:#在前向传播函数中，如果指定了 upsample，则在所有块之后应用上采样操作
            x = self.upsample(x)
        return x


class PatchEmbed(nn.Module):#将图像转换为分块嵌入
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops 

class Attention(nn.Module):
    def __init__(self):
        super(Attention, self).__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, query_layer, key_layer, value_layer):
        C = query_layer.size()[-1]
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(C)
        attention_probs = self.softmax(attention_scores)
        attention_out = torch.matmul(attention_probs, value_layer)
        return attention_out

class Spatial_Inter_SA(nn.Module):
    def __init__(self, dim, head_num):
        super(Spatial_Inter_SA, self).__init__()
        self.dim_prime = dim // 2
        self.head_num = head_num
        self.head_dim = self.dim_prime // self.head_num
        self.attention_norm = nn.LayerNorm(dim)
        self.conv_h = nn.Conv2d(dim, 3 * self.dim_prime, kernel_size=1, padding=0)
        self.conv_v = nn.Conv2d(dim, 3 * self.dim_prime, kernel_size=1, padding=0)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Linear(dim, dim)
        self.fuse_out = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.attn = Attention()

    def forward(self, x):
        b, c, h, w = x.size()

        hx = x
        x = x.view(b, c, h * w).permute(0, 2, 1).contiguous()
        x = self.attention_norm(x).permute(0, 2, 1).contiguous()
        x = x.view(b, c, h, w)

        feature_h = self.conv_h(x)
        feature_h = feature_h.view(b, 3, self.dim_prime, h, w)
        feature_h = feature_h.view(b, 3, self.head_num, self.head_dim, h, w)
        feature_h = feature_h.permute(0, 1, 2, 4, 5, 3).contiguous()
        feature_h = feature_h.view(b, 3, self.head_num, h, w * self.head_dim)
        query_h, key_h, value_h = feature_h[:, 0], feature_h[:, 1], feature_h[:, 2]

        feature_v = self.conv_v(x)
        feature_v = feature_v.view(b, 3, self.dim_prime, h, w)
        feature_v = feature_v.view(b, 3, self.head_num, self.head_dim, h, w)
        feature_v = feature_v.permute(0, 1, 2, 5, 4, 3).contiguous()
        feature_v = feature_v.view(b, 3, self.head_num, w, h * self.head_dim)
        query_v, key_v, value_v = feature_v[:, 0], feature_v[:, 1], feature_v[:, 2]

        if h == w:
            query = torch.cat((query_h, query_v), dim=0)
            key = torch.cat((key_h, key_v), dim=0)
            value = torch.cat((value_h, value_v), dim=0)
            attention_output = self.attn(query, key, value)
            attention_output = torch.chunk(attention_output, 2, dim=0)
            attention_output_h = attention_output[0]
            attention_output_v = attention_output[1]

            attention_output_h = attention_output_h.view(b, self.head_num, h, w, self.head_dim)
            attention_output_h = attention_output_h.permute(0, 1, 4, 2, 3).contiguous()
            attention_output_h = attention_output_h.view(b, self.dim_prime, h, w)

            attention_output_v = attention_output_v.view(b, self.head_num, w, h, self.head_dim)
            attention_output_v = attention_output_v.permute(0, 1, 4, 3, 2).contiguous()
            attention_output_v = attention_output_v.view(b, self.dim_prime, h, w)

            attn_out = self.fuse_out(torch.cat((attention_output_h, attention_output_v), dim=1))
        else:
            attention_output_h = self.attn(query_h, key_h, value_h)
            attention_output_v = self.attn(query_v, key_v, value_v)

            attention_output_h = attention_output_h.view(b, self.head_num, h, w, self.head_dim)
            attention_output_h = attention_output_h.permute(0, 1, 4, 2, 3).contiguous()
            attention_output_h = attention_output_h.view(b, self.dim_prime, h, w)

            attention_output_v = attention_output_v.view(b, self.head_num, w, h, self.head_dim)
            attention_output_v = attention_output_v.permute(0, 1, 4, 3, 2).contiguous()
            attention_output_v = attention_output_v.view(b, self.dim_prime, h, w)
            attn_out = self.fuse_out(torch.cat((attention_output_h, attention_output_v), dim=1))

        x = attn_out + hx

        x = x.view(b, c, h * w).permute(0, 2, 1).contiguous()
        hx = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + hx
        x = x.permute(0, 2, 1).contiguous()
        x = x.view(b, c, h, w)

        return x
    
class ResidualBlock(nn.Module):
    def __init__(self, channel_num, dilation=1, group=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channel_num, channel_num, 3, 1, padding=dilation, dilation=dilation, groups=group, bias=False)
        self.norm1 = nn.InstanceNorm2d(channel_num, affine=True)
        self.conv2 = nn.Conv2d(channel_num, channel_num, 3, 1, padding=dilation, dilation=dilation, groups=group, bias=False)
        self.norm2 = nn.InstanceNorm2d(channel_num, affine=True)

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return F.relu(x+y) 

class DRM(nn.Module):
    def __init__(self):
        super(DRM, self).__init__()
        self.conv_in = nn.Conv2d(6, 16, 1, 1, bias=True) 
        self.conv1 = CINR(16,64)     
        self.conv2 = CINR(64,64)
        self.max1=nn.MaxPool2d(2,2)       
        self.conv3 = CINR(64,128)  
        self.max2=nn.MaxPool2d(2,2) 
        self.conv4 = CINR(128,256) 
        self.sa1=ResidualBlock(256,8)
        self.res=ResidualBlock(256)
        self.sa2=ResidualBlock(256,8)
        self.conv5 = CINR(256,256)
        self.deconv2 = nn.ConvTranspose2d(512, 128, 4, 2, 1)  # stride=2的上采样
        self.conv6 = CINR(128,128)
        self.deconv1 = nn.ConvTranspose2d(256, 64, 4, 2, 1)  # stride=2的上采样
        self.conv7 = CINR(64,64)
        self.conv8 = CINR(128,64)        
        self.conv9 = nn.Conv2d(64,3,kernel_size=3,stride=1,padding=1)   
                 
        
    def forward(self, x):
        z = self.conv_in(x)#16*256*256        
        z = self.conv1(z)#64*256*256 
        z1 = self.conv2(z)#64*256*256
        z = self.max1(z1)#64*128*128
        z2= self.conv3(z)#128*128*128
        z=self.max2(z2)#128*64*64
        z3=self.conv4(z)#256*64*64
        z=self.sa1(z3)#256*64*64
        z=self.res(z)#256*64*64
        z=self.sa2(z)#256*64*64
        z4=self.conv5(z)#256*64*64        
        z=torch.cat((z3,z4), dim=1)#512*64*64
        z=self.deconv2(z)#128*128*128
        z5=self.conv6(z)#128*128*128        
        z=torch.cat((z2,z5), dim=1)#256*128*128
        z=self.deconv1(z)#64*256*256
        z6=self.conv7(z)#64*256*256        
        z=torch.cat((z1,z6), dim=1)#128*256*256
        z=self.conv8(z)#64*256*256               
        z=F.relu(self.conv9(z))
        return z  

# inputs: x(b c h w) z(b m d)
# output: x(b c h w)
class Former2Mobile(nn.Module):
    def __init__(self, dim, heads, channel, dropout=0.):
        super(Former2Mobile, self).__init__()
        inner_dim = heads * channel
        self.heads = heads#8
        self.to_k = nn.Linear(dim, inner_dim)#trans维度和cnn维度
        self.to_v = nn.Linear(dim, inner_dim)
        self.attend = nn.Softmax(dim=-1)
        self.scale = channel ** -0.5

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, channel),
            nn.Dropout(dropout)
        )

    def forward(self, x, z):
        b, m, d = z.shape #b,h*w,c
        b, c, h, w = x.shape  
        q = x.contiguous().view(b, c, h*w).transpose(1, 2).unsqueeze(1)  # (b, 1, h*w, c)   
        k = self.to_k(z).view(b, self.heads, h*w, c)
        v = self.to_v(z).view(b, self.heads, h*w, c)
        dots = q @ k.transpose(2, 3) * self.scale#(b, 1, h*w, c)
        attn = self.attend(dots)
        out = attn @ v
        out = rearrange(out, 'b h l c -> b l (h c)')#(b, h*w, heads * c)
        out = self.to_out(out)#(b, h*w, channel)
        out = out.view(b, c, h, w)#(b, c, h, w)
        return x + out

class DRM1(nn.Module):
    def __init__(self):
        super(DRM1, self).__init__()
        self.conv_in = nn.Conv2d(32, 32, 1, 1, bias=True) 
        self.conv1 = CINR(32,64)     
        self.conv2 = CINR(64,64)
        self.max1=nn.MaxPool2d(2,2)     
        
        self.fusion1=Former2Mobile(64,1,64)
              
        
        
    def forward(self, x,z):#####输入是patchpartition后的x [2,16384,32]
        B, L, C = x.shape
        x = x.view(B, 128, 128, C)  # B, H, W, C        
        x = x.permute(0, 3, 1, 2)  # B, C, H, W 可以开始正常卷积了  [2,32,128,128]
        ##转换           
        x = self.conv_in(x)#32*128*128        
        x = self.conv1(x)#64*128*128        
        x = self.max1(x)#64*64*64
        out1=x #64*64*64
        #print(out1.shape)            
        out1=self.fusion1(out1,z) 
        out1 = out1.contiguous().permute(0, 2, 3, 1).reshape(B, -1, 64 )  # B, H, W, C     
        
        
        return out1,x
    
class DRM2(nn.Module):
    def __init__(self):
        super(DRM2, self).__init__()                  
        self.conv3 = CINR(64,128)  
        self.max2=nn.MaxPool2d(2,2)            
        self.fusion2=Former2Mobile(64,1,64)           
        
        
    def forward(self, x,z):#####输入是x #64*64*64
        B, C,H,W= x.shape
        x= self.conv3(x)#128*64*64
        x=self.max2(x)#128*32*32
        out2=x  #128*32*32       
                
        out2 = out2.contiguous().permute(0, 2, 3, 1).reshape(B, -1, 128 )  # B, H, W,C            
        
        return out2    


class THNet(nn.Module):
    def __init__(self, opt):
        super(THNet, self).__init__()
        self.img_size = opt['IMG_SIZE']
        self.in_chans = opt['IN_CHANS']
        self.out_chans = opt['OUT_CHANS']
        self.patch_size = opt['PATCH_SIZE']
        self.depths = opt['DEPTH_EN']
        self.num_layers = len(self.depths)
        self.embed_dim = opt['EMB_DIM']
        self.ape = opt['APE']#网络未添加绝对位置编码
        self.patch_norm = opt['PATCH_NORM']
        self.num_features = int(self.embed_dim * 2 ** (self.num_layers - 1))
        self.num_features_up = int(self.embed_dim * 2)
        self.mlp_ratio = opt['MLP_RATIO']
        self.qkv_bias = opt['QKV_BIAS']
        self.qk_scale = opt['QK_SCALE']
        self.num_heads = opt['HEAD_NUM']
        self.window_size = opt['WIN_SIZE']
        self.drop_rate = opt['DROP_RATE']
        self.drop_path_rate = opt['DROP_PATH_RATE']
        self.attn_drop_rate = opt['ATTN_DROP_RATE']
        self.use_checkpoint = opt['USE_CHECKPOINTS']

        self.prelu = nn.PReLU()
        self.norm_layer = nn.LayerNorm
        self.conv_first = nn.Conv2d(in_channels=self.in_chans, out_channels=self.embed_dim, kernel_size=3, stride=1, padding=1)

        # split image into non-overlapping patches 将输入图像分块嵌入
        self.patch_embed = PatchEmbed(
            img_size= self.img_size, patch_size=self.patch_size, in_chans=self.embed_dim, embed_dim=self.embed_dim,
            norm_layer=self.norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, self.embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=self.drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, sum(self.depths))]  # stochastic depth decay rule

        # build encoder and bottleneck layers 使用 BasicLayer 模块构建编码器（layers）
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):#(4)
            layer = BasicLayer(dim=int(self.embed_dim * 2 ** i_layer),#当前层的输入通道数
                               input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                 patches_resolution[1] // (2 ** i_layer)),
                               depth=self.depths[i_layer], # 当前层的块数（blocks）
                               num_heads=self.num_heads[i_layer],
                               window_size=self.window_size,
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=self.qkv_bias, qk_scale=self.qk_scale,
                               drop=self.drop_rate, attn_drop=self.attn_drop_rate,
                               drop_path=dpr[sum(self.depths[:i_layer]):sum(self.depths[:i_layer + 1])],
                               norm_layer=self.norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,# 如果不是最后一层，使用 PatchMerging 进行下采样 0,1,2
                               use_checkpoint=self.use_checkpoint)
            self.layers.append(layer)
        
        # build decoder layers 使用 BasicLayer_up 模块构建解码器（layers_up），其中包括上采样和拼接操作
        self.layers_up = nn.ModuleList() #  用于存储解码器层的列表
        self.concat_back_dim = nn.ModuleList() # 用于存储拼接操作的线性层列表
        for i_layer in range(self.num_layers):
            concat_linear = nn.Linear(2 * int(self.embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                                      int(self.embed_dim * 2 ** (
                                              self.num_layers - 1 - i_layer))) if i_layer > 0 else nn.Identity()
            if i_layer == 0: # 如果是第一层，创建上采样层
                layer_up = UpSample(input_resolution=patches_resolution[0] // (2 ** (self.num_layers - 1 - i_layer)),
                                    in_channels=int(self.embed_dim * 2 ** (self.num_layers - 1 - i_layer)), scale_factor=2)#0
            else:## 如果不是第一层，创建 BasicLayer_up 层
                layer_up = BasicLayer_up(dim=int(self.embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                                         input_resolution=(
                                             patches_resolution[0] // (2 ** (self.num_layers - 1 - i_layer)),
                                             patches_resolution[1] // (2 ** (self.num_layers - 1 - i_layer))),
                                         depth=self.depths[(self.num_layers - 1 - i_layer)],
                                         num_heads=self.num_heads[(self.num_layers - 1 - i_layer)],
                                         window_size=self.window_size,
                                         mlp_ratio=self.mlp_ratio,
                                         qkv_bias=self.qkv_bias, qk_scale=self.qk_scale,
                                         drop=self.drop_rate, attn_drop=self.attn_drop_rate,
                                         drop_path=dpr[sum(self.depths[:(self.num_layers - 1 - i_layer)]):sum(
                                             self.depths[:(self.num_layers - 1 - i_layer) + 1])],
                                         norm_layer=self.norm_layer,
                                         upsample=UpSample if (i_layer < self.num_layers - 1) else None,#非最后一层上采样1，2
                                         use_checkpoint=self.use_checkpoint,modulator=True)
            self.layers_up.append(layer_up)
            self.concat_back_dim.append(concat_linear)       
        

        self.norm = self.norm_layer(self.num_features)
        self.norm_up = self.norm_layer(self.embed_dim)

        # final_upsample
        self.up = UpSample(input_resolution=(self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size),  #将划分后的图像转换为常规图像 模式0
                           in_channels=self.embed_dim, scale_factor=0)         
        self.output = nn.Conv2d(in_channels=self.embed_dim, out_channels=self.out_chans, kernel_size=3, stride=1,padding=1, bias=False)  # kernel = 1
        self.apply(self._init_weights)

        self.cnn1=DRM1()
        self.cnn2=DRM2()

        self.unet=DRM()
        self.outout=nn.Conv2d(6, 3, 1, 1, 0, bias=False)


    def _init_weights(self, m):  # 初始化模型权重的函数
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}# 返回不进行权重衰减的参数

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}# 返回不进行权重衰减的关键字参数

    # Encoder and Bottleneck# 编码器和瓶颈的前向传播
    def forward_features(self, x):
        residual = x #保存输入作为残差项
        x = self.patch_embed(x) #将输入映射成patch表示
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)  
        cnnin=x
        
        #print(out1.shape,out2.shape)
        x_downsample = []  # 存储下采样层的输出

        for i,layer in enumerate(self.layers):
            x_downsample.append(x) # 将当前层的输出添加到下采样层列表中 用于后序的跳跃连接
            if i==0:
                x = layer(x) # 经过编码器或瓶颈的一层
                out1,cnn=self.cnn1(cnnin,x) 
                x=x+out1               
                
            elif i==1:
                x=layer(x)
                out2=self.cnn2(cnn,x)
                x=x+out2
            else:
                x=layer(x)
           
            #print(x.shape)        

        x = self.norm(x)  # B L C  [2, 256, 256]        
        return x, residual, x_downsample

    # Dencoder and Skip connection
    def forward_up_features(self, x, x_downsample):
        for inx, layer_up in enumerate(self.layers_up):# 解码器和跳跃连接的前向传播
            if inx == 0:
                x = layer_up(x)#对x上采样
            else:
                # print(x.shape)
                # print(x_downsample[3-inx].shape)
                x = torch.cat([x, x_downsample[3-inx]], -1)  # concat last dimension 1，2，3对x进行cat连接               
                
                x = self.concat_back_dim[inx](x) # cat后经过拼接线性层
                x = layer_up(x)## 经过解码器的一层

        x = self.norm_up(x)  # B L C

        return x


    def up_enhance(self, x):## 上采
        x = self.up(x)
        x = x.permute(0, 3, 1, 2)  # B,C,H,W
        return x

    def forward(self, x):
        if self.in_chans == 1:
            x = x.repeat(1, 3, 1, 1)
        z=x#记录输入状态
        x = self.conv_first(x)
        x, residual, x_downsample = self.forward_features(x)
        x = self.forward_up_features(x, x_downsample)        
        x = self.up_enhance(x)        
        out = self.output(x)  
        inter=out
        z=torch.cat([out,z],1)        
        z=self.unet(z)          
        out=torch.cat([out,z],1)        
        out=F.relu(self.outout(out))
        return z,inter