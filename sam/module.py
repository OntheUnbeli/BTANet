import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleCRFWarpFusion(nn.Module):
    """
    多尺度CRF增强的Warp融合模块。
    输入: RGB_feat (B, C, H, W), Depth_feat (B, C, H, W)
    输出: Fused_feat (B, C, H, W)
    """

    def __init__(self, feat_dim=1024, scales=[1, 2, 4], num_heads=4):
        super().__init__()
        self.feat_dim = feat_dim
        self.scales = scales  # 多尺度因子 [1, 2, 4] 表示原图、1/2、1/4
        self.num_scales = len(scales)

        # 多尺度偏移场生成器（从深度生成 [B, 2, h/s, w/s] 偏移）
        self.offset_nets = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(feat_dim, feat_dim // 4, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(feat_dim // 4, 2, 3, padding=1)  # 输出 [dx, dy]
            ) for _ in scales
        ])

        # 多尺度ECRF模块：unary (RGB), pairwise (深度), high-order (跨模态注意力)
        self.ecrf_modules = nn.ModuleList([
            ECRFBlock(feat_dim, num_heads) for _ in scales
        ])

        # 上采样与最终门控融合（输出通道投影到C）
        self.upsample = nn.ModuleList([
            nn.Upsample(scale_factor=s, mode='bilinear', align_corners=True) for s in scales[1:]
        ])
        self.final_gate = nn.Sequential(
            nn.Conv2d(feat_dim * self.num_scales, feat_dim, 1),
            nn.Sigmoid()  # 动态权重
        )
        self.proj = nn.Conv2d(feat_dim, feat_dim, 1)  # 通道投影

    def forward(self, rgb_feat, depth_feat):
        b, c, h, w = rgb_feat.shape
        multi_fused = []

        for i, scale in enumerate(self.scales):
            s_h, s_w = h // scale, w // scale

            # Step 1: 多尺度下采样深度 & 生成偏移场
            depth_s = F.interpolate(depth_feat, size=(s_h, s_w), mode='bilinear')
            offset = self.offset_nets[i](depth_s)  # [B, 2, s_h, s_w]

            # Step 2: 生成采样网格并warp RGB（局部重排）
            rgb_s = F.interpolate(rgb_feat, size=(s_h, s_w), mode='bilinear')
            grid = self._generate_grid(b, s_h, s_w, offset)  # [B, 2, s_h, s_w]
            warped_rgb = F.grid_sample(rgb_s, grid, mode='bilinear', padding_mode='zeros', align_corners=True)

            # Step 3: E CRF融合（warp_RGB + depth_s）
            fused_s = self.ecrf_modules[i](warped_rgb, depth_s)
            multi_fused.append(fused_s)

        # Step 4: 上采样所有尺度到原图大小
        orig_fused = [multi_fused[0]]  # 原尺度无需上采样
        for j in range(1, self.num_scales):
            up_fused = self.upsample[j - 1](multi_fused[j])
            orig_fused.append(up_fused)

        # Step 5: 门控加权融合 & 投影
        cat_fused = torch.cat(orig_fused, dim=1)  # [B, C*num_scales, H, W]
        gate = self.final_gate(cat_fused)  # [B, C, H, W]
        weighted = sum(g * f for g, f in zip(torch.split(gate, c, dim=1), orig_fused))
        fused = self.proj(weighted)  # [B, C, H, W]

        return fused

    def _generate_grid(self, b, s_h, s_w, offset):
        """生成归一化采样网格 [B, 2, s_h, s_w]"""
        device = offset.device
        grid_x, grid_y = torch.meshgrid(torch.arange(s_w, device=device), torch.arange(s_h, device=device),
                                        indexing='ij')
        grid = torch.stack([grid_x, grid_y], dim=0).float()  # [2, s_h, s_w]
        grid = grid.unsqueeze(0).repeat(b, 1, 1, 1)  # [B, 2, s_h, s_w]
        grid = grid + offset  # 添加偏移
        grid = 2 * grid / torch.tensor([s_w - 1, s_h - 1], device=device).view(1, 2, 1, 1) - 1  # [-1,1]
        return grid


class ECRFBlock(nn.Module):
    """增强CRF块：简化mean-field近似"""

    def __init__(self, dim=1024, num_heads=8):
        super().__init__()
        self.unary_rgb = nn.Conv2d(dim, dim, 1)  # unary: RGB语义
        self.pairwise_depth = nn.Conv2d(dim, dim, 3, padding=1, groups=dim // 8)  # pairwise: 深度空间（分组卷积高效）
        self.high_order_attn = nn.MultiheadAttention(dim, num_heads)  # high-order: 跨模态注意力
        self.fuse = nn.Conv2d(dim * 3, dim, 1)  # 融合三势

    def forward(self, warped_rgb, depth_s):
        unary = self.unary_rgb(warped_rgb)  # 颜色/语义势
        pairwise = self.pairwise_depth(depth_s)  # 空间一致性势

        # High-order: 展平为序列，注意力交互
        b, c, sh, sw = warped_rgb.shape
        rgb_flat = warped_rgb.flatten(2).transpose(1, 2)  # [B, sh*sw, C]
        depth_flat = depth_s.flatten(2).transpose(1, 2)
        ho, _ = self.high_order_attn(rgb_flat, depth_flat, depth_flat)  # [B, seq, C]
        ho = ho.transpose(1, 2).view(b, c, sh, sw)  # 恢复空间

        # CRF近似融合（加权求和 + softmax-like）
        combined = torch.cat([unary, pairwise, ho], dim=1)
        fused = self.fuse(combined)
        return F.relu(fused)  # 非负输出


class UnderwaterEnhanceECRFFusion(nn.Module):
    """
    水下RGB智能加权增强 + ECRF 融合模块。
    - 增强: 亮区少增强 (抑制反光), 暗区多增强 (提亮阴影)。
    - 融合: ECRF (unary/pairwise/high-order)。
    输入: RGB_feat (B, C, H, W), Depth_feat (B, C, H, W)
    输出: Fused_feat (B, C, H, W)
    """

    def __init__(self, feat_dim=256, num_heads=8):
        super().__init__()
        self.feat_dim = feat_dim
        self.ecrf = ECRFBlock(feat_dim, num_heads)

        # RGB 智能加权: 预测权重图 [B,1,H,W]
        self.enhance_net = nn.Sequential(
            nn.Conv2d(1, feat_dim // 8, 3, padding=1),  # 输入亮度图
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim // 8, 1, 3, padding=1),  # 输出权重
            nn.Sigmoid()  # [0,1]
        )
        self.alpha = nn.Parameter(torch.tensor(0.3))  # 增强强度 (暗 +alpha, 亮 -alpha/2)

    def forward(self, rgb_feat, depth_feat):
        B, C, H, W = rgb_feat.shape
        device = rgb_feat.device

        # Step 1: RGB 智能加权增强
        brightness = rgb_feat.mean(dim=1, keepdim=True)  # [B,1,H,W] 亮度
        global_mean = brightness.mean(dim=[2, 3], keepdim=True)
        rel_bright = (brightness - global_mean) / (global_mean + 1e-6)  # 相对 [-1~1]

        weight = self.enhance_net(brightness)  # [B,1,H,W] [0,1]
        # 逻辑: 亮区 (rel>0) 权重 = 1 - alpha * weight (少增强)
        # 暗区 (rel<0) 权重 = 1 + alpha * (1 - weight) (多增强)
        bright_mask = (rel_bright > 0).float()
        dark_mask = (rel_bright < 0).float()
        enhance_weight = 1 + bright_mask * (-self.alpha * weight) + dark_mask * (self.alpha * (1 - weight))
        enhanced_rgb = rgb_feat * enhance_weight  # [B,C,H,W]

        # Step 2: ECRF 融合 (增强RGB + Depth)
        fused = self.ecrf(enhanced_rgb, depth_feat)  # [B,C,H,W]

        return fused


if __name__ == '__main__':
    a = torch.randn(4, 1024, 30, 40).cuda()
    b = torch.randn(4, 1024, 30, 40).cuda()
    test = UnderwaterEnhanceECRFFusion(feat_dim=1024).cuda()
    out = test(a, b)
    print(out.shape)