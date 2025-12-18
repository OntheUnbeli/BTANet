import torch
import torch.nn as nn
import torch.nn.functional as F
from CLIP import clip  # 需要安装 CLIP 库
from CLIP.clip import clip
from MLPDecoder import DecoderHead
from sam2.build_sam import build_sam2
from module import MultiScaleCRFWarpFusion, UnderwaterEnhanceECRFFusion

# suim 类别列表（41 个，包括背景类；可调整为中文或精确列表）
SUIM_categories = [
    {"id": 0, "name": "water body background"},  # 背景类（如果需要）
    {"id": 1, "name": "human diver"},
    {"id": 2, "name": "aquatic plants or flora"},
    {"id": 3, "name": "underwater wrecks or ruins"},
    {"id": 4, "name": "underwater robot or instrument"},
    {"id": 5, "name": "coral reefs or invertebrates"},
    {"id": 6, "name": "fish or vertebrates"},
    {"id": 7, "name": "the sea floor or rocks"},
]

class Adapter(nn.Module):
    def __init__(self, blk) -> None:
        super(Adapter, self).__init__()
        self.block = blk
        dim = blk.attn.qkv.in_features
        self.prompt_learn = nn.Sequential(
            nn.Linear(dim, 32),
            nn.ReLU(),
            nn.Linear(32, dim),
        )

    def forward(self, x):
        prompt = self.prompt_learn(x)
        promped = x + prompt
        net = self.block(promped)
        return net

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x

class EnDecoderModel(nn.Module):
    def __init__(self, num_classes=8, checkpoint_path='/media/wby/shuju/Seg_Water/Under2/Sam_prepth2.0/sam2_hiera_large.pt', clip_model="ViT-B/32", prompt='scene'):
        super().__init__()
        model_cfg = "sam2_hiera_l.yaml"
        if checkpoint_path:
            modelR = build_sam2(model_cfg, checkpoint_path)
            modelD = build_sam2(model_cfg, checkpoint_path)
        else:
            modelR = build_sam2(model_cfg, checkpoint_path)
            modelD = build_sam2(model_cfg, checkpoint_path)
        del modelR.sam_mask_decoder
        del modelR.sam_prompt_encoder
        del modelR.memory_encoder
        del modelR.memory_attention
        del modelR.mask_downsample
        del modelR.obj_ptr_tpos_proj
        del modelR.obj_ptr_proj
        del modelR.image_encoder.neck
        del modelD.sam_mask_decoder
        del modelD.sam_prompt_encoder
        del modelD.memory_encoder
        del modelD.memory_attention
        del modelD.mask_downsample
        del modelD.obj_ptr_tpos_proj
        del modelD.obj_ptr_proj
        del modelD.image_encoder.neck
        self.encodeR = modelR.image_encoder.trunk
        self.encodeD = modelD.image_encoder.trunk

        for param in self.encodeR.parameters():
            param.requires_grad = False
        for param in self.encodeD.parameters():
            param.requires_grad = False
        blocksR = []
        for block in self.encodeR.blocks:
            blocksR.append(Adapter(block))
        self.encodeR.blocks = nn.Sequential(*blocksR)
        blocksD = []
        for block in self.encodeD.blocks:
            blocksD.append(Adapter(block))
        self.encodeD.blocks = nn.Sequential(*blocksD)
        factor = 1

        self.conv1 = BasicConv2d(1152*2, 1152//factor, 1)
        self.conv2 = BasicConv2d(576*2, 576//factor, 1)
        self.conv3 = BasicConv2d(288*2, 288//factor, 1)
        self.conv4 = BasicConv2d(144*2, 144//factor, 1)

        self.fuse1 = UnderwaterEnhanceECRFFusion(feat_dim=1152)
        self.fuse2 = UnderwaterEnhanceECRFFusion(feat_dim=576)
        self.fuse3 = UnderwaterEnhanceECRFFusion(feat_dim=288)
        self.fuse4 = UnderwaterEnhanceECRFFusion(feat_dim=144)

        self.mlpdecoder = DecoderHead(in_channels=[144//factor, 288//factor, 576//factor, 1152//factor], num_classes=8)
        self.upsample4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model, _ = clip.load(clip_model, device=self.device)
        self.clip_text_features = self._generate_clip_features(prompt)
        self.clip_projection1 = nn.Linear(144 // factor, 512).to(self.device)
        self.clip_projection2 = nn.Linear(288 // factor, 512).to(self.device)
        self.clip_projection3 = nn.Linear(576 // factor, 512).to(self.device)
        self.clip_projection4 = nn.Linear(1152 // factor, 512).to(self.device)
        self.fuse_conv1 = BasicConv2d(144 // factor + num_classes, 144 // factor, kernel_size=1).to(self.device)
        self.fuse_conv2 = BasicConv2d(288 // factor + num_classes, 288 // factor, kernel_size=1).to(self.device)
        self.fuse_conv3 = BasicConv2d(576 // factor + num_classes, 576 // factor, kernel_size=1).to(self.device)
        self.fuse_conv4 = BasicConv2d(1152 // factor + num_classes, 1152 // factor, kernel_size=1).to(self.device)
        self.moran_threshold = nn.Parameter(torch.tensor(0.1, device=self.device))

    def _generate_clip_features(self, prompt='scene'):
        cat_names = [x['name'] for x in sorted(SUIM_categories, key=lambda x: x['id'])]
        if prompt == 'scene':
            sentences = ['a photo of a {}'.format(x) for x in cat_names]
        elif prompt == 'photo':
            sentences = ['a submerged view of {}'.format(x) for x in cat_names]
        else:
            sentences = ['a ' + x for x in cat_names]

        text = clip.tokenize(sentences).to(self.device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text)
        text_features = text_features / (text_features.norm(dim=-1, keepdim=True) + 1e-6)
        return text_features.float()

    def compute_spatial_alignment(self, image_feats, text_features, B, H, W):
        eps = 1e-6
        D = image_feats.shape[-1]
        K = text_features.shape[0]
        img = image_feats.view(B, H * W, D)
        tf_t = text_features.t()
        raw_sim = torch.matmul(img, tf_t)
        raw_sim = raw_sim.view(B, H, W, K).permute(0, 3, 1, 2)

        n = H * W
        mean = raw_sim.mean(dim=(2, 3), keepdim=True)
        var = raw_sim.var(dim=(2, 3), unbiased=True, keepdim=True) + eps
        dev = raw_sim - mean

        kernel = torch.ones((K, 1, 3, 3), device=raw_sim.device)
        kernel = kernel / (kernel.sum((2, 3), keepdim=True) + eps)
        ones = torch.ones_like(raw_sim)
        sum_w = F.conv2d(ones, kernel, padding=1, groups=K)
        sum_w_x = F.conv2d(raw_sim, kernel, padding=1, groups=K)
        sum_w_dev = F.conv2d(dev, kernel, padding=1, groups=K)
        sum_w_x2 = F.conv2d(raw_sim ** 2, kernel, padding=1, groups=K)
        kernel_sq = kernel ** 2
        sum_w2 = F.conv2d(ones, kernel_sq, padding=1, groups=K)

        sum_w_diff2 = sum_w * (raw_sim ** 2) - 2 * raw_sim * sum_w_x + sum_w_x2
        i_map = (dev * sum_w_dev) / (var + eps)
        global_i = i_map.mean(dim=(2, 3))
        cluster_mask = (global_i > self.moran_threshold).float().unsqueeze(2).unsqueeze(3)

        numer = sum_w_x - mean * sum_w
        denom_inner = (n * sum_w2 - sum_w * sum_w) / max(1, (n - 1))
        denom = torch.sqrt(var * (denom_inner + eps) + eps)
        g_map = numer / (denom + eps)
        g_map = g_map * cluster_mask
        cold_mask = (g_map < -self.moran_threshold.abs()).float()
        g_map = g_map + cold_mask * g_map.abs() * 0.5

        c_map = sum_w_diff2 / (var * sum_w + eps)
        c_clamped = c_map.clamp(0.0, 1.0)
        adjusted = g_map * (1.0 - c_clamped)
        adjusted_map = torch.sigmoid(adjusted)
        return adjusted_map

    def forward(self, rgb, dep, gt=None):
        features_rgb = self.encodeR(rgb)
        features_dep = self.encodeD(dep)
        rf1, rf2, rf3, rf4 = features_rgb
        df1, df2, df3, df4 = features_dep

        # fuse1 = self.conv4(torch.cat([rf1, df1], dim=1))
        # fuse2 = self.conv3(torch.cat([rf2, df2], dim=1))
        # fuse3 = self.conv2(torch.cat([rf3, df3], dim=1))
        # fuse4 = self.conv1(torch.cat([rf4, df4], dim=1))

        fuse1 = self.fuse4(rf1, df1)
        fuse2 = self.fuse3(rf2, df2)
        fuse3 = self.fuse2(rf3, df3)
        fuse4 = self.fuse1(rf4, df4)


        # B, C, H, W = fuse1.shape
        # def process_layer(fuse, proj, fuse_conv):
        #     B, C, H, W = fuse.shape
        #     img_feats = fuse.permute(0, 2, 3, 1).reshape(B * H * W, C)
        #     img_feats = proj(img_feats)
        #     img_feats = img_feats / (img_feats.norm(dim=-1, keepdim=True) + 1e-6)
        #     clip_mask = self.compute_spatial_alignment(img_feats, self.clip_text_features, B, H, W)
        #     fuse = torch.cat([fuse, clip_mask], dim=1)
        #     return fuse_conv(fuse)
        #
        # fuse1 = process_layer(fuse1, self.clip_projection1, self.fuse_conv1)
        # fuse2 = process_layer(fuse2, self.clip_projection2, self.fuse_conv2)
        # fuse3 = process_layer(fuse3, self.clip_projection3, self.fuse_conv3)
        # fuse4 = process_layer(fuse4, self.clip_projection4, self.fuse_conv4)

        fused_list = [fuse1, fuse2, fuse3, fuse4]
        out = self.mlpdecoder(fused_list)
        out = self.upsample4(out)
        return out, fused_list, fuse4

if __name__ == '__main__':
    a = torch.randn(1, 3, 480, 640).cuda()
    b = torch.randn(1, 3, 480, 640).cuda()
    model = EnDecoderModel()
    model.cuda()
    output = model(a, b)
    print(output[0].size())
    from thop import profile
    flops, params = profile(model, inputs=(a, b))
    print('Flops', flops / 1e9, 'G')
    print('Params: ', params / 1e6, 'M')
