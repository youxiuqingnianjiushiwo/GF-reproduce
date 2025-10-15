import torch
import torch.nn as nn
import torch.nn.functional as F

class ActionControlModule(nn.Module):
    # 压缩率 r ，窗口大小 w
    # key_action_size取4是因为scs有4种状态(0-3)，mouse_action_size取2是因为鼠标有2个连续值
    def __init__(self, feature_dim, r, w, key_action_size=4, mouse_action_size=2):
        super().__init__()
        self.feature_dim = feature_dim
        self.r = r  
        self.w = w  

        # 键盘嵌入
        self.ws_embed = nn.Embedding(key_action_size, feature_dim)
        self.ad_embed = nn.Embedding(key_action_size, feature_dim)
        self.scs_embed = nn.Embedding(key_action_size, feature_dim)
        
        # 交叉注意力层
        self.key_cross_attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=8, batch_first=True)

        # 鼠标MLP的输入维度是 r * w * 2 (yawn & pitch) + feature_dim
        # 简单粗暴地拼接到视频本身的特征上
        mouse_input_dim = self.r * self.w * mouse_action_size
        self.mouse_mlp = nn.Linear(feature_dim + mouse_input_dim, feature_dim)
        self.temporal_self_attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=8, batch_first=True)

    def _group_actions_with_sliding_window(self, actions_tensor):
        """
        输入: actions_tensor, 形状 (B, T_action, D_action)
        输出: grouped_actions, 形状 (B, T_feature, r*w, D_action)
        """
        # 1. 在动作序列的开头进行填充（Padding）
        pad_amount = self.r * (self.w - 1)
        # (pad_left, pad_right, pad_top, pad_bottom, ...)
        padded_actions = F.pad(actions_tensor, (0, 0, pad_amount, 0))

        # 2. 使用 unfold 实现滑动窗口提取
        unfolded_actions = padded_actions.unfold(dimension=1, size=self.r * self.w, step=self.r)
        
        # unfold 后的形状是 (B, T_feature, D_action, r*w)，调整一下维度
        grouped_actions = unfolded_actions.permute(0, 1, 3, 2)
        
        return grouped_actions

    def forward(self, features, keyboard_actions, mouse_actions):
        # features 形状: (B, T_feature, feature_dim)-视频原始特征
        # keyboard_actions 形状: (B, T_action, 3)
        # mouse_actions 形状: (B, T_action, 2)
        
        grouped_mouse = self._group_actions_with_sliding_window(mouse_actions)
        grouped_keys = self._group_actions_with_sliding_window(keyboard_actions)

        # 鼠标动作
        # 形状从 (B, T_feature, r*w, 2) 变为 (B, T_feature, r*w*2)
        B, T_feature, _, _ = grouped_mouse.shape
        flattened_mouse = grouped_mouse.reshape(B, T_feature, -1)
        
        mouse_fused_features = torch.cat([features, flattened_mouse], dim=-1)
        
        # MLP & 自注意力 
        mouse_fused_features = self.mouse_mlp(mouse_fused_features)
        mouse_out, _ = self.temporal_self_attention(mouse_fused_features, mouse_fused_features, mouse_fused_features)

        # 键盘动作
        # Embedding
        # grouped_keys 形状: (B, T_feature, r*w, 3)
        ws_emb = self.ws_embed(grouped_keys[..., 0])
        ad_emb = self.ad_embed(grouped_keys[..., 1])
        scs_emb = self.scs_embed(grouped_keys[..., 2])
        
        key_action_embedding = ws_emb + ad_emb + scs_emb
        
       
        # 交叉注意力期望的 K, V 维度是 (B, S, E)，这里S=r*w*feature_dim
        # (B, T_feature, r*w, feature_dim) -> (B, T_feature, feature_dim)
        aggregated_key_embedding = key_action_embedding.mean(dim=2)
        # 给窗口内的rw个action取平均值

        key_out, _ = self.key_cross_attention(query=mouse_out, key=aggregated_key_embedding, value=aggregated_key_embedding)
        # 见图3b
        return key_out


# GameFactoryModel 和 TransformerBlock 需要修改以传递 r 和 w 参数
class TransformerBlock(nn.Module):
    def __init__(self, feature_dim=256, r=4, w=3): # 接收 r, w
        super().__init__()
        self.pre_attention = nn.Linear(feature_dim, feature_dim)
        self.post_mlp = nn.Linear(feature_dim, feature_dim)
        self.action_control = ActionControlModule(feature_dim, r=r, w=w) # 传递 r, w

    def forward(self, features, keyboard_actions, mouse_actions):
        x = self.pre_attention(features)
        x = self.action_control(x, keyboard_actions, mouse_actions)
        x = self.post_mlp(x)
        return features + x

class GameFactoryModel(nn.Module):
    def __init__(self, num_blocks=4, feature_dim=256, video_input_dim=3*64*64, r=4, w=3): # 接收 r, w
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(feature_dim, r=r, w=w) for _ in range(num_blocks)]) # 传递 r, w
        self.video_encoder = nn.Linear(video_input_dim, feature_dim)
        self.noise_decoder_head = nn.Linear(feature_dim, video_input_dim)

    def forward(self, noised_video_features, keyboard_actions, mouse_actions):
        B, T, D = noised_video_features.shape
        

        features = self.video_encoder(noised_video_features.reshape(B * T, D)).reshape(B, T, -1)
        
        # 依次通过每一个 TransformerBlock
        for block in self.blocks:
            features = block(features, keyboard_actions, mouse_actions)
            
    
        predicted_noise = self.noise_decoder_head(features.reshape(B*T, -1)).reshape(B, T, D)
        
        return predicted_noise
