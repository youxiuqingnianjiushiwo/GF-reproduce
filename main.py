import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from create_dataset import GFMinecraftDataset
from create_model import GameFactoryModel

# --- 1. 参数 ---
BATCH_SIZE = 2
LEARNING_RATE = 1e-4
NUM_EPOCHS = 3
DATA_ROOT = "sample-10"
SEQUENCE_LENGTH = 33 # 33帧视频 -> 32个动作
VIDEO_INPUT_DIM = 3 * 64 * 64
COMPRESSION_RATIO_r = 4  # 论文中的 r
WINDOW_SIZE_w = 3        # 论文中的 w

dataset = GFMinecraftDataset(data_root=DATA_ROOT, sequence_length=SEQUENCE_LENGTH)
data_loader = DataLoader(dataset, batch_size=BATCH_SIZE)

model = GameFactoryModel(
    video_input_dim=VIDEO_INPUT_DIM,
    r=COMPRESSION_RATIO_r,
    w=WINDOW_SIZE_w
)
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


for epoch in range(NUM_EPOCHS):
    print(f"\n--- 第 {epoch + 1}/{NUM_EPOCHS} 轮 ---")
    
    for i, batch in enumerate(data_loader):
        video_clip = batch["video"]           # (B, 33, C, H, W)
        keys_clip = batch["keyboard_actions"]     # (B, 32, 3)
        mouse_clip = batch["mouse_actions"]    # (B, 32, 2)
        k_batch = batch["k"]                  # (B)
        
        optimizer.zero_grad()

    
        B, T_video, C, H, W = video_clip.shape
        video_reshaped = video_clip.reshape(B*T_video, C, H, W)
        video_features_full = nn.functional.interpolate(video_reshaped, size=(64, 64)).reshape(B, T_video, -1)
        
        
        T_feature = T_video // COMPRESSION_RATIO_r
        video_features = video_features_full[:, :T_feature, :]
        
        
        T_action = T_feature * COMPRESSION_RATIO_r
        keys_input = keys_clip[:, :T_action, :]
        mouse_input = mouse_clip[:, :T_action, :]
        
        
        model_input_list = []
        true_noise_list = []
        k_feature_list = []

        for j in range(B):
            k_feature = k_batch[j].item() // COMPRESSION_RATIO_r
            k_feature_list.append(k_feature)
            
            clean_part = video_features[j, :k_feature+1, :]
            to_be_noised_part = video_features[j, k_feature+1:, :]
            
            true_noise = torch.randn_like(to_be_noised_part)
            true_noise_list.append(true_noise)
            
            noised_part = to_be_noised_part + true_noise
            
            model_input_video = torch.cat([clean_part, noised_part], dim=0)
            model_input_list.append(model_input_video)
        
        model_input_tensor = torch.stack(model_input_list)
        
        print(f"  批次 {i+1} 加载，随机切分点 k (第一个样本): {k_batch[0].item()}")
        

        predicted_noise = model(model_input_tensor, keys_input, mouse_input)
        

        total_loss = 0
        for j in range(B):
            k_feature = k_feature_list[j]
            
            predicted_part = predicted_noise[j, k_feature+1:, :]
            true_part = true_noise_list[j]

            if predicted_part.shape[0] > 0:
                total_loss += loss_function(predicted_part, true_part)
            
        final_loss = total_loss / B
        print(f"    计算损失 (仅在 N-k 帧上): {final_loss.item():.4f}")
        
        break



MODEL_SAVE_PATH = "trained_gamefactory.pth"
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print("模型保存成功")