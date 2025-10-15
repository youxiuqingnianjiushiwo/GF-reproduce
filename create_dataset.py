import os
import json
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np
import random

class GFMinecraftDataset(Dataset):
    """
    数据集已更新，以支持长视频生成的训练方法。
    它会加载一个较长的序列，并返回一个随机切分点 k。
    """
    def __init__(self, data_root="sample-10", sequence_length=32):
        self.data_root = data_root
        self.sequence_length = sequence_length # N+1 in the paper
        self.json_files = [f for f in os.listdir(data_root) if f.endswith('.json')]
        
        print(f"找到 {len(self.json_files)} 个样本。每个样本加载为 {self.sequence_length} 帧的序列。")

    def __len__(self):
        return len(self.json_files)

    def __getitem__(self, idx):
        json_filename = self.json_files[idx]
        video_filename = json_filename.replace('.json', '.mp4')
        json_path = os.path.join(self.data_root, json_filename)
        video_path = os.path.join(self.data_root, video_filename)

        video_clip = self._load_video_clip(video_path, self.sequence_length)
        actions_data = self._load_actions(json_path)
        actions_clip = actions_data["keyboard_actions"][:self.sequence_length - 1, :]
        mouse_clip = actions_data["mouse_actions"][:self.sequence_length - 1, :]

        # 2. 生成一个随机切分点 k
        # k 的范围是从 0 到 N-1，其中 N = sequence_length - 1
        k = random.randint(0, self.sequence_length - 2)

        prompt = f"A first-person view in a Minecraft {actions_data['biome']} biome during {actions_data['start_time']}."

        # 3. 返回所有需要的信息
        return {
            "video": video_clip,
            "keyboard_actions": actions_clip,
            "mouse_actions": mouse_clip,
            "k": k, # 返回随机切分点
            "prompt": prompt
        }

    def _load_video_clip(self, video_path, num_frames):
        cap = cv2.VideoCapture(video_path)
        frames = []
        for _ in range(num_frames):
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()
        while len(frames) < num_frames:
            frames.append(frames[-1])
        video_np = np.array(frames).astype(np.float32) / 255.0
        return torch.from_numpy(video_np).permute(0, 3, 1, 2)

    def _load_actions(self, json_path):
        with open(json_path, 'r') as f:
            metadata = json.load(f)
        keyboard_actions, mouse_actions = [], []
        num_actions = len(metadata['actions']) - 1
        for i in range(1, num_actions + 1):
            action = metadata['actions'][str(i)]
            keyboard_actions.append([action['ws'], action['ad'], action['scs']])
            mouse_actions.append([action['pitch_delta'] * 15.0, action['yaw_delta'] * 15.0])
        return {
            "keyboard_actions": torch.tensor(keyboard_actions, dtype=torch.long),
            "mouse_actions": torch.tensor(mouse_actions, dtype=torch.float32),
            "biome": metadata['biome'], "start_time": metadata['start_time']
        }