import numpy as np
import matplotlib.pyplot as plt

# 1. 设置路径 (改成你的实际路径)
eeg_train_path = './Data/Things-EEG2/Preprocessed_data_250Hz/sub-01/preprocessed_eeg_training.npy'
img_feature_path = './dnn_feature/clip_feature_maps_training.npy'

print("=== 加载数据中 ===")

# 2. 探秘 EEG 数据
# 注意：原代码保存的是一个包含 numpy array 的字典
eeg_data_dict = np.load(eeg_train_path, allow_pickle=True)
eeg_data = eeg_data_dict['preprocessed_eeg_data']

print("\n--- EEG 训练集 ---")
print("EEG 完整形状:", eeg_data.shape)
print("最大值:", np.max(eeg_data))
print("最小值:", np.min(eeg_data))
print("均值:", np.mean(eeg_data))

# 3. 探秘图像特征 (CLIP)
try:
    img_data = np.load(img_feature_path, allow_pickle=True)
    print("\n--- 图像特征 (CLIP) ---")
    print("图像特征形状:", img_data.shape)
except FileNotFoundError:
    print("\n[未找到图像特征文件，请检查路径]")

# 4. 画个图：看看大名鼎鼎的 ERP（事件相关电位）长什么样
# 我们取第 0 个分类（比如某张图片），第 0 次重复，第 62 个通道（通常是枕叶视觉区 Oz 附近的通道）
sample_eeg = eeg_data[0, 0, 62, :]
time_axis = np.linspace(0, 1000, len(sample_eeg)) # 0 到 1000 毫秒

plt.figure(figsize=(10, 4))
plt.plot(time_axis, sample_eeg, color='b', linewidth=1.5)
plt.title("EEG Signal for 1 Trial (Channel 62, Concept 0)")
plt.xlabel("Time (ms)")
plt.ylabel("Amplitude (normalized)")
plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()