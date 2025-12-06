import numpy as np
import os
from config import Config
from data_loader import BatteryDataLoader
import matplotlib

# 强制使用非交互后端，防止 PyCharm/Windows 报错
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def test_all_datasets():
    # 1. 初始化
    conf = Config()
    # 临时调整 Config 以适应 CALCE (通常是 3.2V - 4.2V)
    # 如果你的 config.py 已经是这个范围则不需要这行
    conf.MIN_VOLTAGE = 3.0
    conf.MAX_VOLTAGE = 4.3

    loader = BatteryDataLoader(conf)

    # 2. 定义你想测试的所有文件路径
    # 请根据你实际的文件结构修改路径！
    test_files = [
        # --- CALCE 马里兰数据集 (指向文件夹) ---
        # 假设你的目录结构是 dataset/CALCE/CX2_16/ 或 dataset/CALCE/CS2_35/
        {'path': './dataset/CALCE/CX2_16', 'name': 'CALCE CX2_16'},
        # {'path': './dataset/CALCE/CS2_35', 'name': 'CALCE CS2_35'},

        # --- 对比用的 Dataset#3 ---
        # {'path': './dataset/Dataset#3.xlsx', 'name': 'Custom Excel'},
    ]

    print("=== 开始数据集兼容性测试 ===\n")

    for item in test_files:
        path = item['path']
        name = item['name']

        print(f"--------------------------------------------------")
        print(f"正在测试: {name}")
        print(f"路径: {path}")

        if not os.path.exists(path):
            print(f"❌ 错误: 路径不存在! 跳过。\n")
            continue

        try:
            # 调用 data_loader 里的智能加载函数
            data, labels = loader._load_file_smart(path)

            if data is not None and len(data) > 0:
                print(f"✅ 加载成功!")
                print(f"   - 样本数量: {data.shape[0]}")
                print(f"   - 输入维度: {data.shape[1]}")  # 应该是 128 (INPUT_SIZE)
                print(f"   - 标签数量: {len(labels)}")
                print(f"   - 容量范围: {labels.min():.4f} Ah ~ {labels.max():.4f} Ah")

                # === 生成可视化图表 ===
                plt.figure(figsize=(12, 5))

                # 子图1: 充电曲线 (Feature)
                plt.subplot(1, 2, 1)
                # 画前5条(蓝色)和后5条(红色)
                draw_count = min(5, len(data))
                for i in range(draw_count):
                    plt.plot(data[i], color='blue', alpha=0.6, label='Early Cycle' if i == 0 else "")

                if len(data) > 10:
                    for i in range(len(data) - draw_count, len(data)):
                        plt.plot(data[i], color='red', alpha=0.6,
                                 label='Late Cycle' if i == len(data) - draw_count else "")

                plt.title(f"{name} - Charge Curves (Inputs)")
                plt.xlabel("Voltage Steps (Grid)")
                plt.ylabel("Capacity (Normalized)")
                plt.legend()

                # 子图2: 容量衰减曲线 (Label)
                plt.subplot(1, 2, 2)
                plt.plot(labels, color='green', linewidth=2)
                plt.title(f"{name} - Capacity Fade (Labels)")
                plt.xlabel("Cycle Number")
                plt.ylabel("Capacity (Ah)")
                plt.grid(True, alpha=0.3)

                # 保存图片
                save_name = f"test_result_{name.replace(' ', '_')}.png"
                plt.tight_layout()
                plt.savefig(save_name)
                plt.close()
                print(f"   - 📊 可视化结果已保存为: {save_name}\n")

            else:
                print(f"❌ 加载失败: 返回数据为空 (可能被过滤条件筛掉了)\n")

        except Exception as e:
            print(f"❌ 发生异常: {str(e)}\n")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    test_all_datasets()