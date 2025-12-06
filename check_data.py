import matplotlib.pyplot as plt
import numpy as np
from config import Config
from data_loader import BatteryDataLoader


def check():
    conf = Config()
    loader = BatteryDataLoader(conf)

    # === 修改这里测试不同的文件 ===
    # 测试 NASA 数据
    nasa_file = './dataset/NASA/B0005.mat'
    # 测试 你的 Excel 数据
    excel_file = './dataset/Dataset#3.xlsx'

    print(f"检查 NASA 文件: {nasa_file}")
    try:
        data, cap = loader._load_file_smart(nasa_file)
        if data is not None:
            print(f"NASA 数据形状: {data.shape}")  # 应该是 (Cycles, 128)
            print(f"NASA 容量形状: {cap.shape}")

            # 画图验证
            plt.figure(figsize=(10, 4))
            plt.subplot(1, 2, 1)
            # 画前 10 条曲线
            for i in range(0, len(data), len(data) // 10):
                plt.plot(data[i], label=f'Cycle {i}')
            plt.title("NASA Input Curves (Normalized)")
            plt.xlabel("Voltage Steps")
            plt.ylabel("Capacity (Norm)")

            plt.subplot(1, 2, 2)
            plt.plot(cap)
            plt.title("NASA Capacity Degradation")
            plt.xlabel("Cycle")
            plt.ylabel("Ah")
            plt.show()
        else:
            print("NASA 数据加载返回 None")
    except Exception as e:
        print(f"NASA 测试出错: {e}")

    print("\n" + "=" * 30 + "\n")

    print(f"检查 Excel 文件: {excel_file}")
    try:
        data, cap = loader._load_file_smart(excel_file)
        if data is not None:
            print(f"Excel 数据形状: {data.shape}")
            print(f"Excel 容量形状: {cap.shape}")

            plt.figure()
            plt.plot(cap)
            plt.title("Dataset#3 Capacity")
            plt.show()
        else:
            print("Excel 数据加载返回 None (可能是文件路径不对或格式不匹配)")
    except Exception as e:
        print(f"Excel 测试出错: {e}")


if __name__ == "__main__":
    check()