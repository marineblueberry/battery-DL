import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from check_data import RobustDataInspector  # 依赖的校验模块
import scipy.stats as stats
import os
import glob
from collections import defaultdict


# ==========================================
# 1. 基础 Dataset 类（封装特征和标签）
# ==========================================
class BatteryDataset(Dataset):
    def __init__(self, feature_data, label_data):
        """
        初始化电池数据集
        :param feature_data: 特征数据 (N, 1, 200) - 归一化后的容量曲线
        :param label_data: 标签数据 (N,) 或 (N, 1) - SOH值
        """
        self.x = torch.from_numpy(feature_data).float()
        self.y = torch.from_numpy(label_data).float()
        # 确保标签维度统一为 (N, 1)，避免后续网络维度不匹配
        if len(self.y.shape) == 1:
            self.y = self.y.unsqueeze(1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ==========================================
# 2. 统一科学数据加载器（核心类）
# ==========================================
class UnifiedDataLoader:
    def __init__(self, config):
        """
        初始化统一数据加载器
        :param config: 配置类，需包含 BATCH_SIZE，可选 GRID_SIZE
        """
        self.config = config
        self.inspector = RobustDataInspector(root_dir="./dataset")  # 复用数据校验/缓存逻辑
        self.grid_size = getattr(config, 'GRID_SIZE', 200)  # 默认网格数200

    def _make_features(self, vis_v, vis_ic, nominal_capacity, vis_q=None):
        """
        [终极修复版] 直接使用 check_data 传来的 Q 曲线，除以额定容量。
        """
        # 兼容旧缓存：如果没有 vis_q，报错提醒用户清缓存
        if vis_q is None:
            raise ValueError("缓存数据过旧，请删除 dataset/cache 文件夹后重试！我们需要 vis_q 数据。")

        target_len = self.grid_size  # 200

        # 1. 重采样 Q 曲线到 200 点
        def resample_row(row_data, t_len):
            if len(row_data) == 0: return np.zeros(t_len)
            if len(row_data) == t_len: return row_data
            x_old = np.linspace(0, 1, len(row_data))
            x_new = np.linspace(0, 1, t_len)
            return np.interp(x_new, x_old, row_data)

        q_resampled = np.array([resample_row(row, target_len) for row in vis_q])

        # 2. 核心：正确的归一化
        # Q(Ah) / Nominal(Ah) = SOH-like curve (0~1.0)
        if nominal_capacity is None or nominal_capacity <= 0:
            nominal_capacity = 2.0  # 兜底

        q_norm = q_resampled / nominal_capacity

        # 3. 截断异常值
        q_norm = np.clip(q_norm, 0.0, 1.2)

        # 4. 输出
        features = q_norm[:, np.newaxis, :]
        return features

    def _trim_distribution(self, X, y):
        """
        柔和的分布修剪策略（Inverse Density Sampling）
        解决数据分布偏斜问题，避免暴力截断导致的信息丢失
        :param X: 特征矩阵 (N, 1, 200)
        :param y: 标签数组 (N, 1)
        :return: 修剪后的X、y
        """
        N = len(y)
        original_skew = stats.skew(y)
        print(f"    [Trim] 原始分布: 样本数={N}, 偏度={original_skew:.4f}")

        # 触发条件：数据量足够且偏度显著（避免小样本过度修剪）
        if N < 200 or abs(original_skew) < 0.5:
            print("    [Trim] 分布尚可或数据量少，跳过修剪。")
            return X, y

        # 步骤1：计算密度直方图（50个分箱，平衡分辨率和平滑性）
        num_bins = 50
        counts, bin_edges = np.histogram(y, bins=num_bins)
        counts = counts + 1  # 平滑处理，防止空分箱

        # 步骤2：计算反向密度保留概率（密度越高，保留概率越低）
        alpha = 0.7  # 修剪力度系数（0=不修剪，1=完全反向采样）
        max_count = np.max(counts)
        keep_probs_bin = (max_count / counts) ** alpha
        keep_probs_bin = np.clip(keep_probs_bin, 0.2, 1.0)  # 兜底：最少保留20%

        # 步骤3：执行概率采样
        indices = np.digitize(y, bin_edges) - 1
        indices = np.clip(indices, 0, num_bins - 1)  # 防止索引越界
        probs = keep_probs_bin[indices]
        random_draws = np.random.rand(N)
        keep_mask = random_draws < probs

        # 步骤4：防激进修剪（保留至少30%样本）
        if np.sum(keep_mask) < N * 0.3:
            print("    [Trim] 警告：修剪策略过于激进，自动回退到原始数据。")
            return X, y

        # 应用修剪
        X_new, y_new = X[keep_mask], y[keep_mask]
        print(
            f"    [Trim] 修剪完成: {N} -> {len(y_new)} (保留率 {len(y_new) / N:.1%}), 新偏度: {stats.skew(y_new):.4f}"
        )
        return X_new, y_new

    def _load_smart(self, file_path_or_dir):
        """
        智能数据加载：支持递归搜索子目录
        """
        all_results = []
        import glob

        files = []
        if os.path.isdir(file_path_or_dir):
            # 开启 recursive=True，寻找所有子目录下的文件
            # 优先找 xlsx 和 mat
            files.extend(glob.glob(os.path.join(file_path_or_dir, "**", "*.xlsx"), recursive=True))
            files.extend(glob.glob(os.path.join(file_path_or_dir, "**", "*.mat"), recursive=True))
        else:
            files = [file_path_or_dir]
            
        # 去重（防止某些操作系统下重复）
        files = sorted(list(set(files)))
        
        if not files:
            print(f"[Warn] 在 {file_path_or_dir} 下未找到 .xlsx 或 .mat 文件")
            return []

        print(f"    -> 扫描到 {len(files)} 个文件，开始处理...")

        for f in files:
            fname = os.path.basename(f).lower()
            # 过滤临时文件
            if fname.startswith('~$'): continue
            
            res = None
            try:
                if f.endswith('.xlsx'):
                    if 'calce' in fname or 'cx' in fname:
                        # 现在 load_calce 支持单文件路径了！
                        res = self.inspector.load_with_cache(self.inspector.load_calce, f)
                    else:
                        res = self.inspector.load_with_cache(self.inspector.load_excel, f)
                elif f.endswith('.mat'):
                    if 'mit' in fname or '2017' in fname:
                        res = self.inspector.load_with_cache(self.inspector.load_mit, f)
                    elif 'oxford' in fname:
                        res = self.inspector.load_with_cache(self.inspector.load_oxford, f)
                    else:
                        res = self.inspector.load_with_cache(self.inspector.load_nasa, f)
                
                if res:
                    if isinstance(res, list): all_results.extend(res)
                    else: all_results.append(res)
            except Exception as e:
                print(f"    [Skip] {fname}: {e}")

        return all_results

    def get_source_loader(self, file_path_or_dir):
        """
        获取源域数据加载器（训练模式）
        """
        print(f"\n[Source] 正在加载源域数据: {file_path_or_dir}")

        X_list, y_list = [], []

        # ====================================================
        # [修复] 增加判断：如果是 CALCE，使用专门的分组加载逻辑
        # ====================================================
        is_calce = 'calce' in file_path_or_dir.lower() or 'cx' in file_path_or_dir.lower()

        if is_calce and os.path.isdir(file_path_or_dir):
            print("    -> 识别为 CALCE 数据集，启用分组缝合加载模式...")
            # 这里的 _load_calce_data_grouped 就是你已经写好的那个成熟逻辑
            # 我们把它用起来！
            grouped_data = self._load_calce_data_grouped(file_path_or_dir)

            if not grouped_data:
                raise ValueError(f"CALCE 数据加载失败：{file_path_or_dir}")

            # 解包数据：{电池ID: (特征, 标签)}
            for battery_id, (feats, labels) in grouped_data.items():
                X_list.append(feats)
                y_list.append(labels)
                print(f"      + 成功加载组: {battery_id} ({len(feats)} 样本)")

        # ====================================================
        # [原有逻辑] 其他数据集 (NASA, MIT) 走通用逻辑
        # ====================================================
        else:
            all_results = self._load_smart(file_path_or_dir)
            if not all_results:
                raise ValueError(f"源域数据加载失败：{file_path_or_dir} 无有效数据")

            for res in all_results:
                c0 = res.get('nominal_capacity', 2.0)
                feats = self._make_features(res['vis_v'], res['vis_ic'], c0, res.get('vis_q'))
                X_list.append(feats)
                y_list.append(res['soh'])

        # 后续合并与 DataLoader 构建逻辑保持不变...
        if not X_list:
            raise ValueError("未加载到任何数据！")

        X_all = np.concatenate(X_list, axis=0)
        y_all = np.concatenate(y_list, axis=0)

        # 执行分布柔和修剪
        X_trim, y_trim = self._trim_distribution(X_all, y_all)
        ds = BatteryDataset(X_trim, y_trim)

        batch_size = self.config.BATCH_SIZE
        use_drop_last = (len(ds) >= batch_size)

        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=use_drop_last
        )
        print(f"[Source] 加载完毕: {len(ds)} 样本 (已混洗)")
        return loader

    def get_target_loaders(self, file_path_or_dir):
        """
        获取目标域数据加载器（测试模式）
        特点：每个电池独立Loader→不修剪→Shuffle=False→drop_last=False（保证时序完整）
        :param file_path_or_dir: 目标域数据路径/目录
        :return: 字典 {电池名: DataLoader (shuffle=False)}
        """
        # 检查是否为CALCE数据集，如果是则使用分组逻辑
        if 'calce' in file_path_or_dir.lower() or 'cx' in file_path_or_dir.lower():
            return self._get_calce_target_loaders(file_path_or_dir)
        
        print(f"\n[Target] 正在加载目标域数据: {file_path_or_dir}")
        loaders_dict = {}
        all_results = self._load_smart(file_path_or_dir)

        if not all_results:
            raise ValueError(f"目标域数据加载失败：{file_path_or_dir} 无有效数据")

        # 为每个电池创建独立Loader（保证时序不打乱）
        for res in all_results:
            name = res['name']
            # 读取额定容量（无则默认2.0 Ah）
            c0 = res.get('nominal_capacity')
            if c0 is None:
                raise ValueError(f"错误：电池 {name} 缺少额定容量信息，请删除 dataset/cache 后重试！")
            feats = self._make_features(res['vis_v'], res['vis_ic'], c0, res.get('vis_q'))

            ds = BatteryDataset(feats, res['soh'])
            # 测试集不Shuffle、不丢弃最后一批（保证画图/评估完整）
            ld = DataLoader(
                ds,
                batch_size=self.config.BATCH_SIZE,
                shuffle=False,
                drop_last=False
            )
            loaders_dict[name] = ld
            print(f"  -> 电池 [{name}]: {len(ds)} 样本")

        return loaders_dict

    def _get_calce_target_loaders(self, root_dir="./dataset/CALCE"):
        """
        [核心修复] 适配 CALCE/CX2_16/xxx.xlsx 结构
        使用通用的分组加载方法，不再把CALCE的碎片文件当成独立电池
        :param root_dir: CALCE数据根目录
        :return: 字典 {电池ID: DataLoader}
        """
        print(f"\n[CALCE Target] 扫描目标域目录: {root_dir}")
        
        # 使用通用的分组加载方法
        grouped_data = self._load_calce_data_grouped(root_dir)
        
        if not grouped_data:
            raise ValueError(f"CALCE目标域数据加载失败：{root_dir} 无有效数据")

        loaders_dict = {}
        processed_count = 0

        # 为每个电池组创建独立的DataLoader
        for battery_id, (feats, labels) in grouped_data.items():
            ds = BatteryDataset(feats, labels)
            # 测试集不Shuffle、不丢弃最后一批（保证时序完整）
            loader = DataLoader(
                ds,
                batch_size=self.config.BATCH_SIZE,
                shuffle=False,
                drop_last=False
            )
            loaders_dict[battery_id] = loader
            processed_count += 1
            print(f"  -> {battery_id} 加载完成: {len(ds)} 样本")

        print(f"[CALCE Target] 加载完毕: 共 {processed_count} 个电池组")
        return loaders_dict

    def get_train_target_loader(self, file_path_or_dir):
        """
        域自适应（DA）专用：获取目标域训练数据加载器
        特点：合并所有目标域数据→Shuffle=True→防空Loader的drop_last逻辑
        用于计算MMD Loss、一致性Loss等域自适应损失
        :param file_path_or_dir: 目标域数据路径/目录
        :return: DataLoader (shuffle=True)
        """
        print(f"\n[DA Target] 正在加载目标域训练数据 (混合模式): {file_path_or_dir}")
        
        # 检查是否为CALCE数据集，如果是则使用分组逻辑
        if 'calce' in file_path_or_dir.lower() or 'cx' in file_path_or_dir.lower():
            # 使用通用的分组加载方法
            grouped_data = self._load_calce_data_grouped(file_path_or_dir)
            
            if not grouped_data:
                raise ValueError(f"CALCE目标域训练数据加载失败：{file_path_or_dir} 无有效数据")

            # 合并所有电池组的数据
            X_list, y_list = [], []
            for battery_id, (feats, labels) in grouped_data.items():
                X_list.append(feats)
                y_list.append(labels)
                print(f"  -> {battery_id}: {len(feats)} 样本")

            X_all = np.concatenate(X_list, axis=0)
            y_all = np.concatenate(y_list, axis=0)
            
        else:
            # 其他数据集的原有逻辑
            all_results = self._load_smart(file_path_or_dir)

            if not all_results:
                raise ValueError(f"目标域训练数据加载失败：{file_path_or_dir} 无有效数据")

            # 合并所有目标域电池的特征和标签
            X_list, y_list = [], []
            for res in all_results:
                # 严防死守：确保容量数据存在
                c0 = res.get('nominal_capacity') 
                if c0 is None: 
                    # 如果缓存里没有容量，说明缓存过期了，必须报错提醒用户清缓存 
                    raise ValueError(f"错误：数据集 {res['name']} 的缓存数据缺失 'nominal_capacity'！请立即删除 dataset/cache 文件夹并重试。") 
                
                # 顺便打印一下，让你放心你的算法生效了 
                print(f"  -> {res['name']}: 使用动态计算容量 C0={c0:.4f} Ah")
                
                feats = self._make_features(res['vis_v'], res['vis_ic'], c0, res.get('vis_q'))
                X_list.append(feats)
                y_list.append(res['soh'])

            X_all = np.concatenate(X_list, axis=0)
            y_all = np.concatenate(y_list, axis=0)

        ds = BatteryDataset(X_all, y_all)

        # 防空Loader的drop_last逻辑
        batch_size = self.config.BATCH_SIZE
        use_drop_last = (len(ds) >= batch_size)

        if not use_drop_last:
            print(f"[DA Target] 警告: 样本数 ({len(ds)}) < BatchSize ({batch_size})，已自动关闭 drop_last。")

        # 构建DA训练用Loader（必须Shuffle）
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=use_drop_last
        )
        print(f"[DA Target] 加载完毕: {len(ds)} 样本 (已混洗，用于MMD/一致性训练)")
        return loader

    def _load_calce_data_grouped(self, root_dir):
        """
        [带缓存修复版] 通用的CALCE数据分组加载逻辑
        自动为每个电池组生成 .pkl 缓存，大幅加速二次运行
        """
        import pickle
        import hashlib

        grouped_data = {}

        # 1. 准备缓存目录 (存放在 dataset/cache 下)
        cache_dir = os.path.join(self.inspector.root_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        try:
            # 扫描一级子文件夹 (例如: dataset/CALCE/CX2_16)
            if not os.path.exists(root_dir):
                print(f"    [Error] 路径不存在: {root_dir}")
                return {}

            with os.scandir(root_dir) as entries:
                for entry in entries:
                    # 只处理文件夹，且名字包含 CX 或 calce
                    if entry.is_dir() and (entry.name.startswith('CX') or 'calce' in entry.name.lower()):
                        battery_id = entry.name
                        battery_dir = entry.path

                        # =================================================
                        # 核心缓存逻辑 Start
                        # =================================================

                        # A. 生成唯一缓存文件名
                        # 使用 "calce_group_" + 电池名 + 文件夹路径的MD5哈希
                        # 这样即使不同文件夹有同名电池，也不会冲突
                        dir_hash = hashlib.md5(battery_dir.encode()).hexdigest()[:8]
                        cache_filename = f"calce_group_{battery_id}_{dir_hash}.pkl"
                        cache_path = os.path.join(cache_dir, cache_filename)

                        # B. 尝试读取缓存
                        if os.path.exists(cache_path):
                            try:
                                with open(cache_path, 'rb') as f:
                                    # 缓存内容: (feats, labels) 元组
                                    cached_data = pickle.load(f)

                                    # 简单校验数据有效性
                                    if cached_data and len(cached_data) == 2 and len(cached_data[0]) > 0:
                                        grouped_data[battery_id] = cached_data
                                        print(f"    [Cache] 命中CALCE缓存: {battery_id} ({len(cached_data[1])} 样本)")
                                        continue  # 跳过后续处理，直接下一个电池
                                    else:
                                        print(f"    [Warn] 缓存损坏或为空，重新计算: {battery_id}")
                            except Exception as e:
                                print(f"    [Warn] 读取缓存失败 ({str(e)}), 重新计算...")

                        # =================================================
                        # 缓存未命中：执行原始处理逻辑
                        # =================================================

                        print(f"    -> 正在处理电池组 (无缓存): {battery_id}")

                        xlsx_files = glob.glob(os.path.join(battery_dir, "*.xlsx"))
                        if not xlsx_files:
                            print(f"      [Warn] {battery_id} 下无xlsx文件")
                            continue

                        try:
                            # 1. 调用 check_data.py 的核心解析逻辑
                            battery_data = self.inspector.inspect_calce_group(battery_id, xlsx_files)

                            if battery_data is None:
                                continue

                            # 2. 提取特征 (注意：这里会调用修正后的 anchored _make_features)
                            c0 = battery_data.get('nominal_capacity', 2.0)
                            feats = self._make_features(
                                battery_data.get('vis_v', []),
                                battery_data.get('vis_ic', []),
                                c0,
                                battery_data.get('vis_q')
                            )
                            labels = battery_data.get('soh', [])

                            # 3. 校验并保存
                            if len(feats) > 0 and len(labels) > 0:
                                # 确保长度对齐
                                min_len = min(len(feats), len(labels))
                                final_data = (feats[:min_len], labels[:min_len])

                                grouped_data[battery_id] = final_data

                                # C. 写入缓存 (关键步骤)
                                try:
                                    with open(cache_path, 'wb') as f:
                                        pickle.dump(final_data, f)
                                    print(f"      OK: {battery_id} -> 已生成缓存 ({min_len} 样本)")
                                except Exception as e:
                                    print(f"      [Warn] 缓存写入失败: {e}")

                        except Exception as e:
                            print(f"      [Error] {battery_id} 处理崩溃: {str(e)[:100]}")
                            # import traceback
                            # traceback.print_exc()
                            continue

        except Exception as e:
            print(f"    [Error] 扫描目录失败: {str(e)}")

        return grouped_data
# ==========================================
# 测试代码（验证加载器功能）
# ==========================================
if __name__ == "__main__":
    # 模拟配置类
    class Config:
        BATCH_SIZE = 32
        GRID_SIZE = 200


    # 初始化加载器
    loader = UnifiedDataLoader(Config())

    # 测试1：加载源域数据（示例路径，需替换为实际数据路径）
    try:
        src_dl = loader.get_source_loader("./dataset/Dataset#3.xlsx")
        x, y = next(iter(src_dl))
        print(f"\n测试1 - 源域Batch形状: 特征={x.shape}, 标签={y.shape}")
    except Exception as e:
        print(f"\n测试1 - 源域加载失败: {e}")

    # 测试2：加载目标域数据（示例路径，需替换为实际数据路径）
    try:
        tgt_dls = loader.get_target_loaders("./dataset/mit_2017.mat")
        for cell_name, dl in tgt_dls.items():
            x, y = next(iter(dl))
            print(f"\n测试2 - 目标域[{cell_name}] Batch形状: 特征={x.shape}, 标签={y.shape}")
            break  # 仅打印第一个电池
    except Exception as e:
        print(f"\n测试2 - 目标域加载失败: {e}")

    # 测试3：加载DA专用目标域数据
    try:
        da_tgt_dl = loader.get_train_target_loader("./dataset/mit_2017.mat")
        x, y = next(iter(da_tgt_dl))
        print(f"\n测试3 - DA目标域Batch形状: 特征={x.shape}, 标签={y.shape}")
    except Exception as e:
        print(f"\n测试3 - DA目标域加载失败: {e}")


