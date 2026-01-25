import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from check_data import RobustDataInspector  # 依赖的校验模块
import scipy.stats as stats
import os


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

    def _make_features(self, vis_v, vis_ic, nominal_capacity):
        """
        [数学修正版] 物理感知特征构建：从电压(V)和微分容量(IC)积分还原容量(Q)曲线
        核心修正：Q = ∫(dQ/dV) dV ≈ cumsum(IC * dV)，保证积分结果的物理量纲正确
        :param vis_v: 网格化电压序列 (N, 200)
        :param vis_ic: 网格化微分容量序列 (N, 200)
        :param nominal_capacity: 电池额定容量（Ah），用于全局归一化
        :return: 归一化后的容量曲线特征 (N, 1, 200)
        """
        # === 新增：强制对齐长度逻辑 === 
        target_len = self.grid_size  # 确保是 200 
        
        # 内部辅助函数：重采样到固定长度 
        def resample_row(row_data, t_len): 
            if len(row_data) == t_len: 
                return row_data 
            # 使用线性插值重采样 
            x_old = np.linspace(0, 1, len(row_data)) 
            x_new = np.linspace(0, 1, t_len) 
            return np.interp(x_new, x_old, row_data) 
    
        # 对输入的列表进行重采样处理 
        vis_v = [resample_row(row, target_len) for row in vis_v] 
        vis_ic = [resample_row(row, target_len) for row in vis_ic] 
        # ================================ 
    
        # 转换为numpy数组，确保数值类型统一
        v_arr = np.array(vis_v)  # (N, 200)
        ic_arr = np.array(vis_ic)  # (N, 200)
    
        # 1. 计算电压步长 dV（均匀采样假设下的近似）
        dv = 0.0
        if v_arr.shape[1] > 1:
            dv = v_arr[:, 1] - v_arr[:, 0]  # (N,) - 每个样本的电压步长
            dv = dv[:, np.newaxis]  # 扩展维度以支持广播 (N, 1)
            dv = np.where(dv > 1e-6, dv, 0.0)  # 过滤零步长异常值
    
        # 2. 积分还原容量曲线 Q(v) = ∫ IC(v) dv（网格化累加近似）
        # 关键修正：乘以电压步长dV，保证容量的物理量纲（Ah）正确
        q_curve = np.cumsum(ic_arr * dv, axis=1)
    
        # === [动态自适应归一化] === 
        
        # 逻辑：找出这一批数据里"最大"的那个容量值。
        # 因为训练数据里肯定包含"新电池"（SOH=1），所以这个 max 值
        # 就约等于"满血电池在该窗口下的容量"。
        # 使用 99.5% 分位数是为了剔除个别噪声异常值，比纯 max 更稳。
        
        batch_max_q = np.percentile(q_curve, 99.5)
        
        # 将其作为分母
        # 加上 1e-6 是为了防止极少数情况下全0报错
        scale_factor = max(float(batch_max_q), 1e-6)
        
        print(f"[Auto-Norm] 窗口满血容量约为: {scale_factor:.4f} Ah (原额定容量: {nominal_capacity} Ah)")
        
        # 执行归一化
        # 结果：新电池 -> 1.0，老电池 -> 0.x
        q_norm = q_curve / scale_factor
        
        # ========================================== 
    
        # 4. 物理意义截断（符合SOH的实际范围）
        # 上限1.2兼容电池初期容量再生现象，下限0避免负容量异常
        q_norm = np.clip(q_norm, 0.0, 1.2)
    
        # 5. 构建单通道特征（适配CNN输入格式：NCHW）+ 异常值处理
        features = q_norm[:, np.newaxis, :]
        features = np.nan_to_num(features, nan=0.0, posinf=1.2, neginf=0.0)
    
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
        智能数据加载：自动识别文件类型（Excel/MAT）、数据集类型（CALCE/MIT/NASA）
        复用 RobustDataInspector 的缓存逻辑，提升加载效率
        :param file_path_or_dir: 数据文件路径或目录路径
        :return: 加载的数据集列表 [{'name': 电池名, 'vis_v': 电压, 'vis_ic': IC, 'soh': SOH, 'nominal_capacity': 额定容量}, ...]
        """
        all_results = []
        import glob

        # 统一处理：目录→文件列表，单文件→列表
        if os.path.isdir(file_path_or_dir):
            # 扫描目录下所有Excel和MAT文件
            files = glob.glob(os.path.join(file_path_or_dir, "*.xlsx")) + \
                    glob.glob(os.path.join(file_path_or_dir, "*.mat"))
        else:
            files = [file_path_or_dir]

        # 逐个加载文件
        for f in files:
            fname = os.path.basename(f).lower()
            res = None

            # 处理Excel文件（CALCE数据集/普通Excel）
            if f.endswith('.xlsx'):
                if 'calce' in fname or 'cx' in fname:
                    res = self.inspector.load_with_cache(self.inspector.load_calce, f)
                else:
                    res = self.inspector.load_with_cache(self.inspector.load_excel, f)
            # 处理MAT文件（MIT 2017/LFP 或 NASA/Oxford/NCM）
            elif f.endswith('.mat'):
                if 'mit' in fname or '2017' in fname:
                    res = self.inspector.load_with_cache(self.inspector.load_mit, f)
                
                # === [核心修复] 必须显式判断 Oxford === 
                elif 'oxford' in fname:
                    res = self.inspector.load_with_cache(self.inspector.load_oxford, f)
                
                # 剩下的才当作 NASA 处理 
                else:
                    res = self.inspector.load_with_cache(self.inspector.load_nasa, f)

            # 合并结果（支持返回列表/单字典）
            if res:
                # 注意：load_mit 和 load_oxford 返回的是列表 (list of dicts)
                # load_calce 和 load_nasa 返回的是单个字典 (dict)
                if isinstance(res, list):
                    all_results.extend(res)
                else:
                    all_results.append(res)

        return all_results

    def get_source_loader(self, file_path_or_dir):
        """
        获取源域数据加载器（训练模式）
        特点：合并所有数据→分布修剪→Shuffle=True→防空Loader的drop_last逻辑
        :param file_path_or_dir: 源域数据路径/目录
        :return: DataLoader (shuffle=True)
        """
        print(f"\n[Source] 正在加载源域数据: {file_path_or_dir}")
        all_results = self._load_smart(file_path_or_dir)

        if not all_results:
            raise ValueError(f"源域数据加载失败：{file_path_or_dir} 无有效数据")

        # 合并所有电池的特征和标签
        X_list, y_list = [], []
        for res in all_results:
            # 读取额定容量（无则默认2.0 Ah，适配多数锂电池场景）
            c0 = res.get('nominal_capacity', 2.0)
            feats = self._make_features(res['vis_v'], res['vis_ic'], c0)
            X_list.append(feats)
            y_list.append(res['soh'])

        X_all = np.concatenate(X_list, axis=0)
        y_all = np.concatenate(y_list, axis=0)

        # 执行分布柔和修剪（仅源域训练集）
        X_trim, y_trim = self._trim_distribution(X_all, y_all)
        ds = BatteryDataset(X_trim, y_trim)

        # 核心修复：防止drop_last导致空Loader
        batch_size = self.config.BATCH_SIZE
        use_drop_last = (len(ds) >= batch_size)

        if not use_drop_last:
            print(f"[Source] 警告: 样本数 ({len(ds)}) < BatchSize ({batch_size})，已自动关闭 drop_last。")

        # 构建DataLoader（训练集必须Shuffle）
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
        print(f"\n[Target] 正在加载目标域数据: {file_path_or_dir}")
        loaders_dict = {}
        all_results = self._load_smart(file_path_or_dir)

        if not all_results:
            raise ValueError(f"目标域数据加载失败：{file_path_or_dir} 无有效数据")

        # 为每个电池创建独立Loader（保证时序不打乱）
        for res in all_results:
            name = res['name']
            # 读取额定容量（无则默认2.0 Ah）
            c0 = res.get('nominal_capacity', 2.0)
            feats = self._make_features(res['vis_v'], res['vis_ic'], c0)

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

    def get_train_target_loader(self, file_path_or_dir):
        """
        域自适应（DA）专用：获取目标域训练数据加载器
        特点：合并所有目标域数据→Shuffle=True→防空Loader的drop_last逻辑
        用于计算MMD Loss、一致性Loss等域自适应损失
        :param file_path_or_dir: 目标域数据路径/目录
        :return: DataLoader (shuffle=True)
        """
        print(f"\n[DA Target] 正在加载目标域训练数据 (混合模式): {file_path_or_dir}")
        all_results = self._load_smart(file_path_or_dir)

        if not all_results:
            raise ValueError(f"目标域训练数据加载失败：{file_path_or_dir} 无有效数据")

        # 合并所有目标域电池的特征和标签
        X_list, y_list = [], []
        for res in all_results:
            # 修改前 
            # c0 = res.get('nominal_capacity', 2.0) 
            
            # 修改后：严防死守 
            c0 = res.get('nominal_capacity') 
            if c0 is None: 
                # 如果缓存里没有容量，说明缓存过期了，必须报错提醒用户清缓存 
                raise ValueError(f"错误：数据集 {res['name']} 的缓存数据缺失 'nominal_capacity'！请立即删除 dataset/cache 文件夹并重试。") 
            
            # 顺便打印一下，让你放心你的算法生效了 
            print(f"  -> {res['name']}: 使用动态计算容量 C0={c0:.4f} Ah")
            
            feats = self._make_features(res['vis_v'], res['vis_ic'], c0)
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