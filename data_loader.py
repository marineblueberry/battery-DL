import os
import glob
import hashlib
import pickle
import time
import h5py
import scipy.io
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from scipy import interpolate
from scipy.signal import savgol_filter, medfilt
from scipy.ndimage import gaussian_filter1d
import warnings

warnings.filterwarnings('ignore')


# ==========================================
# 1. PyTorch Dataset 定义
# ==========================================
class BatteryDataset(Dataset):
    def __init__(self, x_data, y_data, is_source=True):
        """
        x_data: [N, Seq_Len, Channels, Features] or [N, Seq_Len, Features]
        y_data: [N] (SOH labels)
        """
        # 转换为 FloatTensor
        self.x = torch.from_numpy(x_data).float()
        self.y = torch.from_numpy(y_data).float()

        # 确保 y 是 [N, 1]
        if len(self.y.shape) == 1:
            self.y = self.y.unsqueeze(1)

        self.is_source = is_source

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ==========================================
# 2. 终极版 Data Loader
# ==========================================
class BatteryDataLoader:
    def __init__(self, config, seed=42):
        self.config = config
        self.seed = seed
        self.cache_dir = './dataset_cache'
        os.makedirs(self.cache_dir, exist_ok=True)
        np.random.seed(seed)
        print(f"[DataLoader] 初始化完成，缓存目录: {self.cache_dir}")

    # ---------------------------------------------------------
    # 核心工具函数：类型识别、电压窗口、SOH计算
    # ---------------------------------------------------------
    def _get_dataset_type(self, path):
        path_str = str(path).lower()
        if any(k in path_str for k in ['mit', 'dataset#5', 'gotion', 'lfp']):
            return 'LFP'  # 磷酸铁锂
        return 'NCM_LCO'  # 三元/钴酸锂

    def _get_voltage_range(self, filename_or_path):
        """V3 核心：根据材料体系智能选择电压窗口"""
        dtype = self._get_dataset_type(filename_or_path)
        if dtype == 'LFP':
            return 3.1, 3.6  # LFP (MIT/Oxford)
        else:
            return 3.5, 4.0  # NCM/LCO (NASA/CALCE)

    def _get_nominal_capacity(self, filename_or_path):
        """根据文件名推断额定容量"""
        name = os.path.basename(str(filename_or_path)).lower()
        if 'oxford' in name: return 0.74
        if 'mit' in name or 'dataset#5' in name: return 1.1
        if 'dataset#3' in name: return 2.70
        if 'calce' in name or 'cx' in name: return 1.35
        if 'nasa' in name or 'b00' in name: return 2.0
        return 2.0

    def _calculate_soh(self, capacities, nominal_cap):
        """计算 SOH：强制归一化 + 平滑"""
        if len(capacities) == 0: return np.array([])
        # 取前5圈的最大值作为初始容量，防止第一圈噪声
        check_len = min(len(capacities), 5)
        init_cap = np.max(capacities[:check_len]) if check_len > 0 else nominal_cap

        if init_cap < 0.01: return np.zeros_like(capacities)

        soh = capacities / init_cap
        # Savgol 平滑
        if len(soh) > 31:
            try:
                soh = savgol_filter(soh, 31, 2, mode='nearest')
            except:
                pass
        return np.clip(soh, 0.0, 1.05)

    # ---------------------------------------------------------
    # 核心算法：相对电压归一化 + IC 提取 (V3 Logic)
    # ---------------------------------------------------------
    def _grid_data(self, v, q, v_range, grid_size=128):
        v_min, v_max = v_range
        mask = (v >= v_min) & (v <= v_max)
        if mask.sum() < 10: return None

        c_v = v[mask]
        c_q = q[mask]

        # 相对电压归一化 (0.0 - 1.0)
        c_v_norm = (c_v - v_min) / (v_max - v_min)

        try:
            # 确保单调递增
            if c_v_norm[0] > c_v_norm[-1]:
                c_v_norm = c_v_norm[::-1]
                c_q = c_q[::-1]

            # 去重
            c_v_norm, unique_idx = np.unique(c_v_norm, return_index=True)
            c_q = c_q[unique_idx]

            # Pchip 插值
            target_v = np.linspace(0, 1, grid_size)
            f_q = interpolate.PchipInterpolator(c_v_norm, c_q, extrapolate=False)
            q_grid = f_q(target_v)
            q_grid = np.maximum.accumulate(np.nan_to_num(q_grid, nan=0.0))

            # 计算 IC (dQ/dV_norm)
            dv = np.gradient(target_v)
            ic_grid = np.gradient(q_grid) / dv

            # 高斯平滑 IC
            ic_grid = gaussian_filter1d(ic_grid, sigma=2.0)
            ic_grid = np.maximum(ic_grid, 0)  # ReLU

            return q_grid, ic_grid
        except:
            return None

    def _get_robust_reference(self, q_list, ic_list):
        """获取用于归一化的基准值 (Median Peak)"""
        if not q_list: return 1.0, 1.0
        check = min(len(q_list), 10)

        max_qs = [np.max(q) for q in q_list[:check]]
        q_ref = np.median(max_qs)

        max_ics = [np.max(ic) for ic in ic_list[:check]]
        ic_ref = np.median(max_ics)

        return max(q_ref, 1e-4), max(ic_ref, 1e-4)

    def _make_features(self, q, ic, q_ref, ic_ref):
        """双通道特征堆叠与归一化"""
        q_norm = q / (q_ref + 1e-6)
        ic_norm = ic / (ic_ref + 1e-6)

        q_norm = np.clip(q_norm, 0, 1.5)
        ic_norm = np.clip(ic_norm, 0, 5.0)

        # [2, Length]
        return np.stack([np.nan_to_num(q_norm), np.nan_to_num(ic_norm)], axis=0)

    # ---------------------------------------------------------
    # 具体数据集加载逻辑 (MIT, Oxford, NASA, CALCE, Excel)
    # ---------------------------------------------------------

    def _load_mit_mat(self, file_path, nominal_cap, v_range):
        """MIT 数据集加载 (h5py)"""
        print(f"    [MIT] 加载: {os.path.basename(file_path)}")
        try:
            with h5py.File(file_path, 'r') as f:
                batch = f['batch']
                summary = batch['summary']
                cycles = batch['cycles']
                n_cells = max(summary.shape)

                all_segments = []
                # 降采样步长，加速加载
                step = 10

                for i in range(n_cells):
                    idx_ref = (i, 0) if summary.shape[0] > summary.shape[1] else (0, i)

                    # 读取容量标签
                    raw_caps = f[summary[idx_ref]]['QDischarge'][:].flatten()
                    if len(raw_caps) > 21: raw_caps = medfilt(raw_caps, 21)

                    # 读取循环数据
                    cyc_grp = f[cycles[idx_ref]]
                    V_refs, I_refs, T_refs = cyc_grp['V'], cyc_grp['I'], cyc_grp['t']
                    n_cyc = max(V_refs.shape)

                    cell_q, cell_ic, cell_cap = [], [], []

                    for c_idx in range(1, min(n_cyc, len(raw_caps)), step):
                        try:
                            cap = raw_caps[c_idx]
                            if cap < nominal_cap * 0.5: continue

                            c_ref = (c_idx, 0) if V_refs.shape[0] > V_refs.shape[1] else (0, c_idx)

                            v = f[V_refs[c_ref]][:].flatten()
                            curr = f[I_refs[c_ref]][:].flatten()
                            t = f[T_refs[c_ref]][:].flatten()

                            # 提取充电
                            mask = curr > 0.05
                            if mask.sum() < 10: continue

                            c_v = v[mask]
                            dt = np.diff(t[mask], prepend=t[mask][0]) * 60.0
                            c_q_calc = np.cumsum(curr[mask] * dt) / 3600.0

                            res = self._grid_data(c_v, c_q_calc, v_range)
                            if res:
                                cell_q.append(res[0])
                                cell_ic.append(res[1])
                                cell_cap.append(cap)
                        except:
                            continue

                    if len(cell_q) > 10:
                        all_segments.append((cell_q, cell_ic, cell_cap))
                return all_segments
        except Exception as e:
            print(f"    [MIT Error] {e}")
            return []

    def _load_oxford_mat(self, file_path, nominal_cap, v_range):
        """Oxford 数据集加载 (scipy)"""
        print(f"    [Oxford] 加载: {os.path.basename(file_path)}")
        try:
            mat = scipy.io.loadmat(file_path, simplify_cells=True)
            all_segments = []

            cell_keys = [k for k in mat.keys() if 'cell' in k.lower()]
            for ck in cell_keys:
                cdata = mat[ck]
                cyc_keys = [k for k in cdata.keys() if k.startswith('cyc')]

                cell_q, cell_ic, cell_cap = [], [], []
                for k in cyc_keys:
                    try:
                        cyc = cdata[k]
                        if 'C1ch' not in cyc: continue
                        q = np.array(cyc['C1ch']['q']).flatten()
                        v = np.array(cyc['C1ch']['v']).flatten()

                        if np.mean(q) > 10: q /= 1000.0  # mAh -> Ah
                        cap = q[-1] if len(q) > 0 else 0
                        if cap < nominal_cap * 0.4: continue

                        res = self._grid_data(v, q, v_range)
                        if res:
                            cell_q.append(res[0])
                            cell_ic.append(res[1])
                            cell_cap.append(cap)
                    except:
                        continue

                if len(cell_q) > 10:
                    all_segments.append((cell_q, cell_ic, cell_cap))
            return all_segments
        except:
            return []

    def _load_calce_merged(self, dir_path, nominal_cap, v_range):
        """CALCE 数据加载 (Excel Folder)"""
        print(f"    [CALCE] 扫描目录: {dir_path}")
        xlsx_files = sorted(glob.glob(os.path.join(dir_path, '*.xlsx')))
        if not xlsx_files: return []

        full_dfs = []
        max_cyc = 0

        # 合并文件并修复 Cycle Index
        for p in xlsx_files:
            try:
                xls = pd.ExcelFile(p)
                sheet = next((s for s in xls.sheet_names if 'Channel' in s or 'Data' in s), xls.sheet_names[0])
                df = pd.read_excel(p, sheet_name=sheet)

                rename = {c: c for c in df.columns}
                for c in df.columns:
                    c_str = str(c)
                    if 'Cycle' in c_str:
                        rename[c] = 'Cycle_Index'
                    elif 'Voltage' in c_str:
                        rename[c] = 'Voltage'
                    elif 'Current' in c_str:
                        rename[c] = 'Current'
                    elif 'Time' in c_str:
                        rename[c] = 'Time'
                df = df.rename(columns=rename)

                if 'Cycle_Index' in df.columns:
                    curr_min = df['Cycle_Index'].min()
                    if curr_min <= max_cyc:
                        df['Cycle_Index'] += max_cyc
                    max_cyc = df['Cycle_Index'].max()

                full_dfs.append(df[['Cycle_Index', 'Voltage', 'Current', 'Time']].dropna())
            except:
                continue

        if not full_dfs: return []
        full_df = pd.concat(full_dfs, ignore_index=True)

        cell_q, cell_ic, cell_cap = [], [], []
        for c in full_df['Cycle_Index'].unique():
            df_c = full_df[full_df['Cycle_Index'] == c]
            if len(df_c) < 50: continue

            # 计算放电容量作为标签
            d_mask = df_c['Current'] < -0.01
            if d_mask.sum() > 10:
                dt = np.abs(np.diff(df_c.loc[d_mask, 'Time'], prepend=0))
                cap = np.sum(np.abs(df_c.loc[d_mask, 'Current'] * dt)) / 3600.0
            else:
                cap = 0

            if cap < 0.1 or cap > nominal_cap * 1.5: continue

            # 提取充电曲线
            c_mask = df_c['Current'] > 0.01
            if c_mask.sum() < 20: continue

            c_v = df_c.loc[c_mask, 'Voltage'].values
            c_t = df_c.loc[c_mask, 'Time'].values
            c_i = df_c.loc[c_mask, 'Current'].values

            dt_c = np.abs(np.diff(c_t, prepend=c_t[0]))
            c_q_calc = np.cumsum(c_i * dt_c) / 3600.0

            res = self._grid_data(c_v, c_q_calc, v_range)
            if res:
                cell_q.append(res[0])
                cell_ic.append(res[1])
                cell_cap.append(cap)

        return [(cell_q, cell_ic, cell_cap)] if cell_q else []

    def _load_nasa_mat(self, file_path, nominal_cap, v_range):
        """NASA 数据加载"""
        print(f"    [NASA] 加载: {os.path.basename(file_path)}")
        try:
            data = scipy.io.loadmat(file_path)
            name = next(k for k in data.keys() if not k.startswith('__'))
            struct = data[name][0][0][0][0]

            # 辅助函数解析结构
            def get_val(idx, field):
                return struct[idx][3][0][field][0]

            cycles = []
            for i in range(struct.shape[0]):
                ctype = str(struct[i][0][0])
                if ctype == 'charge' or ctype == 'discharge':
                    cycles.append({'type': ctype, 'idx': i})

            cell_q, cell_ic, cell_cap = [], [], []

            # 寻找成对的 Charge -> Discharge (NASA B0005 等)
            for i in range(len(cycles) - 1):
                if cycles[i]['type'] == 'charge' and cycles[i + 1]['type'] == 'discharge':
                    # 获取放电容量
                    d_idx = cycles[i + 1]['idx']
                    cap = get_val(d_idx, 'Capacity')[0][0]

                    # 获取充电曲线
                    c_idx = cycles[i]['idx']
                    v = get_val(c_idx, 'Voltage_measured').flatten()
                    curr = get_val(c_idx, 'Current_measured').flatten()
                    t = get_val(c_idx, 'Time_measured').flatten()

                    q_calc = np.cumsum(curr * np.diff(t, prepend=t[0])) / 3600.0

                    res = self._grid_data(v, q_calc, v_range)
                    if res:
                        cell_q.append(res[0])
                        cell_ic.append(res[1])
                        cell_cap.append(cap)

            return [(cell_q, cell_ic, cell_cap)] if cell_q else []
        except:
            return []

    def _load_excel_generic(self, file_path, nominal_cap, v_range):
        """通用 Excel 加载"""
        try:
            df = pd.read_excel(file_path, header=1).fillna(0)
            # 简单启发式搜索列
            cap_col = next((c for c in df.columns if 'cap' in str(c).lower()), None)
            v_cols = [c for c in df.columns if 'v' in str(c).lower()]

            cell_q, cell_ic, cell_cap = [], [], []
            for _, row in df.iterrows():
                q_curve = row[v_cols].values.astype(float)
                v_curve = np.linspace(v_range[0], v_range[1], len(q_curve))

                res = self._grid_data(v_curve, q_curve, v_range)
                if res:
                    cell_q.append(res[0])
                    cell_ic.append(res[1])
                    cell_cap.append(row[cap_col] if cap_col else 0)
            return [(cell_q, cell_ic, cell_cap)] if cell_q else []
        except:
            return []

    # ---------------------------------------------------------
    # 主逻辑：智能分发 + 缓存
    # ---------------------------------------------------------
    def _load_file_smart(self, path, nom_cap):
        """根据文件特征分发到对应的加载器"""
        v_range = self._get_voltage_range(path)
        fname = os.path.basename(path).lower()

        # 目录 -> CALCE
        if os.path.isdir(path) and ('calce' in fname or 'cx' in fname):
            return self._load_calce_merged(path, nom_cap, v_range)

        if not os.path.exists(path): return []

        # MIT
        if 'mit' in fname or 'dataset#5' in fname:
            return self._load_mit_mat(path, nom_cap, v_range)
        # Oxford
        elif 'oxford' in fname:
            return self._load_oxford_mat(path, nom_cap, v_range)
        # NASA
        elif 'nasa' in fname or 'b00' in fname:
            return self._load_nasa_mat(path, nom_cap, v_range)
        # Generic Excel
        elif fname.endswith('.xlsx'):
            return self._load_excel_generic(path, nom_cap, v_range)
        # Generic Mat (Try NASA format)
        elif fname.endswith('.mat'):
            return self._load_nasa_mat(path, nom_cap, v_range)

        return []

    def _get_cache_key(self, path):
        path_str = str(path)
        v_min, v_max = self._get_voltage_range(path_str)
        key = f"{path_str}_v{v_min}-{v_max}_seq{self.config.SEQUENCE_LENGTH}"
        h = hashlib.md5(key.encode()).hexdigest()[:8]
        fn = os.path.basename(path_str).replace('.mat', '').replace('.xlsx', '')
        return os.path.join(self.cache_dir, f"{fn}_{h}.pkl")

    def load_data(self, file_paths, is_train=True):
        """
        加载数据入口
        返回: X [N, Seq, 2, Feature], Y [N]
        """
        if isinstance(file_paths, str): file_paths = [file_paths]

        all_X, all_y = [], []
        seq_len = self.config.SEQUENCE_LENGTH

        print("[-] 开始加载数据...")

        for p in file_paths:
            cache_path = self._get_cache_key(p)

            # 1. 读缓存
            if os.path.exists(cache_path):
                try:
                    with open(cache_path, 'rb') as f:
                        data = pickle.load(f)
                        all_X.append(data['X'])
                        all_y.append(data['y'])
                    print(f"    [Cache] {os.path.basename(p)}")
                    continue
                except:
                    pass

            # 2. 处理
            nom_cap = self._get_nominal_capacity(p)
            segments = self._load_file_smart(p, nom_cap)

            if not segments:
                print(f"    [Skip] 无有效数据: {p}")
                continue

            # 3. 构建序列
            X_list, y_list = [], []
            for (q_list, ic_list, cap_list) in segments:
                if len(q_list) < seq_len: continue

                # SOH 计算与基准归一化
                soh = self._calculate_soh(cap_list, nom_cap)
                q_ref, ic_ref = self._get_robust_reference(q_list, ic_list)

                # 特征工程
                feats = [self._make_features(q, ic, q_ref, ic_ref) for q, ic in zip(q_list, ic_list)]
                feats = np.array(feats)  # [Cycles, 2, Features]

                # 滑动窗口
                for i in range(len(feats) - seq_len + 1):
                    X_list.append(feats[i: i + seq_len])
                    y_list.append(soh[i + seq_len - 1])

            if X_list:
                X_arr = np.array(X_list)
                y_arr = np.array(y_list)

                # 写缓存
                with open(cache_path, 'wb') as f:
                    pickle.dump({'X': X_arr, 'y': y_arr}, f)

                all_X.append(X_arr)
                all_y.append(y_arr)
                print(f"    [OK] {os.path.basename(p)}: {len(X_arr)} 样本")

        if not all_X: return None, None

        X_merged = np.concatenate(all_X)
        y_merged = np.concatenate(all_y)

        # 清洗 NaN
        if np.isnan(X_merged).any():
            mask = ~np.isnan(X_merged).any(axis=(1, 2, 3))
            X_merged, y_merged = X_merged[mask], y_merged[mask]

        # 训练集打乱
        if is_train:
            perm = np.random.permutation(len(y_merged))
            return X_merged[perm], y_merged[perm]

        return X_merged, y_merged

    # ---------------------------------------------------------
    # 外部接口：兼容旧代码
    # ---------------------------------------------------------
    def prepare_data(self, source_file, target_file):
        """兼容接口: 准备源域和目标域数据字典"""
        src_x, src_y = self.load_data([source_file], is_train=True)
        tgt_x, tgt_y = self.load_data([target_file], is_train=False)

        return {
            'source': {'data': src_x, 'soh': src_y},
            'target': {'data': tgt_x, 'soh': tgt_y}
        }

    def create_data_loaders(self, data_dict):
        """兼容接口: 创建 PyTorch DataLoader"""
        # 源域
        if data_dict['source']['data'] is not None:
            src_ds = BatteryDataset(data_dict['source']['data'], data_dict['source']['soh'], is_source=True)
            src_dl = DataLoader(src_ds, batch_size=self.config.BATCH_SIZE, shuffle=True, drop_last=True)
        else:
            src_dl = None

        # 目标域
        if data_dict['target']['data'] is not None:
            tgt_ds = BatteryDataset(data_dict['target']['data'], data_dict['target']['soh'], is_source=False)
            tgt_dl = DataLoader(tgt_ds, batch_size=self.config.BATCH_SIZE, shuffle=True, drop_last=True)
        else:
            tgt_dl = None

        return src_dl, tgt_dl