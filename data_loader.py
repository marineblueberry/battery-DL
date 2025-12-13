import numpy as np
import pandas as pd
import scipy.io
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from scipy import interpolate
from scipy.signal import savgol_filter  # <--- 新增：用于平滑微分曲线
import os
import glob
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


class BatteryDataLoader:
    def __init__(self, config):
        self.config = config

    def prepare_data(self, source_file, target_file):
        """主入口"""
        print("=" * 50)
        print("数据准备阶段 (双通道模式: Q-V Curve + IC Curve)")
        print("=" * 50)

        print(f"[-] 正在处理源域: {source_file}")
        source_data, source_labels = self._load_file_smart(source_file)

        print(f"[-] 正在处理目标域: {target_file}")
        target_data, target_labels = self._load_file_smart(target_file)

        if source_data is None or len(source_data) == 0:
            raise ValueError(f"源域数据加载失败 (0样本): {source_file}")
        if target_data is None or len(target_data) == 0:
            raise ValueError(f"目标域数据加载失败 (0样本): {target_file}")

        source_soh = self._calculate_soh(source_labels)
        target_soh = self._calculate_soh(target_labels)

        print("[-] 正在进行数据增强...")
        # 注意：数据增强会自动适配 (N, 2, 128) 的形状
        source_data_aug, source_soh_aug = self._augment_data(source_data, source_soh)

        print(f"[完成] 源域样本数: {len(source_data_aug)} (Shape: {source_data_aug.shape})")
        print(f"[完成] 目标域样本数: {len(target_data)} (Shape: {target_data.shape})")

        return {
            'source': {'data': source_data_aug, 'label': source_soh_aug},
            'target': {'data': target_data, 'label': target_soh}
        }

    def _load_file_smart(self, file_path):
        if os.path.isdir(file_path):
            return self._load_calce_data_merged(file_path)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        filename = os.path.basename(file_path)
        if file_path.endswith('.mat') and ('B0' in filename or 'NASA' in file_path):
            return self._load_nasa_mat_proven(file_path)
        elif file_path.endswith('.xlsx'):
            return self._load_custom_excel(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {filename}")

    # =========================================================
    # 新增核心功能：IC 曲线计算与双通道堆叠
    # =========================================================
    def _calculate_ic_curve(self, q_curve):
        """
        计算增量容量曲线 (dQ/dV)
        :param q_curve: 插值后的容量曲线 Q(V)
        :return: 归一化的 IC 曲线
        """
        # 1. 计算微分 dQ/dV
        # 电压步长 dv
        dv = (self.config.MAX_VOLTAGE - self.config.MIN_VOLTAGE) / self.config.INPUT_SIZE
        if dv == 0: dv = 1e-6

        # 使用梯度计算导数
        ic = np.gradient(q_curve, dv)

        # 2. Savitzky-Golay 平滑 (关键步骤，去除微分噪声)
        # window_length=15, polyorder=2
        try:
            ic_smooth = savgol_filter(ic, window_length=31, polyorder=2)
        except:
            ic_smooth = ic  # 如果数据太短无法平滑，则保持原样

        # 3. 归一化 (IC 峰值差异很大，归一化有助于训练)
        mi, ma = np.min(ic_smooth), np.max(ic_smooth)
        if ma - mi == 0:
            return ic_smooth
        return (ic_smooth - mi) / (ma - mi)

    def _make_dual_channel(self, raw_q_curve):
        """
        将单条 Q-V 曲线转换为双通道 (2, Length)
        Channel 0: 归一化的 Q-V 曲线
        Channel 1: 归一化的 IC 曲线
        """
        # 通道 1: 原始 Q 曲线 (归一化)
        ch0 = self._normalize_curve(raw_q_curve)

        # 通道 2: IC 曲线 (计算 + 归一化)
        ch1 = self._calculate_ic_curve(raw_q_curve)

        # 堆叠 -> (2, Length)
        return np.stack([ch0, ch1], axis=0)

    # =========================================================
    # CALCE 加载器 (修改版)
    # =========================================================
    def _load_calce_data_merged(self, dir_path):
        print(f"   [CALCE Loader] 扫描目录: {dir_path}")
        xlsx_files = glob.glob(os.path.join(dir_path, '*.xlsx'))
        if not xlsx_files: return None, None

        file_map = []
        for p in xlsx_files:
            try:
                header = pd.read_excel(p, sheet_name=1, nrows=1)
                if 'Date_Time' in header.columns:
                    t_str = str(header['Date_Time'][0])
                    file_map.append({'p': p, 't': t_str})
            except:
                pass

        file_map.sort(key=lambda x: x['t'])
        sorted_files = [x['p'] for x in file_map]

        df_list = []
        global_cycle_offset = 0

        for p in sorted_files:
            try:
                df = pd.read_excel(p, sheet_name=1)
                df.columns = [c.strip() for c in df.columns]
                if 'Cycle_Index' in df.columns and 'Step_Index' in df.columns:
                    local_cycles = df['Cycle_Index'].unique()
                    if len(local_cycles) == 0: continue
                    local_min = local_cycles.min()

                    if global_cycle_offset > 0:
                        shift = (global_cycle_offset + 1) - local_min
                        df['Cycle_Index'] += shift

                    global_cycle_offset = df['Cycle_Index'].max()
                    df_list.append(df)
            except:
                continue

        if not df_list: return None, None
        full_df = pd.concat(df_list, ignore_index=True)

        raw_samples = []
        raw_labels = []

        cycles = full_df['Cycle_Index'].unique()
        cycles.sort()

        for c in cycles:
            df_lim = full_df[full_df['Cycle_Index'] == c]
            # 充电 Step
            df_c = df_lim[df_lim['Step_Index'] == 2]
            grid_q = None

            if len(df_c) > 10:
                c_v = df_c['Voltage(V)'].values
                c_c = df_c['Current(A)'].values
                times = df_c['Test_Time(s)'].values
                dt = np.diff(times, prepend=times[0])
                dt[dt < 0] = 0;
                dt[dt > 600] = 0
                q_accumulated = np.cumsum(c_c * dt) / 3600.0
                grid_q = self._grid_data(c_v, q_accumulated)

            # 放电 Step
            df_d = df_lim[df_lim['Step_Index'] == 7]
            discharge_cap = 0
            if len(df_d) > 0:
                d_c = df_d['Current(A)'].values
                d_t = df_d['Test_Time(s)'].values
                time_diff = np.diff(d_t, prepend=d_t[0])
                time_diff[time_diff < 0] = 0;
                time_diff[time_diff > 600] = 0
                discharge_cap = np.sum(np.abs(time_diff * d_c / 3600.0))

            if grid_q is not None and 0.1 < discharge_cap < 5.0:
                # === 修改处：生成双通道数据 ===
                dual_channel_sample = self._make_dual_channel(grid_q)
                raw_samples.append(dual_channel_sample)
                raw_labels.append(discharge_cap)

        if len(raw_labels) > 0:
            raw_labels = np.array(raw_labels)
            raw_samples = np.array(raw_samples)  # Shape: (N, 2, 128)
            valid_indices = self._drop_outlier(raw_labels, len(raw_labels), bins=40)
            return raw_samples[valid_indices], raw_labels[valid_indices]
        else:
            return None, None

    # =========================================================
    # NASA 加载器 (修改版)
    # =========================================================
    def _load_nasa_mat_proven(self, file_path):
        return self._load_nasa_mat_impl(file_path)

    def _load_nasa_mat_impl(self, file_path):
        print(f"   [NASA Loader] 正在加载文件: {os.path.basename(file_path)}")
        try:
            # 1. 加载 .mat 文件
            raw_data = self._helper_load_mat(file_path)
            if not raw_data:
                print("   [Error] .mat 文件为空或无法解析")
                return None, None

            _, capacity_list = self._helper_get_battery_capacity(raw_data)
            charge_data_list = self._helper_get_battery_values(raw_data, 'charge')

            samples, labels = [], []
            min_len = min(len(capacity_list), len(charge_data_list))

            print(f"   [Debug] 发现 {min_len} 个充放电循环")

            for i in range(min_len):
                try:
                    c_data = charge_data_list[i]
                    vol_key = self._get_key(c_data, ['Voltage', 'Voltage_measured'])
                    cur_key = self._get_key(c_data, ['Current', 'Current_measured'])
                    time_key = self._get_key(c_data, ['Time', 'Time_measured'])

                    if not vol_key or not cur_key: continue

                    voltage = np.array(c_data[vol_key]).flatten()
                    current = np.array(c_data[cur_key]).flatten()
                    time = np.array(c_data[time_key]).flatten() if time_key else np.arange(len(voltage))

                    # 检查电压范围
                    mask = (voltage >= self.config.MIN_VOLTAGE) & (voltage <= self.config.MAX_VOLTAGE)

                    # NASA 数据有时有效点很少，放宽限制到 5 个点
                    if np.sum(mask) < 5:
                        continue

                    v_seg, i_seg, t_seg = voltage[mask], current[mask], time[mask]
                    dt = np.diff(t_seg, prepend=t_seg[0]) if len(t_seg) > 1 else np.zeros_like(t_seg)
                    q_seg = np.cumsum(i_seg * dt) / 3600.0

                    # 插值到标准长度
                    grid_q = self._grid_data(v_seg, q_seg)

                    if grid_q is not None:
                        # ==========================================
                        # 【关键修改】这里必须调用 _make_dual_channel
                        # 原来的代码是 _normalize_curve，导致了维度缺失
                        # ==========================================
                        dual_sample = self._make_dual_channel(grid_q)
                        samples.append(dual_sample)
                        labels.append(capacity_list[i])

                except Exception as e:
                    # print(f"Cycle {i} error: {e}")
                    continue

            if len(samples) == 0:
                print("   [Warning] NASA 数据提取后样本数为 0，请检查 Config 电压范围")
                return None, None

            # 转换为 Numpy 数组
            samples = np.array(samples)  # Shape 应该是 (N, 2, 128)
            labels = np.array(labels)

            # 【可选优化】NASA 数据标签平滑，消除容量回升噪声
            try:
                from scipy.signal import savgol_filter
                if len(labels) > 15:
                    labels = savgol_filter(labels, 15, 3)
            except ImportError:
                pass

            return samples, labels

        except Exception as e:
            print(f"   [Error] NASA 加载严重错误: {e}")
            return None, None

    def _get_key(self, data_dict, candidates):
        for key in candidates:
            if key in data_dict: return key
        return None
    # =========================================================
    # Excel 加载器 (修改版)
    # =========================================================
    def _load_custom_excel(self, file_path):
        try:
            print(f"   [Excel Loader] 加载: {os.path.basename(file_path)}")
            df = pd.read_excel(file_path, header=1, engine='openpyxl')
            if df.isnull().values.any(): df.fillna(0, inplace=True)
            v_cols = [c for c in df.columns if 'V' in str(c) and 'time' not in str(c).lower()]
            samples = []

            if len(v_cols) > 0:
                raw_data = df[v_cols].values.astype(float)
            else:
                raw_data = df.values.astype(float)

            for row in raw_data:
                resampled = self._resample_simple(row, self.config.INPUT_SIZE)
                # === 修改处：生成双通道数据 ===
                # 这里假设 resampled 本身是类似 Q 曲线的数据
                dual_channel_sample = self._make_dual_channel(resampled)
                samples.append(dual_channel_sample)

            if 'Capacity' in df.columns:
                capacities = df['Capacity'].values
            else:
                capacities = np.max(raw_data, axis=1)
            return np.array(samples), np.array(capacities)
        except:
            return None, None

    # =========================================================
    # 工具函数
    # =========================================================
    def _drop_outlier(self, array, count, bins):
        index = []
        if bins >= count: bins = max(1, count // 2)
        range_ = np.arange(1, count, bins)
        for i in range_[:-1]:
            array_lim = array[i:i + bins]
            if len(array_lim) < 2: continue
            sigma = np.std(array_lim)
            mean = np.mean(array_lim)
            th_max, th_min = mean + sigma * 2, mean - sigma * 2
            idx = np.where((array_lim < th_max) & (array_lim > th_min))[0]
            idx = idx + i
            index.extend(list(idx))
        if len(index) == 0: return np.arange(count)
        return np.array(index).astype(int)

    def _grid_data(self, x, y):
        try:
            sorted_idx = np.argsort(x)
            x = x[sorted_idx]
            y = y[sorted_idx]
            x, unique_idx = np.unique(x, return_index=True)
            y = y[unique_idx]
            if len(x) < 5: return None
            # 生成固定电压网格
            target_x = np.linspace(self.config.MIN_VOLTAGE, self.config.MAX_VOLTAGE, self.config.INPUT_SIZE)
            if x.max() < self.config.MIN_VOLTAGE or x.min() > self.config.MAX_VOLTAGE: return None
            f = interpolate.interp1d(x, y, kind='linear', bounds_error=False, fill_value="extrapolate")
            return f(target_x)  # 返回 Q-Curve
        except:
            return None

    def _normalize_curve(self, curve):
        ma, mi = np.max(curve), np.min(curve)
        if ma - mi == 0: return curve
        return (curve - mi) / (ma - mi)

    def _calculate_soh(self, capacities):
        if len(capacities) == 0: return np.array([])
        init_cap = np.mean(capacities[:10]) if len(capacities) >= 10 else capacities[0]
        if init_cap == 0: return np.zeros_like(capacities)
        return np.clip(capacities / init_cap, 0, 1.2)

    def _augment_data(self, data, labels):
        # data shape: (N, 2, 128)
        # 增加高斯噪声
        noise = np.random.normal(0, 0.01, data.shape)
        aug_data = np.concatenate([data, data + noise])
        aug_labels = np.concatenate([labels, labels])
        return aug_data, aug_labels

    def create_data_loaders(self, data_dict):
        # 修改点：不再进行 unsqueeze(1)
        # 输入 data 已经是 (Batch, 2, 128)

        sx = torch.tensor(data_dict['source']['data'], dtype=torch.float32)  # (N, 2, 128)
        sy = torch.tensor(data_dict['source']['label'], dtype=torch.float32).unsqueeze(1)

        tx = torch.tensor(data_dict['target']['data'], dtype=torch.float32)  # (N, 2, 128)
        ty = torch.tensor(data_dict['target']['label'], dtype=torch.float32).unsqueeze(1)

        s_ds = TensorDataset(sx, sy)
        t_ds = TensorDataset(tx, ty)

        return (
            DataLoader(s_ds, batch_size=self.config.BATCH_SIZE, shuffle=True, drop_last=True),
            DataLoader(t_ds, batch_size=self.config.BATCH_SIZE, shuffle=False, drop_last=False)
        )

    def _resample_simple(self, signal, target_len):
        x_old = np.linspace(0, 1, len(signal))
        x_new = np.linspace(0, 1, target_len)
        f = interpolate.interp1d(x_old, signal, kind='linear')
        return f(x_new)

    def _helper_convert_to_time(self, hmm):
        year, month, day, hour, minute, second = int(hmm[0]), int(hmm[1]), int(hmm[2]), int(hmm[3]), int(hmm[4]), int(
            hmm[5])
        return datetime(year=year, month=month, day=day, hour=hour, minute=minute, second=second)

    def _helper_load_mat(self, matfile):
        data = scipy.io.loadmat(matfile)
        filename = os.path.basename(matfile).split('.')[0]
        if filename not in data: filename = [k for k in data.keys() if not k.startswith('__')][0]
        col = data[filename][0][0][0][0]
        size = col.shape[0]
        parsed_data = []
        for i in range(size):
            d1, d2 = {}, {}
            if str(col[i][0][0]) != 'impedance':
                k = list(col[i][3][0].dtype.fields.keys())
                for j in range(len(k)):
                    t = col[i][3][0][0][j][0]
                    l = [t[m] for m in range(len(t))]
                    d2[k[j]] = l
            d1['type'] = str(col[i][0][0])
            d1['temp'] = int(col[i][1][0])
            d1['time'] = str(self._helper_convert_to_time(col[i][2][0]))
            d1['data'] = d2
            parsed_data.append(d1)
        return parsed_data

    def _helper_get_battery_capacity(self, battery_data):
        cycle, capacity = [], []
        i = 1
        for bat in battery_data:
            if bat['type'] == 'discharge':
                capacity.append(bat['data']['Capacity'][0])
                cycle.append(i)
                i += 1
        return [cycle, capacity]

    def _helper_get_battery_values(self, battery_data, type_name='charge'):
        data = []
        for bat in battery_data:
            if bat['type'] == type_name:
                data.append(bat['data'])
        return data