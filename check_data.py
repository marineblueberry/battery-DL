import os
import glob
import h5py
import scipy.io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy import interpolate
from scipy.signal import medfilt, savgol_filter
from scipy.ndimage import gaussian_filter1d
import warnings

# 忽略 Pandas 和 Scipy 的警告
warnings.filterwarnings('ignore')

# 设置绘图字体，防止中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class RobustDataInspector:
    def __init__(self, root_dir="dataset"):
        self.root_dir = root_dir

    # =========================================================
    # 核心工具：来自 DataLoader V3 的强壮逻辑
    # =========================================================

    def _get_voltage_range(self, name):
        """V3 逻辑：根据数据集名称智能判断电压窗口"""
        name = name.lower()
        # LFP (MIT/Oxford/Dataset#5)
        if any(k in name for k in ['mit', 'dataset#5', 'oxford', 'lfp']):
            return 2.6, 3.8  # 可视化时范围稍微宽一点
        # NCM/LCO (NASA/CALCE/Dataset#3)
        return 3.0, 4.3

    def _get_nominal_capacity(self, name):
        name = name.lower()
        if 'oxford' in name: return 0.74
        if 'mit' in name: return 1.1
        if 'dataset#3' in name: return 2.7
        if 'calce' in name: return 1.35  # CALCE 默认
        if 'nasa' in name: return 2.0
        return 2.0

    def _calc_ic(self, v, q, v_range, dataset_type='NCM'):
        """
        高鲁棒性 IC 曲线计算 (包含 NaN 清洗与 MKL 崩溃防护)
        """
        try:
            # ==========================================
            # 1. 数据清洗 (防止 MKL ERROR 的关键！)
            # ==========================================
            # 移除 NaN 和 Inf
            valid_mask = np.isfinite(v) & np.isfinite(q)
            v = v[valid_mask]
            q = q[valid_mask]
    
            if len(v) < 10: return None, None # 数据点太少，直接丢弃
    
            # 排序
            sorted_indices = np.argsort(v)
            v = v[sorted_indices]
            q = q[sorted_indices]
    
            # 去除重复电压 (Pchip 插值必须要求 x 严格单调)
            v, unique_idx = np.unique(v, return_index=True)
            q = q[unique_idx]
    
            # ==========================================
            # 2. 截取有效电压窗口
            # ==========================================
            # LFP 电池 (MIT) 的有效 IC 特征主要在 3.3V-3.6V
            if dataset_type == 'LFP':
                v_min, v_max = max(v_range[0], 3.2), min(v_range[1], 3.6)
            else:
                v_min, v_max = v_range
    
            mask = (v >= v_min) & (v <= v_max)
            # 只要数据点少于 20 个，或者覆盖范围太小，就不要硬算，否则 fitting 会崩
            if mask.sum() < 20: return None, None
            
            v_valid = v[mask]
            q_valid = q[mask]
    
            # ==========================================
            # 3. 统一插值
            # ==========================================
            target_v = np.linspace(v_min, v_max, 200)
            
            try:
                # Pchip 能够保持单调性，避免震荡
                f = interpolate.PchipInterpolator(v_valid, q_valid, extrapolate=False)
                target_q = f(target_v)
                
                # 插值可能在边界产生 NaN，再次清洗
                target_q = np.nan_to_num(target_q, nan=0.0)
            except:
                return None, None
    
            # ==========================================
            # 4. 平滑处理 (MKL ERROR 高发区)
            # ==========================================
            # 动态调整窗口：确保窗口长度必须是奇数，且小于数据长度
            data_len = len(target_q)
            # NCM 默认 31，LFP 默认 15
            base_win = 31 if dataset_type == 'NCM' else 15
            
            # 强制保护：窗口长度不能超过数据长度，且必须 >= 5 (polyorder=3)
            win_len = min(base_win, data_len)
            if win_len % 2 == 0: win_len -= 1 # 必须是奇数
            
            if win_len < 5:
                # 数据太短，无法平滑，直接跳过 Savgol
                pass
            else:
                try:
                    target_q = savgol_filter(target_q, window_length=win_len, polyorder=3)
                except Exception as e:
                    # 如果平滑失败，就用原始数据，不要让程序崩溃
                    # print(f"Savgol warning: {e}")
                    pass
    
            # ==========================================
            # 5. 微分计算 dQ/dV
            # ==========================================
            dv = np.gradient(target_v)
            ic = np.gradient(target_q) / dv
            
            # 后处理：高斯微调，消除锯齿
            ic = gaussian_filter1d(ic, sigma=2.0)
            
            return target_v, ic
    
        except Exception as e:
            # 捕获所有数学计算错误，打印并跳过，而不是让整个程序崩溃
            # print(f"IC Calc Critical Error: {e}")
            return None, None

    # =========================================================
    # 1. CALCE 解析 (修复版 - 解决表头识别和循环索引拼接问题)
    # =========================================================
    def load_calce(self, dir_path):
        folder_name = os.path.basename(dir_path)
        # print(f"  [CALCE] 扫描: {folder_name}", end=" ")

        # 1. 扫描所有 Excel
        xlsx_files = sorted(
            [f for f in glob.glob(os.path.join(dir_path, '*.xlsx')) if not os.path.basename(f).startswith('~$')])
        if not xlsx_files: return None

        # 2. 【核心修复】利用 Info Sheet 获取真实时间并排序
        file_order = []  # 存元组 (date_time, file_path)

        # print("    -> 正在读取 Info 排序文件...")
        for p in xlsx_files:
            try:
                # 只读 Info 表 (通常是第一个) 的前几行，速度极快
                # header=None 因为表头位置不固定
                info_df = pd.read_excel(p, sheet_name=0, header=None, nrows=10)

                # 在 Info 表里找 "Start_DateTime"
                date_str = None
                found_date = False
                for r in range(len(info_df)):
                    row_vals = info_df.iloc[r].astype(str).values
                    # 寻找包含 Start_DateTime 的列索引
                    for c_idx, val in enumerate(row_vals):
                        if 'Start_DateTime' in val:
                            # 通常时间在下一行的同一列
                            if r + 1 < len(info_df):
                                date_str = info_df.iloc[r + 1, c_idx]
                                found_date = True
                            break
                    if found_date: break

                # 如果没找到，尝试文件名里的日期 (备选方案)
                if not found_date:
                    # CALCE 文件名格式通常包含日期 cx2_16_1_30_12 (1月30日12年?)
                    # 这里简单用文件修改时间兜底，防止报错
                    date_str = os.path.getmtime(p)

                file_order.append((date_str, p))
            except:
                # 出错就放到最后
                file_order.append(('9999-99-99', p))

        # 按真实开始时间排序文件！
        file_order.sort(key=lambda x: str(x[0]))
        sorted_files = [x[1] for x in file_order]

        # 3. 按正确顺序读取 Channel 数据
        full_dfs = []
        global_cycle_offset = 0
        last_file_max_cycle = 0

        # print(f"    -> 正在按序加载 {len(sorted_files)} 个文件...")

        for p in sorted_files:
            try:
                # 读取数据表 (包含 Channel 的表)
                xls = pd.ExcelFile(p)
                target_sheet = next((s for s in xls.sheet_names if 'Channel' in s or 'Data' in s), None)

                # 如果没找到 Channel 表，可能是第2个表
                if target_sheet is None and len(xls.sheet_names) > 1:
                    target_sheet = xls.sheet_names[1]

                if target_sheet is None: continue

                # 读取数据
                # 寻找表头
                temp = pd.read_excel(xls, sheet_name=target_sheet, header=None, nrows=20)
                header_idx = -1
                for i, row in temp.iterrows():
                    row_str = row.astype(str).values
                    if any('Voltage' in s for s in row_str) and any('Current' in s for s in row_str):
                        header_idx = i
                        break

                df = pd.read_excel(xls, sheet_name=target_sheet, header=0 if header_idx == -1 else header_idx)

                # 列名清洗
                rename_map = {}
                for c in df.columns:
                    c_str = str(c).strip()
                    if 'Cycle' in c_str:
                        rename_map[c] = 'Cycle_Index'
                    elif 'Voltage' in c_str:
                        rename_map[c] = 'Voltage'
                    elif 'Current' in c_str:
                        rename_map[c] = 'Current'
                    elif 'Time' in c_str and 'Step' not in c_str and 'Date' not in c_str:
                        rename_map[c] = 'Time'

                df = df.rename(columns=rename_map)
                if 'Voltage' not in df.columns or 'Cycle_Index' not in df.columns: continue

                # 数据子集
                subset = df[['Cycle_Index', 'Voltage', 'Current', 'Time']].dropna()

                # === 关键：循环号拼接 (Stitching) ===
                # 当前文件的最小循环
                curr_min = subset['Cycle_Index'].min()

                # 如果当前文件循环号重置了 (比如变成了1)，或者比上一个文件的结束还小
                # 说明需要接上 global_cycle_offset
                if curr_min < last_file_max_cycle:
                    # 计算新的偏移量：让当前文件的第1圈接在上一个文件的最后一圈后面
                    # 例如：上一个结束于 500，当前从 1 开始 -> 偏移 500
                    # 但有时当前文件是从 501 开始的，那就不需要动

                    # 简单策略：如果发生回跳，就认为是新的一段，累加偏移
                    global_cycle_offset = last_file_max_cycle

                # 应用偏移 (注意：如果文件本身是接续的，curr_min > last_file_max_cycle，此时不应加 offset)
                # 这里我们需要判断是否“重置”了。
                # 判定重置：当前最小循环 < 上一个最大循环
                if curr_min <= last_file_max_cycle:
                    subset['Cycle_Index'] += global_cycle_offset

                # 更新记录
                last_file_max_cycle = subset['Cycle_Index'].max()

                full_dfs.append(subset)
            except:
                continue

        if not full_dfs: return None

        # 4. 合并 (此时已经是正确顺序，不需要再 sort_values('Time'))
        full_df = pd.concat(full_dfs, ignore_index=True)

        unique_cycs = full_df['Cycle_Index'].unique()
        print(f"  [CALCE] {folder_name}: 成功加载 {len(unique_cycs)} 圈 (Info排序修正版)")

        # === 后续提取逻辑 (复用您原有的代码，保持不变) ===
        caps = []
        v_curves, ic_curves, sel_cycles = [], [], []
        v_conf = (3.4, 4.1)
        step = max(1, len(unique_cycs) // 80)

        for c in unique_cycs[::step]:
            df_c = full_df[full_df['Cycle_Index'] == c]
            if len(df_c) < 50: continue

            # 放电容量
            d_mask = df_c['Current'] < -0.01
            if d_mask.sum() > 20:
                # 简单积分
                dt = np.diff(df_c.loc[d_mask, 'Time'], prepend=df_c.loc[d_mask, 'Time'].iloc[0])
                # 注意：跨文件时 Time 会跳变，这里 diff 可能会出现负数或极大值
                # 修正 dt：如果 dt < 0 或 dt > 1000，说明跨文件了，设为 0
                dt = np.where((dt < 0) | (dt > 600), 1.0, dt)  # 假设采样间隔约 1s

                cap = np.sum(np.abs(df_c.loc[d_mask, 'Current'] * dt)) / 3600.0

                if 0.1 < cap < 5.0:
                    caps.append(cap)
                    sel_cycles.append(c)

                    # 充电 IC
                    c_mask = df_c['Current'] > 0.05
                    if c_mask.sum() > 20:
                        c_v = df_c.loc[c_mask, 'Voltage'].values
                        c_t = df_c.loc[c_mask, 'Time'].values
                        c_dt = np.diff(c_t, prepend=c_t[0])
                        c_dt = np.where((c_dt < 0) | (c_dt > 600), 1.0, c_dt)

                        c_q = np.cumsum(df_c.loc[c_mask, 'Current'].values * c_dt) / 3600.0
                        gv, gic = self._calc_ic(c_v, c_q, v_conf, dataset_type='NCM')

                        if gv is not None:
                            v_curves.append(gv)
                            ic_curves.append(gic)
                        else:
                            v_curves.append(np.zeros(200))
                            ic_curves.append(np.zeros(200))
                    else:
                        v_curves.append(np.zeros(200))
                        ic_curves.append(np.zeros(200))

        if not caps: return None

        # 裁剪对齐
        min_len = min(len(caps), len(v_curves))
        nom_cap = max(caps[:5]) if caps else 1.1

        return {
            'name': f'CALCE ({folder_name})',
            'cycles': np.array(sel_cycles[:min_len]),
            'soh': np.array(caps[:min_len]) / nom_cap,
            'vis_cycles': sel_cycles[:min_len],
            'vis_v': v_curves[:min_len],
            'vis_ic': ic_curves[:min_len]
        }
    # =========================================================
    # 2. NASA 解析 (修复 no field Time_measured 问题)
    # =========================================================
    def load_nasa(self, path):
        fname = os.path.basename(path)
        print(f"  [NASA] 解析: {fname}", end=" ")
        try:
            data = scipy.io.loadmat(path)
            # NASA 的结构名通常跟文件名不同，找第一个非 __ 开头的
            name = next(k for k in data.keys() if not k.startswith('__'))
            struct = data[name][0][0][0][0]

            # [V3 逻辑] 兼容不同的字段名
            def get_field(idx, possible_names):
                step_data = struct[idx][3][0]
                dtype_names = step_data.dtype.names
                for target in possible_names:
                    if target in dtype_names:
                        return step_data[target][0].flatten()
                return None

            cycles = []
            for i in range(struct.shape[0]):
                ctype = str(struct[i][0][0])
                if ctype == 'charge' or ctype == 'discharge':
                    cycles.append({'type': ctype, 'idx': i})

            caps = []
            v_curves, ic_curves, sel_cycles = [], [], []
            v_conf = self._get_voltage_range("nasa")

            print("...", end="", flush=True)

            cyc_count = 0
            for i in range(len(cycles) - 1):
                curr_c = cycles[i]
                next_d = cycles[i + 1]

                if curr_c['type'] == 'charge' and next_d['type'] == 'discharge':
                    # 1. 获取容量
                    # 容量通常在放电步的 'Capacity' 字段
                    d_idx = next_d['idx']
                    cap_val = get_field(d_idx, ['Capacity'])
                    if cap_val is None: continue
                    caps.append(cap_val[0])  # Capacity 是个标量

                    # 2. 获取充电曲线
                    c_idx = curr_c['idx']
                    v = get_field(c_idx, ['Voltage_measured', 'Voltage'])
                    curr = get_field(c_idx, ['Current_measured', 'Current'])
                    t = get_field(c_idx, ['Time_measured', 'Time'])

                    if v is None or curr is None or t is None:
                        continue

                    # 计算 Q
                    q = np.cumsum(curr * np.diff(t, prepend=t[0])) / 3600.0

                    # 抽样画图
                    if cyc_count % 10 == 0:
                        gv, gic = self._calc_ic(v, q, v_conf, dataset_type='NCM')
                        if gv is not None:
                            v_curves.append(gv)
                            ic_curves.append(gic)
                            sel_cycles.append(cyc_count)
                    cyc_count += 1

            print(" -> OK")
            if not caps: return None
            return {
                'name': f'NASA ({fname})',
                'cycles': np.arange(len(caps)),
                'soh': np.array(caps) / 2.0,  # NASA B0005 额定约 2.0Ah
                'vis_cycles': sel_cycles, 'vis_v': v_curves, 'vis_ic': ic_curves
            }
        except Exception as e:
            print(f" -> Err: {e}")
            return None

    # =========================================================
    # 3. MIT (HDF5) - 改进版：针对 LFP 电池特性优化
    # =========================================================
    def load_mit(self, path):
        fname = os.path.basename(path)
        print(f"  [MIT] 解析: {fname}", end=" ")

        # 必须是那个 3GB 的大文件
        if '2017' not in fname and 'batch' not in fname:
            print("-> 跳过 (文件名不匹配)")
            return None

        try:
            import h5py
            # MIT (LFP) 电池必须用窄窗口，否则 IC 曲线就是一条直线
            v_conf = (3.2, 3.6)  # 锁定 3.2V - 3.6V 才能看到峰

            with h5py.File(path, 'r') as f:
                batch = f['batch']
                cycle_refs = batch['cycles'][:]  # shape (124, 1)

                # 为了演示，我们只取前 2 个电池 (MIT 有 124 个电池)
                # 真实训练时可以去掉 [:2]
                target_cells = range(min(len(cycle_refs), 2))

                full_result = {
                    'name': 'MIT (LFP)',
                    'cycles': [],
                    'soh': [],
                    'vis_cycles': [],
                    'vis_v': [],
                    'vis_ic': []
                }

                total_curves = 0

                for i in target_cells:
                    ref = cycle_refs[i][0]
                    # HDF5 解引用
                    cell_struct = f[ref]

                    # 获取循环数
                    # cell_struct['I'] 是一个 (N_cycles, 1) 的引用数组
                    n_cycles = cell_struct['I'].shape[0]

                    # 提取 Summary 里的放电容量作为 SOH 真值
                    # summary = f[cell_struct['summary'][0,0]] # 这里比较复杂，简化直接算

                    # 降采样：每 50 圈取一次，避免内存爆炸
                    for c_idx in range(1, n_cycles, 50):
                        try:
                            # 提取 V, I, T, Q
                            v_ref = cell_struct['V'][c_idx, 0]
                            i_ref = cell_struct['I'][c_idx, 0]
                            t_ref = cell_struct['t'][c_idx, 0]

                            v = f[v_ref][:].flatten()
                            curr = f[i_ref][:].flatten()
                            t = f[t_ref][:].flatten()

                            # 简单的异常过滤
                            if len(v) < 100: continue

                            # === 提取充电片段 ===
                            # MIT 数据里包含了充放电，我们需要 current > 0 的部分
                            c_mask = curr > 0.05
                            if c_mask.sum() < 50: continue

                            c_v = v[c_mask]
                            c_i = curr[c_mask]
                            c_t = t[c_mask]

                            # 重新计算容量 (Ah)
                            dt = np.diff(c_t, prepend=c_t[0]) / 60.0  # 分钟
                            c_q = np.cumsum(c_i * dt) / 60.0  # Ah

                            # === 提取放电容量 (作为标签) ===
                            d_mask = curr < -0.05
                            if d_mask.sum() > 50:
                                d_t = t[d_mask]
                                d_i = curr[d_mask]
                                d_dt = np.diff(d_t, prepend=d_t[0]) / 60.0
                                q_dis = np.sum(np.abs(d_i * d_dt)) / 60.0
                            else:
                                q_dis = 1.1  # fallback

                            # === 关键：IC 计算 (传入 LFP 类型) ===
                            gv, gic = self._calc_ic(c_v, c_q, v_conf, dataset_type='LFP')

                            if gv is not None:
                                full_result['vis_cycles'].append(c_idx)
                                full_result['vis_v'].append(gv)
                                full_result['vis_ic'].append(gic)
                                full_result['cycles'].append(c_idx)
                                full_result['soh'].append(q_dis)
                                total_curves += 1

                        except Exception as e:
                            continue

                print(f"-> OK (提取了 {total_curves} 条曲线)")

                if total_curves == 0: return None

                # 转换为 numpy
                full_result['cycles'] = np.array(full_result['cycles'])
                nom_cap = 1.1  # MIT A123 电池标称 1.1Ah
                full_result['soh'] = np.array(full_result['soh']) / nom_cap

                return full_result

        except Exception as e:
            print(f"-> 失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    # =========================================================
    # 4. Oxford - 使用改进的 IC 计算函数
    # =========================================================
    def load_oxford(self, path):
        print(f"  [Oxford] 解析: {os.path.basename(path)}", end=" ")
        try:
            mat = scipy.io.loadmat(path, simplify_cells=True)
            cell_key = [k for k in mat.keys() if 'cell' in k.lower()][0]
            cdata = mat[cell_key]
            cyc_keys = [k for k in cdata.keys() if k.startswith('cyc')]

            caps = []
            v_curves, ic_curves, sel_cycles = [], [], []
            v_conf = self._get_voltage_range("oxford")

            print("...", end="", flush=True)
            for i, k in enumerate(cyc_keys):
                try:
                    cyc = cdata[k]
                    if 'C1ch' not in cyc: continue
                    q = np.array(cyc['C1ch']['q']).flatten()
                    v = np.array(cyc['C1ch']['v']).flatten()
                    if np.mean(q) > 10: q /= 1000.0

                    cap = q[-1] if len(q) > 0 else 0
                    caps.append(cap)

                    if i % max(1, len(cyc_keys) // 50) == 0:
                        # 使用新的 _calc_ic 函数，针对 Oxford 噪声大的问题
                        gv, gic = self._calc_ic(v, q, v_conf, dataset_type='LFP')
                        if gv is not None:
                            v_curves.append(gv)
                            ic_curves.append(gic)
                            sel_cycles.append(i)
                except:
                    continue

            print(" -> OK")
            return {
                'name': f'Oxford ({cell_key})',
                'cycles': np.arange(len(caps)),
                'soh': np.array(caps) / 0.74,
                'vis_cycles': sel_cycles, 'vis_v': v_curves, 'vis_ic': ic_curves
            }
        except Exception as e:
            print(f" -> Err: {e}")
            return None

    # =========================================================
    # 5. Excel (Generic)
    # =========================================================
    def load_excel(self, path):
        print(f"  [Excel] 解析: {os.path.basename(path)}", end=" ")
        try:
            df = pd.read_excel(path, header=1).fillna(0)

            # 简单寻找 'V' 列和 'Cap' 列
            v_cols = [c for c in df.columns if 'V' in str(c) and 'Cycle' not in str(c)]
            cap_col = next((c for c in df.columns if 'cap' in str(c).lower()), None)

            if not v_cols:
                print("-> Err: 无电压列")
                return None

            # 解析电压值
            v_vals = []
            import re
            valid_cols = []
            for c in v_cols:
                try:
                    val = float(re.findall(r"[-+]?\d*\.\d+|\d+", str(c))[0])
                    v_vals.append(val)
                    valid_cols.append(c)
                except:
                    continue

            # 排序
            idx = np.argsort(v_vals)
            v_vals = np.array(v_vals)[idx]
            valid_cols = [valid_cols[i] for i in idx]

            cap_matrix = df[valid_cols].values
            caps = np.max(cap_matrix, axis=1)

            v_curves, ic_curves, sel_cycles = [], [], []
            v_conf = self._get_voltage_range(os.path.basename(path))

            print("...", end="", flush=True)
            step = max(1, len(caps) // 50)
            for i in range(0, len(caps), step):
                q = cap_matrix[i]
                dv = np.gradient(v_vals)
                ic = np.gradient(q) / dv
                ic = gaussian_filter1d(ic, sigma=2.0)

                # 截取
                mask = (v_vals >= v_conf[0]) & (v_vals <= v_conf[1])
                if mask.sum() > 5:
                    v_curves.append(v_vals[mask])
                    ic_curves.append(ic[mask])
                    sel_cycles.append(i)

            print(" -> OK")
            return {
                'name': os.path.basename(path),
                'cycles': np.arange(len(caps)),
                'soh': caps / caps[0],
                'vis_cycles': sel_cycles, 'vis_v': v_curves, 'vis_ic': ic_curves
            }
        except Exception as e:
            print(f" -> Err: {e}")
            return None

    # =========================================================
    # 主扫描逻辑
    # =========================================================
    def scan_and_plot(self):
        print(f"[-] 开始全量数据集扫描: {self.root_dir} ...")

        results = []

        # 1. 扫描文件夹 (CALCE 专用)
        for root, dirs, files in os.walk(self.root_dir):
            for d in dirs:
                # 只要文件夹名里包含 'calce' 或 'cx'，就当作 CALCE 文件夹处理
                if 'calce' in d.lower() or 'cx' in d.lower():
                    res = self.load_calce(os.path.join(root, d))
                    if res: results.append(res)

        # 2. 扫描单文件
        all_files = glob.glob(os.path.join(self.root_dir, "**/*.*"), recursive=True)
        processed_files = set()  # 防止重复处理

        for p in all_files:
            if p in processed_files: continue
            fname = os.path.basename(p).lower()

            res = None
            if fname.endswith('.mat'):
                if 'mit' in fname:
                    res = self.load_mit(p)
                elif 'oxford' in fname:
                    res = self.load_oxford(p)
                elif 'nasa' in fname or 'b00' in fname:
                    res = self.load_nasa(p)
            elif fname.endswith('.xlsx'):
                # 排除 CALCE 文件夹里的 excel (因为已经被 load_calce 处理了)
                if 'calce' not in p.lower() and 'cx' not in p.lower() and 'dataset' in fname:
                    res = self.load_excel(p)

            if res:
                results.append(res)
                processed_files.add(p)

        if not results:
            print("[!] 未找到有效数据集")
            return

        self.plot_all(results)

    def plot_all(self, results):
        n = len(results)
        print(f"\n[-] 正在绘制 {n} 个数据集的图表...")

        cols = 2
        rows = n
        fig = plt.figure(figsize=(16, 5 * rows))

        for i, res in enumerate(results):
            # 左图: SOH
            ax1 = fig.add_subplot(rows, cols, i * 2 + 1)
            ax1.plot(res['cycles'], res['soh'], color='#1f77b4', lw=2)
            ax1.set_title(f"{res['name']} - SOH 衰退", fontsize=12, fontweight='bold')
            ax1.set_ylabel('SOH')
            ax1.grid(True, linestyle='--', alpha=0.5)
            ax1.set_ylim(-0.05, 1.1)

            # 右图: IC
            ax2 = fig.add_subplot(rows, cols, i * 2 + 2)
            cmap = cm.get_cmap('jet')
            norm = plt.Normalize(0, max(res['cycles']))

            for cyc, v, ic in zip(res['vis_cycles'], res['vis_v'], res['vis_ic']):
                c = cmap(norm(cyc))
                ax2.plot(v, ic, color=c, alpha=0.6, lw=1)

            ax2.set_title(f"IC 曲线演变 (dQ/dV)", fontsize=12)
            ax2.set_xlabel('Voltage (V)')

            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            plt.colorbar(sm, ax=ax2, label='Cycles')

        plt.tight_layout()
        plt.savefig("check_all_datasets_v2.png", dpi=150)
        print(f"[√] 完成！图片已保存至: check_all_datasets_v2.png")
        plt.show()


if __name__ == "__main__":
    inspector = RobustDataInspector()
    inspector.scan_and_plot()