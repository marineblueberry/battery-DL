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
import pickle
import hashlib
import re

# 忽略 Pandas 和 Scipy 的警告
warnings.filterwarnings('ignore')

# 设置绘图字体，防止中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class RobustDataInspector:
    def __init__(self, root_dir="dataset"):
        self.root_dir = root_dir
        self.all_soh_data = []  # 存储所有数据集的 SOH 用于对比

    # =========================================================
    # 核心工具：整合新版智能逻辑 + MIT 定制化
    # =========================================================
    def _get_voltage_range(self, name):
        """扩展版：智能判断电压窗口，兼容更多数据集（新增MIT LFP专属范围）"""
        name = name.lower()
        # Dataset#5 (Gotion LFP) + MIT/Oxford LFP (扩展电压范围)
        if any(k in name for k in ['dataset#5', 'lfp', 'gotion', 'mit', '2017', 'oxford']):
            return 2.0, 3.6  # MIT 放电截止2.0V，充电截止3.6V
        # Dataset#3 (Panasonic NCA)
        if 'dataset#3' in name or 'panasonic' in name:
            return 3.0, 4.2
        # NCM/LCO (NASA/CALCE)
        return 3.0, 4.3

    def _auto_fix_capacity(self, caps, name):
        """
        【V3 修复版】智能峰值归一化 + MIT 数据集强制1.1Ah基准
        解决：
        1. 电池活化导致的 SOH > 1 (容量先升后降)
        2. 起始点异常导致的 SOH 骤降
        3. 噪音导致的 C0 选取错误
        4. MIT 数据集强制 1.1Ah 作为额定容量
        """
        if len(caps) == 0:
            return np.array([]), 1.1 if 'mit' in name.lower() else 2.0

        caps = np.array(caps)

        # 1. 基础清洗：去除极小值 (认为是测试中断或错误)
        median_cap = np.median(caps)
        if median_cap <= 0:
            return np.array([]), 1.1 if 'mit' in name.lower() else 1.0

        # 将异常低点置为 NaN，稍后插值修复，或者直接平滑掉
        caps_clean = np.where(caps < median_cap * 0.5, median_cap, caps)

        # 2. 强力平滑 (消除单点噪声)
        caps_smooth = medfilt(caps_clean, kernel_size=15)  # 增大窗口

        # 3. 识别是否为 MIT 数据
        is_mit = any(k in name.lower() for k in ['mit', '2017'])

        # 4. 单位修正 (mAh -> Ah)
        if median_cap > 100:
            print(f"    [Fix] {name}: 单位 mAh -> Ah")
            caps_clean /= 1000.0
            median_cap /= 1000.0
            caps_smooth /= 1000.0

        # 5. 确定 C0 (额定容量/初始容量)
        if is_mit:
            # MIT 数据集强制 1.1Ah 作为基准
            c0 = 1.1
            print(f"    [MIT Fix] {name}: 强制C0=1.1Ah")
        else:
            # 其他数据集走智能峰值逻辑
            # 策略：扫描前 100 圈 (或总长度的 20%)，取 98分位数 而不是 Max
            search_len = min(len(caps_smooth), 100)
            if search_len < 5:
                search_len = len(caps_smooth)
            start_idx = min(3, len(caps_smooth) - 1)
            search_area = caps_smooth[start_idx: search_len]

            if len(search_area) > 0:
                c0 = np.percentile(search_area, 98)
            else:
                c0 = np.max(caps_smooth)

            if c0 <= 1e-4:
                c0 = 1.0

        # 6. 计算 SOH
        soh = caps_clean / c0

        # 7. 最终平滑与截断
        soh = self._smooth_soh(soh, window=31)  # 使用更强的平滑
        # MIT 允许起步稍微超过1.0 (出厂实际容量可能>1.1)，但限制上限
        soh = np.clip(soh, 0.0, 1.05 if is_mit else 1.0)

        # 打印调试信息
        print(f"    [Diagnose] {name}: C0={c0:.3f} | Start={soh[0]:.3f} | End={soh[-1]:.3f}")

        return soh, c0

    def _smooth_soh(self, soh, window=15):
        """保留原SOH平滑逻辑，作为_auto_fix_capacity的子步骤"""
        try:
            if len(soh) < window:
                return soh

            # 1. 中值滤波去噪
            soh_med = medfilt(soh, kernel_size=5)

            # 2. Savitzky-Golay 平滑
            win_len = min(window, len(soh))
            if win_len % 2 == 0:
                win_len -= 1

            if win_len > 3:
                soh_smooth = savgol_filter(soh_med, window_length=win_len, polyorder=2)
            else:
                soh_smooth = soh_med

            # 3. 边界约束
            soh_smooth = np.clip(soh_smooth, 0.0, 1.2)

            return soh_smooth
        except:
            return soh

    def _detect_smart_window(self, v_list, q_list):
        """
        [智能定锚] 基于传入的前几圈 V/Q 数据，自动探测 IC 峰值位置，并锁定窗口。
        策略：计算宽范围 (2.0-4.3V) 下的 IC，找到主峰，然后左右各扩展 0.25V。
        """
        try:
            # 1. 使用一个涵盖所有电池类型的“超宽窗口”进行探测
            probe_range = (2.0, 4.35)
            peak_voltages = []

            for v, q in zip(v_list, q_list):
                # 调用现有的 _calc_ic，但在探测模式下不需要太精细
                # 注意：这里我们临时调用，不关心平滑参数，只求峰位置
                tv, tic = self._calc_ic(v, q, probe_range, dataset_type='Detect')

                if tic is not None and np.max(tic) > 0.1:  # 确保有明显的峰
                    peak_idx = np.argmax(tic)
                    peak_v = tv[peak_idx]
                    peak_voltages.append(peak_v)

            if not peak_voltages:
                print("    [Auto-Window] ⚠️ 峰值探测失败 (数据可能太杂)，回退到默认 3.0-4.1V")
                return 3.0, 4.1

            # 2. 计算平均峰值位置 (使用中位数抗干扰)
            avg_peak = np.median(peak_voltages)

            # 3. 锁定窗口: 峰值中心 +/- 0.25V (总宽 0.5V)
            # 这个宽度 (0.5V) 足够覆盖绝大多数 IC 峰的宽度和老化偏移
            v_min = max(2.0, avg_peak - 0.5)
            v_max = min(4.35, avg_peak + 0.5)

            # 4. 对齐到 网格 (可选，为了美观)
            v_min = round(v_min, 2)
            v_max = round(v_max, 2)

            print(f"    [Auto-Window] 🎯 锁定锚点 @ {avg_peak:.3f}V -> 窗口: {v_min:.2f}V ~ {v_max:.2f}V")
            return v_min, v_max

        except Exception as e:
            print(f"    [Auto-Window] 探测出错: {e}，使用默认值。")
            return 3.0, 4.1
    # =========================================================
    # 核心修改：统一的科学 IC 计算方法 (替代原有的分箱法)
    # =========================================================

    def _calc_ic(self, v, q, v_range, dataset_type='NCM'):
        """
        [统一标准版] 计算 IC 曲线 (dQ/dV)
        策略：统一使用 Pchip 插值重采样，但根据数据噪声水平自适应调整平滑强度。
        这符合 Nature Comm 等顶刊的标准处理流程：Interpolation -> Smoothing -> Differentiation
        """
        try:
            # 1. 基础清洗 (去重、排序、去空)
            valid_mask = np.isfinite(v) & np.isfinite(q)
            v = v[valid_mask]
            q = q[valid_mask]

            if len(v) < 10: return None, None

            # 按电压排序
            sorted_indices = np.argsort(v)
            v = v[sorted_indices]
            q = q[sorted_indices]
            
            # 去除电压重复值 (保留唯一的电压点)
            v, unique_idx = np.unique(v, return_index=True)
            q = q[unique_idx]

            # 2. 确定自适应平滑参数 (关键创新点：Adaptive Smoothing)
            # 审稿人友好型设计：方法统一，参数适配
            is_noisy_or_lfp = any(k in dataset_type.lower() for k in ['mit', 'oxford', 'lfp', 'gotion'])
            
            if is_noisy_or_lfp:
                # 针对 LFP/Oxford/MIT：噪声大或电压平台平坦，需要强平滑
                # 增大窗口滤除高频噪声
                savgol_win = 51   
                savgol_poly = 2   # 降低多项式阶数，防止过拟合噪声
                gauss_sigma = 0.5 # 强高斯模糊，提取主要波峰
                
                # LFP 电压范围通常较窄 (2.0-3.6)，需要裁切得更紧凑
                v_min, v_max = v_range
            else:
                # 针对 NCM/NCA (Dataset#1, #3)：曲线光滑，保留细节
                savgol_win = 31
                savgol_poly = 3
                gauss_sigma = 1.0
                v_min, v_max = v_range

            # 3. 范围截取
            mask = (v >= v_min) & (v <= v_max)
            if mask.sum() < 10: return None, None
            
            v_valid = v[mask]
            q_valid = q[mask]

            # 4. 统一网格化插值 (Gridding)
            # 无论什么电池，都统一插值到 200 个点，保证物理特征对齐
            target_v = np.linspace(v_min, v_max, 200)
            
            # 使用 Pchip 插值 (单调性保持插值)，比样条插值更适合电池容量曲线，不会产生假的震荡
            f = interpolate.PchipInterpolator(v_valid, q_valid, extrapolate=False)
            target_q = f(target_v)
            
            # 填充 NaN (插值范围外)
            target_q = np.nan_to_num(target_q, nan=0.0)

            # 5. 第一级平滑：容量曲线 (Q) 平滑
            # 必须保证窗口长度小于数据长度，且为奇数
            real_win = min(savgol_win, len(target_q))
            if real_win % 2 == 0: real_win -= 1
            
            if real_win > 3:
                target_q = savgol_filter(target_q, window_length=real_win, polyorder=savgol_poly)

            # 6. 微分计算 IC = dQ / dV
            dv = target_v[1] - target_v[0] # 固定步长
            ic = np.gradient(target_q) / dv

            # 7. 第二级平滑：IC 曲线平滑 (滤除微分带来的噪声放大)
            ic = gaussian_filter1d(ic, sigma=gauss_sigma)

            # 8. 物理约束：IC 值不应小于 0 (放电/充电方向归一化后)
            # ic = np.clip(ic, 0, None) # 可选：如果数据非常脏，可以加上这个

            return target_v, ic

        except Exception as e:
            # print(f"IC计算错误: {e}") # 调试时可打开
            return None, None

    # =========================================================
    # 缓存系统（保留原逻辑）
    # =========================================================

    def _get_cache_path(self, file_path):
        base_name = os.path.basename(file_path)
        path_hash = hashlib.md5(file_path.encode()).hexdigest()[:8]
        cache_name = f"{base_name}_{path_hash}.pkl"

        cache_dir = os.path.join(self.root_dir, "cache")
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)

        return os.path.join(cache_dir, cache_name)

    def load_with_cache(self, load_func, file_path):
        cache_path = self._get_cache_path(file_path)

        # 读取缓存
        if os.path.exists(cache_path):
            print(f"  [Cache] 命中缓存: {os.path.basename(cache_path)}")
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"    -> 缓存读取失败 (将重新计算): {e}")

        # 执行加载逻辑
        result = load_func(file_path)

        # 写入缓存
        if result is not None:
            try:
                with open(cache_path, 'wb') as f:
                    pickle.dump(result, f)
                print(f"    -> 结果已缓存")
            except Exception as e:
                print(f"    -> 缓存写入失败: {e}")

        return result

    # =========================================================
    # 数据集加载器（整合自动容量修正 + MIT 定制化 + 修复版）
    # =========================================================
    def load_calce(self, dir_path):
        folder_name = os.path.basename(dir_path)
        # 1. 按文件名排序
        xlsx_files = sorted(glob.glob(os.path.join(dir_path, '*.xlsx')))
        if not xlsx_files: return None

        full_dfs = []

        print(f"  [CALCE] 解析文件夹: {folder_name}")
        for p in xlsx_files:
            try:
                xls = pd.ExcelFile(p)
                target_sheet = None

                # 1. 优先寻找 Channel 表
                for sheet_name in xls.sheet_names:
                    if 'Channel' in sheet_name:
                        target_sheet = sheet_name
                        break

                # 兜底：如果找不到 Channel 表，尝试第一张表
                if target_sheet is None:
                    target_sheet = xls.sheet_names[0]

                # === 核心修复：智能寻找表头行 (Header Search) ===
                # 读取前 50 行（不带表头），寻找真正的列名行
                # Arbin 数据通常以 "Data_Point" 开头
                preview_df = pd.read_excel(xls, sheet_name=target_sheet, header=None, nrows=50)

                header_row_idx = -1

                for i, row in preview_df.iterrows():
                    row_str = " ".join([str(x) for x in row.values])

                    # 判定标准：包含 "Data_Point" 或者同时包含 "Voltage" 和 "Current"
                    if 'Data_Point' in row_str or ('Voltage' in row_str and 'Current' in row_str):
                        header_row_idx = i
                        # print(f"    [Debug] 在第 {i} 行找到表头: {row_str[:50]}...")
                        break

                if header_row_idx == -1:
                    print(f"    [Err] {os.path.basename(p)}: 未找到有效表头(Data_Point/Voltage)，跳过。")
                    continue

                # === 使用找到的行号重新读取 ===
                df = pd.read_excel(xls, sheet_name=target_sheet, header=header_row_idx)

                # === 鲁棒的列名映射 ===
                col_map = {}
                for c in df.columns:
                    c_str = str(c).strip()

                    # 匹配 Data_Point (有时候用作索引)
                    if 'Data_Point' in c_str: col_map[c] = 'Data_Point'

                    # 匹配 Cycle
                    if 'Cycle' in c_str: col_map[c] = 'Cycle_Index'

                    # 匹配 Voltage (带单位 V)
                    if 'Voltage' in c_str: col_map[c] = 'Voltage'

                    # 匹配 Current (带单位 A)
                    if 'Current' in c_str: col_map[c] = 'Current'

                    # 匹配 Time
                    # 优先 Test_Time, 其次 Date_Time, 再次 Time
                    if 'Time' in c_str:
                        if 'Test' in c_str:
                            col_map[c] = 'Time'
                        elif 'Time' not in col_map.values():  # 还没找到才用别的
                            col_map[c] = 'Time'

                df = df.rename(columns=col_map)

                # === 检查必要列 ===
                # 如果没有 Cycle_Index，尝试用 Step_Index 甚至 Data_Point 暂时顶替（防止报错）
                if 'Cycle_Index' not in df.columns and 'Step_Index' in df.columns:
                    df['Cycle_Index'] = df['Step_Index']  # 降级处理

                required_cols = ['Voltage', 'Current', 'Time']  # Cycle_Index 单独检查

                if all(col in df.columns for col in required_cols):
# 确保有 Cycle_Index，如果没有，初始化为 1 (稍后可能需要基于电压跳变计算)
                    if 'Cycle_Index' not in df.columns:
                        # print(f"    [Warn] {os.path.basename(p)} 缺失 Cycle_Index，尝试保留数据。")
                        # 如果真的没有循环索引，这个文件可能无法用于 SOH 计算，但为了不报错，先跳过
                        print(f"    [Warn] {os.path.basename(p)} 严重缺失 Cycle_Index，跳过。")
                        continue

                    full_dfs.append(df[['Cycle_Index', 'Voltage', 'Current', 'Time']].dropna())
                else:
                    print(f"    [Warn] {os.path.basename(p)} 映射后仍缺列。当前列: {df.columns.tolist()}")
                    continue

            except Exception as e:
                print(f"    [Err] 读取 {os.path.basename(p)} 失败: {e}")

        if not full_dfs: return None
        full_df = pd.concat(full_dfs)

        # === 数据清洗与提取逻辑 (保持不变) ===
        caps, v_curves, ic_curves = [], [], []

        # 确保 Cycle_Index 是数字
        full_df['Cycle_Index'] = pd.to_numeric(full_df['Cycle_Index'], errors='coerce')
        full_df = full_df.dropna(subset=['Cycle_Index'])

        cycles = sorted(full_df['Cycle_Index'].unique())
        print(f"    -> 发现 {len(cycles)} 个循环...", end="")

        valid_count = 0
        for c in cycles:
            df_c = full_df[full_df['Cycle_Index'] == c]
            if len(df_c) < 100: continue

            # CALCE 放电电流通常 < 0
            d_mask = df_c['Current'] < -0.001
            if d_mask.sum() > 50:
                time_values = df_c.loc[d_mask, 'Time']
                try:
                    t_sec = pd.to_numeric(time_values, errors='coerce').values
                except:
                    t_sec = np.arange(len(time_values))

                t_sec = np.nan_to_num(t_sec, nan=0.0)
                dt = np.diff(t_sec, prepend=t_sec[0] if len(t_sec) > 0 else 0)
                dt = np.where(dt > 1000, 1.0, dt)

                # 容量积分
                cap = np.sum(np.abs(df_c.loc[d_mask, 'Current'].values * dt)) / 3600.0

                if cap > 0.05:
                    caps.append(cap)

                    # 充电曲线提取 IC
                    c_mask = df_c['Current'] > 0.001
                    if c_mask.sum() > 50:
                        c_v = df_c.loc[c_mask, 'Voltage'].values
                        c_t = df_c.loc[c_mask, 'Time']
                        try:
                            ct_sec = pd.to_numeric(c_t, errors='coerce').values
                        except:
                            ct_sec = np.arange(len(c_t))

                        ct_sec = np.nan_to_num(ct_sec, nan=0.0)
                        dt_c = np.diff(ct_sec, prepend=ct_sec[0] if len(ct_sec) > 0 else 0)
                        c_q = np.cumsum(df_c.loc[c_mask, 'Current'].values * dt_c) / 3600.0

                        tv, tic = self._calc_ic(c_v, c_q, (2.8, 4.2))
                        if tv is not None:
                            v_curves.append(tv)
                            ic_curves.append(tic)
                            valid_count += 1
                        else:
                            v_curves.append(np.zeros(200))
                            ic_curves.append(np.zeros(200))

        if not caps:
            print("\n    -> [Err] 数据为空! 请检查是否所有文件都被过滤。")
            return None

        print(f"\n    -> 提取成功: {len(caps)} 条有效数据")

        soh, nom_cap = self._auto_fix_capacity(caps, folder_name)

        vis_cycles = []
        for i in range(len(v_curves)):
            if i < len(soh):
                vis_cycles.append(i)
            else:
                vis_cycles.append(len(soh) - 1)

        return {
            'name': f"CALCE_{folder_name}",
            'soh': soh,
            'nominal_capacity': nom_cap,
            'vis_v': v_curves,
            'vis_ic': ic_curves,
            'cycles': np.arange(len(soh)),
            'vis_cycles': vis_cycles
        }

    def load_nasa(self, path):
        fname = os.path.basename(path)
        print(f"  [NASA] 解析: {fname}", end=" ")
        try:
            data = scipy.io.loadmat(path)
            name = next(k for k in data.keys() if not k.startswith('__'))
            struct = data[name][0][0][0][0]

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

            caps, v_curves, ic_curves = [], [], []
            v_conf = self._get_voltage_range("nasa")

            print("...", end="", flush=True)

            for i in range(len(cycles) - 1):
                if cycles[i]['type'] == 'charge' and cycles[i + 1]['type'] == 'discharge':
                    cap = get_field(cycles[i + 1]['idx'], ['Capacity'])
                    if cap is None:
                        continue

                    v = get_field(cycles[i]['idx'], ['Voltage_measured', 'Voltage'])
                    c = get_field(cycles[i]['idx'], ['Current_measured', 'Current'])
                    t = get_field(cycles[i]['idx'], ['Time_measured', 'Time'])
                    if v is None:
                        continue

                    q = np.cumsum(c * np.diff(t, prepend=t[0])) / 3600.0
                    tv, tic = self._calc_ic(v, q, v_conf)

                    if tv is not None:
                        v_curves.append(tv)
                        ic_curves.append(tic)
                        caps.append(cap[0])

            print(f" -> OK (提取 {len(caps)} 圈)")
            if not caps:
                return None

            # [新增] 丢弃前 2 圈 (物理热身圈)
            if len(caps) > 5:
                caps = caps[2:]
                v_curves = v_curves[2:]
                ic_curves = ic_curves[2:]
                print(f"    -> 丢弃前2圈热身数据，剩余 {len(caps)} 圈")

            soh, nom_cap = self._auto_fix_capacity(caps, f"NASA_{fname}")
            min_len = min(len(soh), len(v_curves))

            # === [修复] 补上 vis_cycles 防止 KeyError ===
            return {
                'name': f'NASA ({fname})',
                'soh': soh[:min_len],
                'nominal_capacity': nom_cap,
                'vis_v': v_curves[:min_len],
                'vis_ic': ic_curves[:min_len],
                'cycles': np.arange(min_len),
                'vis_cycles': np.arange(min_len)
            }
        except Exception as e:
            print(f" Err: {e}")
            return None

    def load_mit(self, path):
        """MIT数据集加载器：定制化过滤未达标电池 + 强制1.1Ah基准"""
        fname = os.path.basename(path)
        print(f"  [MIT] 解析: {fname}", end=" ")

        if '2017' not in fname:
            return None
        try:
            batch_results = []
            # 移除全局的硬编码电压窗口
            # v_conf = self._get_voltage_range("mit")

            with h5py.File(path, 'r') as f:
                batch = f['batch']
                cycle_refs = batch['cycles'][:]
                summary_refs = batch['summary'][:]
                num_cells = len(cycle_refs)
                valid_cell_count = 0

                for i in range(num_cells):
                    print(f".", end="", flush=True)
                    try:
                        s_ref = summary_refs[i][0]
                        summary_data = f[s_ref]
                        caps = summary_data['QDischarge'][:].flatten()
                        full_cycles = summary_data['cycle'][:].flatten()
                    except:
                        continue

                    if len(caps) < 100:
                        continue
                    if np.mean(caps[-10:]) > 0.95:
                        continue  # 过滤未老化

                    try:
                        c_ref = cycle_refs[i][0]
                        cell_struct = f[c_ref]
                        n_cycles = cell_struct['I'].shape[0]
                    except:
                        continue

                    v_curves, ic_curves, sel_cycles = [], [], []
                    
                    # === [修改开始] 智能定锚 ===
                    # MIT 数据结构复杂，我们先试读第 2, 3, 4 圈 (第1圈通常不稳定)
                    probe_v = []
                    probe_q = []
                    
                    try:
                        # 尝试读取前几圈
                        for probe_idx in range(1, min(5, n_cycles)):
                            v_ref = cell_struct['V'][probe_idx, 0]
                            i_ref = cell_struct['I'][probe_idx, 0]
                            t_ref = cell_struct['t'][probe_idx, 0]
                            
                            v = f[v_ref][:].flatten()
                            curr = f[i_ref][:].flatten()
                            t = f[t_ref][:].flatten()
                            
                            # 简单的充电提取逻辑 (同主循环)
                            c_mask = curr > 0.1
                            if c_mask.sum() > 50:
                                c_v = v[c_mask]
                                dt_c = np.diff(t[c_mask], prepend=t[c_mask][0]) / 60.0
                                c_q = np.cumsum(curr[c_mask] * dt_c) / 60.0
                                probe_v.append(c_v)
                                probe_q.append(c_q)
                    except: 
                        pass
                    
                    if probe_v:
                        v_conf = self._detect_smart_window(probe_v, probe_q)
                    else:
                        v_conf = (2.0, 3.6) # MIT LFP 默认兜底
                    # === [修改结束] ===

                    step = max(1, n_cycles // 10)
                    for c_idx in range(1, n_cycles, step):
                        try:
                            v_ref = cell_struct['V'][c_idx, 0]
                            i_ref = cell_struct['I'][c_idx, 0]
                            t_ref = cell_struct['t'][c_idx, 0]
                            v = f[v_ref][:].flatten()
                            curr = f[i_ref][:].flatten()
                            t = f[t_ref][:].flatten()
                            if len(v) < 100:
                                continue

                            c_mask = curr > 0.1
                            if c_mask.sum() > 50:
                                c_v = v[c_mask]
                                dt_c = np.diff(t[c_mask], prepend=t[c_mask][0]) / 60.0
                                c_q = np.cumsum(curr[c_mask] * dt_c) / 60.0
                                # === [修改] 替换 _calc_ic_binning 为 _calc_ic ===
                                gv, gic = self._calc_ic(c_v, c_q, v_conf, dataset_type='MIT')
                                # ================================================
                                if gv is not None:
                                    v_curves.append(gv)
                                    ic_curves.append(gic)
                                    sel_cycles.append(c_idx)
                        except:
                            continue

                    soh, nom_cap = self._auto_fix_capacity(caps, f"MIT_Cell_{i}")
                    if len(caps) > 0:
                        batch_results.append({
                            'name': f'MIT Cell {i + 1}',
                            'nominal_capacity': nom_cap,
                            'cycles': full_cycles[:len(soh)],
                            'soh': soh,
                            'vis_cycles': sel_cycles,
                            'vis_v': v_curves,
                            'vis_ic': ic_curves
                        })
                        valid_cell_count += 1
            print(f" OK ({valid_cell_count} cells)")
            return batch_results if batch_results else None
        except Exception as e:
            print(f"-> 失败: {e}")
            return None

    def load_oxford(self, path):
        print(f"  [Oxford] 解析: {os.path.basename(path)}", end=" ")
        try:
            mat = scipy.io.loadmat(path, simplify_cells=True)
            batch_results = []
            for cell_num in range(1, 9):
                cell_key = f'Cell{cell_num}'
                if cell_key not in mat:
                    continue
                cdata = mat[cell_key]
                cyc_keys = [k for k in cdata.keys() if k.startswith('cyc')]
                if not cyc_keys:
                    continue

                caps, v_curves, ic_curves, sel_cycles = [], [], [], []
                
                # === [修改开始] 智能定锚逻辑 ===
                # 预读取前3个循环的数据用于探测
                probe_v = []
                probe_q = []
                for k in cyc_keys[:3]:  # 只看前3个key
                    try:
                        cyc = cdata[k]
                        if 'C1ch' not in cyc:
                            continue
                        q = np.array(cyc['C1ch']['q']).flatten()
                        v = np.array(cyc['C1ch']['v']).flatten()
                        if np.mean(q) > 10:
                            q /= 1000.0  # 单位修正
                        probe_v.append(v)
                        probe_q.append(q)
                    except:
                        pass
                
                # 计算该Cell的专属窗口
                if probe_v:
                    v_conf = self._detect_smart_window(probe_v, probe_q)
                else:
                    v_conf = (2.7, 4.2)  # 兜底
                # === [修改结束] ===

                print(f"Cell{cell_num}...", end="", flush=True)
                for i, k in enumerate(cyc_keys):
                    try:
                        cyc = cdata[k]
                        if 'C1ch' not in cyc:
                            continue
                        q = np.array(cyc['C1ch']['q']).flatten()
                        v = np.array(cyc['C1ch']['v']).flatten()
                        if np.mean(q) > 10:
                            q /= 1000.0
                        cap = q[-1] if len(q) > 0 else 0
                        caps.append(cap)

                        # === [修改] 替换 _calc_ic_binning 为 _calc_ic ===
                        gv, gic = self._calc_ic(v, q, v_conf, dataset_type='Oxford')
                        # ================================================
                        if gv is not None:
                            v_curves.append(gv)
                            ic_curves.append(gic)
                            sel_cycles.append(i)
                    except:
                        continue

                soh, nom_cap = self._auto_fix_capacity(caps, f"Oxford_{cell_key}")
                if caps:
                    batch_results.append({
                        'name': f'Oxford {cell_key}',
                        'nominal_capacity': nom_cap,
                        'cycles': np.arange(len(soh)),
                        'soh': soh,
                        'vis_cycles': sel_cycles,
                        'vis_v': v_curves,
                        'vis_ic': ic_curves
                    })
            print(f" -> OK ({len(batch_results)} cells)")
            return batch_results if batch_results else None
        except Exception as e:
            print(f" -> Err: {e}")
            return None

    def load_excel(self, path):
        print(f"  [Excel] 解析: {os.path.basename(path)}", end=" ")
        try:
            df = pd.read_excel(path, header=1).fillna(0)
            v_cols = [c for c in df.columns if 'V' in str(c) and 'Cycle' not in str(c)]
            if not v_cols:
                return None

            v_vals, valid_cols = [], []
            for c in v_cols:
                try:
                    val = float(re.findall(r"[-+]?\d*\.\d+|\d+", str(c))[0])
                    v_vals.append(val)
                    valid_cols.append(c)
                except:
                    continue

            idx = np.argsort(v_vals)
            v_vals = np.array(v_vals)[idx]
            valid_cols = [valid_cols[i] for i in idx]
            cap_matrix = df[valid_cols].values
            caps = np.max(cap_matrix, axis=1)

            soh, nom_cap = self._auto_fix_capacity(caps, os.path.basename(path))
            
            # === [修改开始] 智能定锚逻辑 ===
            # 1. 准备前 3 圈有效数据用于探测
            probe_v_list = []
            probe_q_list = []
            
            # 简单筛选: 找 SOH 较高且数据完整的前几圈
            valid_indices = [i for i in range(min(50, len(soh))) if soh[i] > 0.9]
            for idx in valid_indices[:3]: # 只取前3个
                q = cap_matrix[idx]
                if nom_cap > 20 and np.max(q) > 100: 
                    q /= 1000.0 # 单位修正
                probe_v_list.append(v_vals) # Excel 的 V 通常是固定的列
                probe_q_list.append(q)
            
            # 2. 计算并锁定窗口
            if probe_v_list:
                v_conf = self._detect_smart_window(probe_v_list, probe_q_list)
            else:
                # 兜底：如果没有有效数据，退回原来的硬编码逻辑
                v_conf = self._get_voltage_range(os.path.basename(path))
            # === [修改结束] ===

            v_curves, ic_curves, sel_cycles = [], [], []

            print("...", end="", flush=True)
            for i in range(len(soh)):
                if soh[i] < 0.1:
                    continue
                q = cap_matrix[i]
                if nom_cap > 20 and np.max(q) > 100:
                    q /= 1000.0
                tv, tic = self._calc_ic(v_vals, q, v_conf)
                if tv is not None:
                    v_curves.append(tv)
                    ic_curves.append(tic)
                    sel_cycles.append(i)

            print(" -> OK")
            return {
                'name': os.path.basename(path),
                'nominal_capacity': nom_cap,
                'cycles': np.arange(len(soh)),
                'soh': soh,
                'vis_cycles': sel_cycles,
                'vis_v': v_curves,
                'vis_ic': ic_curves
            }
        except Exception as e:
            print(f" -> Err: {e}")
            return None

    # =========================================================
    # 扫描与绘图（整合新版对比图 + MIT 定制化展示 + 修复版）
    # =========================================================
    def scan_and_plot(self):
        print(f"[-] 开始全量数据集扫描: {self.root_dir} ...")
        results = []
        for root, dirs, files in os.walk(self.root_dir):
            for d in dirs:
                if 'calce' in d.lower() or 'cx' in d.lower():
                    res = self.load_with_cache(self.load_calce, os.path.join(root, d))
                    if res:
                        results.append(res)

        all_files = glob.glob(os.path.join(self.root_dir, "**/*.*"), recursive=True)
        processed_files = set()

        for p in all_files:
            if p in processed_files:
                continue
            fname = os.path.basename(p).lower()
            res = None
            if fname.endswith('.mat'):
                if 'mit' in fname or ('2017' in fname and 'batch' in fname):
                    res = self.load_with_cache(self.load_mit, p)
                elif 'oxford' in fname:
                    res = self.load_with_cache(self.load_oxford, p)
                elif 'nasa' in fname or 'b00' in fname:
                    res = self.load_with_cache(self.load_nasa, p)
            elif fname.endswith('.xlsx'):
                if 'calce' not in p.lower() and 'cx' not in p.lower() and 'dataset' in fname:
                    res = self.load_with_cache(self.load_excel, p)

            if res:
                if isinstance(res, list):
                    results.extend(res)
                else:
                    results.append(res)
                processed_files.add(p)

        if not results:
            print("[!] 未找到有效数据集")
            return

        self.all_soh_data = results
        self.plot_all(results)

    def plot_all(self, results):
        n = len(results)
        print(f"\n[-] 正在绘制 {n} 个数据集的图表...")
        # 1. SOH对比总图（包含MIT定制化标注）
        plt.figure(figsize=(12, 8))
        for res in results:
            plt.plot(res['cycles'], res['soh'], linewidth=2, label=res['name'])
        if any('MIT' in r['name'] for r in results):
            plt.axhline(0.8, color='r', linestyle='--', label='MIT EOL (0.88Ah)')
        plt.title("All Datasets SOH Decay Comparison", fontsize=16)
        plt.xlabel("Cycle Number", fontsize=14)
        plt.ylabel("SOH (Normalized)", fontsize=14)
        plt.ylim(0.0, 1.1)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(loc='best')
        plt.savefig("check_data_SOH_compare.png", dpi=300, bbox_inches='tight')
        print("SOH 对比图已保存: check_data_SOH_compare.png")

        # 2. 详细图（IC + SOH）
        fig = plt.figure(figsize=(16, 5 * n))
        for i, res in enumerate(results):
            # 左图: SOH
            ax1 = fig.add_subplot(n, 2, i * 2 + 1)
            ax1.plot(res['cycles'], res['soh'], color='#1f77b4', lw=2)
            ax1.set_title(
                f"{res['name']} - SOH 衰退 (C0={res.get('nominal_capacity', 0):.2f}Ah)",
                fontsize=12, fontweight='bold'
            )
            ax1.set_ylabel('SOH')
            ax1.grid(True, linestyle='--', alpha=0.5)
            ax1.set_ylim(-0.05, 1.2)
            if 'MIT' in res['name']:
                ax1.axhline(0.8, color='r', linestyle='--', label='EOL')
                ax1.legend()

            # 右图: IC曲线
            ax2 = fig.add_subplot(n, 2, i * 2 + 2)
            if res.get('vis_ic') and len(res['vis_ic']) > 0:
                cmap = cm.get_cmap('jet')
                # 修复: 确保 vis_cycles 存在
                vis_cycles = res.get('vis_cycles', np.arange(len(res['vis_v'])))
                norm = plt.Normalize(0, max(vis_cycles) if len(vis_cycles) > 0 else 100)
                for cyc, v, ic in zip(vis_cycles, res['vis_v'], res['vis_ic']):
                    c = cmap(norm(cyc))
                    ax2.plot(v, ic, color=c, alpha=0.6, lw=1)
                ax2.set_title(f"IC 曲线演变 (dQ/dV)", fontsize=12)
                ax2.set_xlabel('Voltage (V)')
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                plt.colorbar(sm, ax=ax2, label='Cycles')
            else:
                ax2.text(0.5, 0.5, "No IC Data", ha='center', va='center', transform=ax2.transAxes)

        plt.tight_layout()
        plt.savefig("check_all_datasets_v2.png", dpi=150, bbox_inches='tight')
        print("详细图已保存: check_all_datasets_v2.png")
        plt.show()


if __name__ == "__main__":
    inspector = RobustDataInspector()
    inspector.scan_and_plot()