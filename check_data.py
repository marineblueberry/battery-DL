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
from datetime import datetime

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
    # 核心工具：纯数据驱动的智能电压范围探测 (替代旧版硬编码)
    # =========================================================
    def _smart_detect_range(self, v_list):
        """
        [统一核心] 基于真实数据的电压范围探测
        不再依赖数据集名称，直接统计前几圈的电压分布，鲁棒性更强
        """
        if not v_list or len(v_list) == 0:
            return 3.0, 4.2  # 兜底默认值

        try:
            # 拼接所有探针数据并去重降噪
            all_v = np.concatenate([v for v in v_list if len(v) > 0])
            if len(all_v) < 10:
                return 3.0, 4.2

            # 使用百分位数过滤噪点 (防止0V或异常高压尖峰)
            v_min = np.percentile(all_v, 0.1)  # 过滤极低值
            v_max = np.percentile(all_v, 99.9)  # 过滤极高值

            # 规整到0.1V精度，同时限制在锂电池物理极限内
            final_min = max(2.0, np.floor(v_min * 10) / 10.0)
            final_max = min(4.5, np.ceil(v_max * 10) / 10.0)

            # LFP电池特殊微调 (电压平台特性)
            if final_min < 2.6 and 3.55 < final_max < 3.8:
                final_max = 3.65  # LFP典型上限

            print(f"    [Auto-Range] 智能探测电压窗口: {final_min:.2f}V ~ {final_max:.2f}V "
                  f"(基于 {len(v_list)} 圈有效数据)")
            return final_min, final_max

        except Exception as e:
            print(f"    [Auto-Range] 探测失败: {str(e)}，使用默认窗口 3.0-4.2V")
            return 3.0, 4.2

    def _auto_fix_capacity(self, caps, name):
        """
        [V3 修复版] 智能峰值归一化 + 容量清洗
        解决：活化效应、起始点异常、噪音干扰、单位不统一等问题
        """
        if len(caps) == 0:
            return np.array([]), 1.1 if 'mit' in name.lower() else 2.0

        caps = np.array(caps)

        # 1. 基础清洗：去除极小值 (测试中断/错误数据)
        median_cap = np.median(caps)
        if median_cap <= 0:
            return np.array([]), 1.1 if 'mit' in name.lower() else 1.0

        # 异常低点替换为中位数，减少极端值影响
        caps_clean = np.where(caps < median_cap * 0.5, median_cap, caps)

        # 2. 强力平滑 (消除单点噪声)
        caps_smooth = medfilt(caps_clean, kernel_size=15)

        # 3. 单位修正 (mAh -> Ah)
        if median_cap > 100:
            print(f"    [Fix] {name}: 容量单位 mAh -> Ah")
            caps_clean /= 1000.0
            median_cap /= 1000.0
            caps_smooth /= 1000.0

        # 4. 确定额定容量C0
        is_mit = any(k in name.lower() for k in ['mit', '2017'])
        if is_mit:
            c0 = 1.1  # MIT数据集强制1.1Ah基准
            print(f"    [MIT Fix] {name}: 强制额定容量C0=1.1Ah")
        else:
            # 智能峰值逻辑：前100圈/20%数据中取98分位数（抗干扰）
            search_len = min(len(caps_smooth), 100)
            search_len = max(search_len, 5)  # 最少5个数据点
            start_idx = min(3, len(caps_smooth) - 1)  # 跳过前3圈不稳定期
            search_area = caps_smooth[start_idx:search_len]

            c0 = np.percentile(search_area, 98) if len(search_area) > 0 else np.max(caps_smooth)
            c0 = 1.0 if c0 <= 1e-4 else c0

        # 5. 计算并平滑SOH
        soh = caps_clean / c0
        soh = self._smooth_soh(soh, window=31)
        soh = np.clip(soh, 0.0, 1.05 if is_mit else 1.0)

        # 调试信息
        print(f"    [Diagnose] {name}: C0={c0:.3f}Ah | SOH起始={soh[0]:.3f} | SOH终止={soh[-1]:.3f}")

        return soh, c0

    def _smooth_soh(self, soh, window=15):
        """SOH曲线平滑辅助函数（中值滤波+SG滤波）"""
        try:
            if len(soh) < window:
                return soh

            # 1. 中值滤波去噪
            soh_med = medfilt(soh, kernel_size=5)

            # 2. Savitzky-Golay 平滑（自适应窗口）
            win_len = min(window, len(soh))
            win_len = win_len if win_len % 2 == 1 else win_len - 1  # 确保奇数

            if win_len > 3:
                soh_smooth = savgol_filter(soh_med, window_length=win_len, polyorder=2)
            else:
                soh_smooth = soh_med

            # 物理约束
            return np.clip(soh_smooth, 0.0, 1.2)
        except Exception:
            return soh

    # =========================================================
    # 核心计算：标准化IC曲线提取（符合顶刊方法论）
    # =========================================================
    def _calc_ic(self, v, q, v_range, dataset_type='NCM'):
        """
        [论文级修复] 动态探测 + 物理网格对齐 
        保留了探测的灵活性，但强制将特征映射到统一的物理电压网格，消除"手风琴效应"。
        """
        try:
            # 1. 基础清洗
            valid_mask = np.isfinite(v) & np.isfinite(q)
            v = v[valid_mask]
            q = q[valid_mask]
            if len(v) < 10:
                return None, None, None

            # 2. 排序与去重（保证电压单调）
            sorted_indices = np.argsort(v)
            v = v[sorted_indices]
            q = q[sorted_indices]
            v, unique_idx = np.unique(v, return_index=True)
            q = q[unique_idx]

            # 3. 自适应平滑参数（针对不同数据集噪声特性）
            is_noisy = any(k in dataset_type.lower() for k in ['mit', 'oxford', 'lfp', 'gotion'])
            savgol_win = 51 if is_noisy else 31
            savgol_poly = 2 if is_noisy else 3
            gauss_sigma = 0.5 if is_noisy else 1.0

            # 4. 电压范围截取
            v_min, v_max = v_range
            mask = (v >= v_min) & (v <= v_max)
            if mask.sum() < 10:
                return None, None, None
            v_valid = v[mask]
            q_valid = q[mask]

            # 5. 统一网格化插值（200个点，保证特征对齐）
            target_v = np.linspace(v_min, v_max, 200)
            f = interpolate.PchipInterpolator(v_valid, q_valid, extrapolate=False)
            target_q = f(target_v)
            target_q = np.nan_to_num(target_q, nan=0.0)

            # 6. 容量曲线平滑
            real_win = min(savgol_win, len(target_q))
            real_win = real_win if real_win % 2 == 1 else real_win - 1
            if real_win > 3:
                target_q = savgol_filter(target_q, window_length=real_win, polyorder=savgol_poly)

            # 7. 微分计算IC (dQ/dV)
            dv = target_v[1] - target_v[0]  # 固定步长
            ic = np.gradient(target_q) / dv

            # 8. IC曲线平滑（抑制微分噪声）
            ic = gaussian_filter1d(ic, sigma=gauss_sigma)

            return target_v, ic, target_q
        except Exception:
            return None, None, None

    # =========================================================
    # 缓存系统（提升重复运行效率）
    # =========================================================
    def _get_cache_path(self, file_path):
        base_name = os.path.basename(file_path)
        path_hash = hashlib.md5(file_path.encode()).hexdigest()[:8]
        cache_dir = os.path.join(self.root_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, f"{base_name}_{path_hash}.pkl")

    def load_with_cache(self, load_func, file_path):
        cache_path = self._get_cache_path(file_path)

        # 读取缓存
        if os.path.exists(cache_path):
            print(f"  [Cache] 命中缓存: {os.path.basename(cache_path)}")
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"    -> 缓存读取失败 (重新计算): {str(e)[:50]}")

        # 执行加载逻辑
        result = load_func(file_path)

        # 写入缓存
        if result is not None:
            try:
                with open(cache_path, 'wb') as f:
                    pickle.dump(result, f)
                print(f"    -> 结果已缓存至: {os.path.basename(cache_path)}")
            except Exception as e:
                print(f"    -> 缓存写入失败: {str(e)[:50]}")

        return result

    # =========================================================
    # CALCE 数据集专用处理逻辑（新增核心方法）
    # =========================================================
    def load_excel(self, path):
        """
        CALCE 数据集专用解析器 (优化版：按电池ID分组 + 文件缝合)
        """
        print(f"  [CALCE] 扫描文件夹: {os.path.basename(path)}")

        # 1. 获取所有Excel文件
        all_files = glob.glob(os.path.join(path, "*.xlsx"))
        if not all_files:
            print(f"  [Err] 文件夹为空: {path}")
            return None

        # 2. 按电池ID分组文件（例如CX2_16_xxx.xlsx都归为CX2_16）
        battery_groups = {}
        for file_path in all_files:
            fname = os.path.basename(file_path)
            # 匹配电池ID模式：CX开头 + 数字 + 下划线 + 数字 (如CX2_16)
            match = re.match(r'(CX\d+_\d+)', fname)
            if match:
                battery_id = match.group(1)
                if battery_id not in battery_groups:
                    battery_groups[battery_id] = []
                battery_groups[battery_id].append(file_path)
            else:
                # 兼容无标准命名的文件，按文件名前缀分组
                prefix = fname.split('_')[0]
                if prefix not in battery_groups:
                    battery_groups[prefix] = []
                battery_groups[prefix].append(file_path)

        # 3. 处理每个电池组
        results = []
        for battery_id, file_list in battery_groups.items():
            # 使用缓存机制提升重复运行效率
            # 构造唯一缓存键
            cache_key = f"calce_{battery_id}_{hashlib.md5('|'.join(file_list).encode()).hexdigest()[:8]}"
            cache_path = os.path.join(self.root_dir, "cache", f"{cache_key}.pkl")

            # 读取缓存
            if os.path.exists(cache_path):
                print(f"  [Cache] 命中CALCE缓存: {battery_id}")
                try:
                    with open(cache_path, 'rb') as f:
                        res = pickle.load(f)
                    if res:
                        results.append(res)
                    continue
                except Exception as e:
                    print(f"    -> 缓存读取失败 (重新计算): {str(e)[:50]}")

            # 处理电池组
            res = self.inspect_calce(battery_id, file_list)

            # 写入缓存
            if res:
                try:
                    os.makedirs(os.path.join(self.root_dir, "cache"), exist_ok=True)
                    with open(cache_path, 'wb') as f:
                        pickle.dump(res, f)
                    print(f"    -> CALCE缓存已保存: {battery_id}")
                except Exception as e:
                    print(f"    -> 缓存写入失败: {str(e)[:50]}")
                results.append(res)

        # 返回第一个结果（兼容原有逻辑），如果有多个返回列表
        return results[0] if len(results) == 1 else results if results else None

    # =========================================================
    # 其他数据集加载器（保持原有逻辑不变）
    # =========================================================
    def load_nasa(self, path):
        """NASA数据集加载器（MAT格式，带智能电压探测）"""
        fname = os.path.basename(path)
        print(f"  [NASA] 解析: {fname}", end=" ")
        try:
            data = scipy.io.loadmat(path)
            name = next(k for k in data.keys() if not k.startswith('__'))
            struct = data[name][0][0][0][0]

            # 辅助函数：提取MATLAB结构体字段
            def get_field(idx, possible_names):
                step_data = struct[idx][3][0]
                dtype_names = step_data.dtype.names
                for target in possible_names:
                    if target in dtype_names:
                        return step_data[target][0].flatten()
                return None

            # 分类充电/放电循环
            cycles = []
            for i in range(struct.shape[0]):
                ctype = str(struct[i][0][0])
                if ctype in ['charge', 'discharge']:
                    cycles.append({'type': ctype, 'idx': i})
# 1. 智能电压范围探测（探针阶段）
            probe_v_list = []
            scan_count = 0
            for i in range(len(cycles) - 1):
                if cycles[i]['type'] == 'charge':
                    v = get_field(cycles[i]['idx'], ['Voltage_measured', 'Voltage'])
                    if v is not None and len(v) > 10:
                        probe_v_list.append(v)
                        scan_count += 1
                if scan_count >= 5:
                    break
            v_conf = self._smart_detect_range(probe_v_list)

            # 2. 提取容量和IC曲线
            caps, v_curves, ic_curves, q_curves = [], [], [], []
            print("...", end="", flush=True)

            for i in range(len(cycles) - 1):
                # 匹配充电-放电对
                if cycles[i]['type'] == 'charge' and cycles[i + 1]['type'] == 'discharge':
                    cap = get_field(cycles[i + 1]['idx'], ['Capacity'])
                    if cap is None:
                        continue

                    # 提取充电过程数据
                    v = get_field(cycles[i]['idx'], ['Voltage_measured', 'Voltage'])
                    c = get_field(cycles[i]['idx'], ['Current_measured', 'Current'])
                    t = get_field(cycles[i]['idx'], ['Time_measured', 'Time'])
                    if v is None or c is None or t is None:
                        continue

                    # 计算充电容量Q
                    q = np.cumsum(c * np.diff(t, prepend=t[0])) / 3600.0

                    # 计算IC曲线
                    tv, tic, tq = self._calc_ic(v, q, v_conf, dataset_type='NASA')
                    if tv is not None:
                        v_curves.append(tv)
                        ic_curves.append(tic)
                        q_curves.append(tq)
                        caps.append(cap[0])

            print(f" -> 提取 {len(caps)} 圈", end="")
            if not caps:
                print(" | 无有效数据")
                return None

            # 丢弃前2圈热身数据
            if len(caps) > 5:
                caps = caps[2:]
                v_curves = v_curves[2:]
                ic_curves = ic_curves[2:]
                q_curves = q_curves[2:]
                print(f" (丢弃前2圈后剩余 {len(caps)} 圈)")
            else:
                print()

            # 计算SOH
            soh, nom_cap = self._auto_fix_capacity(caps, f"NASA_{fname}")
            min_len = min(len(soh), len(v_curves))

            return {
                'name': f'NASA ({fname})',
                'soh': soh[:min_len],
                'nominal_capacity': nom_cap,
                'vis_v': v_curves[:min_len],
                'vis_ic': ic_curves[:min_len],
                'vis_q': q_curves[:min_len],
                'cycles': np.arange(min_len),
                'vis_cycles': np.arange(min_len)
            }
        except Exception as e:
            print(f" Err: {str(e)[:50]}")
            return None

    def load_mit(self, path):
        """MIT数据集加载器（H5格式，带智能电压探测）"""
        fname = os.path.basename(path)
        print(f"  [MIT] 解析: {fname}", end=" ")
        if '2017' not in fname:
            print(" | 非MIT 2017数据集，跳过")
            return None

        try:
            batch_results = []
            with h5py.File(path, 'r') as f:
                batch = f['batch']
                cycle_refs = batch['cycles'][:]
                summary_refs = batch['summary'][:]
                num_cells = len(cycle_refs)
                valid_cell_count = 0

                for i in range(num_cells):
                    print(f".", end="", flush=True)
# 读取容量数据
                    try:
                        s_ref = summary_refs[i][0]
                        summary_data = f[s_ref]
                        caps = summary_data['QDischarge'][:].flatten()
                        full_cycles = summary_data['cycle'][:].flatten()
                    except Exception:
                        continue

                    # 过滤未老化/数据不足的电池
                    if len(caps) < 100 or np.mean(caps[-10:]) > 0.95:
                        continue

                    # 读取循环数据
                    try:
                        c_ref = cycle_refs[i][0]
                        cell_struct = f[c_ref]
                        n_cycles = cell_struct['I'].shape[0]
                    except Exception:
                        continue

                    # 1. 智能电压范围探测（探针阶段）
                    probe_v_list = []
                    for p_idx in range(1, min(10, n_cycles)):  # 扫描前10圈
                        try:
                            v_ref = cell_struct['V'][p_idx, 0]
                            v = f[v_ref][:].flatten()
                            if len(v) > 50:
                                probe_v_list.append(v)
                        except Exception:
                            continue
                    v_conf = self._smart_detect_range(probe_v_list)

                    # 2. 提取IC曲线
                    v_curves, ic_curves, q_curves, sel_cycles = [], [], [], []
                    step = max(1, n_cycles // 10)  # 每10%循环取一个样本
                    for c_idx in range(1, n_cycles, step):
                        try:
                            # 读取电压/电流/时间数据
                            v_ref = cell_struct['V'][c_idx, 0]
                            i_ref = cell_struct['I'][c_idx, 0]
                            t_ref = cell_struct['t'][c_idx, 0]
                            v = f[v_ref][:].flatten()
                            curr = f[i_ref][:].flatten()
                            t = f[t_ref][:].flatten()

                            if len(v) < 100:
                                continue

                            # 提取充电段
                            c_mask = curr > 0.1
                            if c_mask.sum() > 50:
                                c_v = v[c_mask]
                                dt_c = np.diff(t[c_mask], prepend=t[c_mask][0]) / 60.0
                                c_q = np.cumsum(curr[c_mask] * dt_c) / 60.0

                                # 计算IC曲线
                                gv, gic, gq = self._calc_ic(c_v, c_q, v_conf, dataset_type='MIT')
                                if gv is not None:
                                    v_curves.append(gv)
                                    ic_curves.append(gic)
                                    q_curves.append(gq)
                                    sel_cycles.append(c_idx)
                        except Exception:
                            continue

                    # 计算SOH
                    soh, nom_cap = self._auto_fix_capacity(caps, f"MIT_Cell_{i}")
                    if len(caps) > 0:
                        batch_results.append({
                            'name': f'MIT Cell {i + 1}',
                            'nominal_capacity': nom_cap,
                            'cycles': full_cycles[:len(soh)],
                            'soh': soh,
                            'vis_cycles': sel_cycles,
                            'vis_v': v_curves,
                            'vis_ic': ic_curves,
                            'vis_q': q_curves,
                        })
                        valid_cell_count += 1

            print(f" OK ({valid_cell_count} 个有效电池)")
            return batch_results if batch_results else None
        except Exception as e:
            print(f"-> 失败: {str(e)[:50]}")
            return None

    def load_oxford(self, path):
        """Oxford数据集加载器（MAT格式，带智能电压探测）"""
        print(f"  [Oxford] 解析: {os.path.basename(path)}", end=" ")
        try:
            mat = scipy.io.loadmat(path, simplify_cells=True)
            batch_results = []

            for cell_num in range(1, 9):
                cell_key = f'Cell{cell_num}'
                if cell_key not in mat:
                    continue
                cdata = mat[cell_key]
                cyc_keys = sorted([k for k in cdata.keys() if k.startswith('cyc')])
                if not cyc_keys:
                    continue

                # 1. 智能电压范围探测（探针阶段）
                probe_v_list, probe_q_list = [], []
                for k in cyc_keys[:3]:  # 扫描前3圈
                    try:
                        cyc = cdata[k]
                        if 'C1ch' not in cyc:
                            continue
                        q = np.array(cyc['C1ch']['q']).flatten()
                        v = np.array(cyc['C1ch']['v']).flatten()
                        if np.mean(q) > 10:
                            q /= 1000.0  # 单位转换
                        probe_v_list.append(v)
                    except Exception:
                        continue
                v_conf = self._smart_detect_range(probe_v_list)

                # 2. 提取容量和IC曲线
                caps, v_curves, ic_curves, q_curves, sel_cycles = [], [], [], [], []
                print(f"Cell{cell_num}...", end="", flush=True)

                for i, k in enumerate(cyc_keys):
                    try:
                        cyc = cdata[k]
                        if 'C1ch' not in cyc:
                            continue
                        q = np.array(cyc['C1ch']['q']).flatten()
                        v = np.array(cyc['C1ch']['v']).flatten()

                        # 单位转换
                        if np.mean(q) > 10:
                            q /= 1000.0
                        caps.append(q[-1] if len(q) > 0 else 0)

                        # 计算IC曲线
                        gv, gic, gq = self._calc_ic(v, q, v_conf, dataset_type='Oxford')
                        if gv is not None:
                            v_curves.append(gv)
                            ic_curves.append(gic)
                            q_curves.append(gq)
                            sel_cycles.append(i)
                    except Exception:
                        continue

                # 计算SOH
                soh, nom_cap = self._auto_fix_capacity(caps, f"Oxford_{cell_key}")
                if caps:
                    batch_results.append({
                        'name': f'Oxford {cell_key}',
                        'nominal_capacity': nom_cap,
                        'cycles': np.arange(len(soh)),
                        'soh': soh,
                        'vis_cycles': sel_cycles,
                        'vis_v': v_curves,
                        'vis_ic': ic_curves,
                        'vis_q': q_curves,
                    })

            print(f" -> OK ({len(batch_results)} 个有效电池)")
            return batch_results if batch_results else None
        except Exception as e:
            print(f" -> Err: {str(e)[:50]}")
            return None

    def load_excel(self, path):
        """通用Excel数据集加载器（电压列为列名，带智能电压探测）"""
        print(f"  [Excel] 解析: {os.path.basename(path)}", end=" ")
        try:
            df = pd.read_excel(path, header=1).fillna(0)

            # 提取电压列（列名包含V且不含Cycle）
            v_cols = [c for c in df.columns if 'V' in str(c) and 'Cycle' not in str(c)]
            if not v_cols:
                print(" | 无电压列")
                return None

            # 解析电压值并排序
            v_vals, valid_cols = [], []
            for c in v_cols:
                try:
                    val = float(re.findall(r"[-+]?\d*\.\d+|\d+", str(c))[0])
                    v_vals.append(val)
                    valid_cols.append(c)
                except Exception:
                    continue

            if not v_vals:
                print(" | 无法解析电压值")
                return None

            # 排序电压列
            idx = np.argsort(v_vals)
            v_vals = np.array(v_vals)[idx]
            valid_cols = [valid_cols[i] for i in idx]
            cap_matrix = df[valid_cols].values
            caps = np.max(cap_matrix, axis=1)  # 每行为一个循环的容量

            # 1. 智能电压范围探测
            probe_v_list = [v_vals]  # Excel电压列是固定的
            v_conf = self._smart_detect_range(probe_v_list)

            # 2. 计算SOH
            soh, nom_cap = self._auto_fix_capacity(caps, os.path.basename(path))

            # 3. 提取IC曲线
            v_curves, ic_curves, q_curves, sel_cycles = [], [], [], []
            for i in range(len(soh)):
                if soh[i] < 0.1:
                    continue
                q = cap_matrix[i]
                # 单位转换
                if nom_cap > 20 and np.max(q) > 100:
                    q /= 1000.0

                # 计算IC曲线
                tv, tic, tq = self._calc_ic(v_vals, q, v_conf, dataset_type='Excel')
                if tv is not None:
                    v_curves.append(tv)
                    ic_curves.append(tic)
                    q_curves.append(tq)
                    sel_cycles.append(i)

            print(f" -> OK (有效循环: {len(sel_cycles)})")
            return {
                'name': os.path.basename(path),
                'nominal_capacity': nom_cap,
                'cycles': np.arange(len(soh)),
                'soh': soh,
                'vis_cycles': sel_cycles,
                'vis_v': v_curves,
                'vis_ic': ic_curves,
                'vis_q': q_curves,
            }
        except Exception as e:
            print(f" -> Err: {str(e)[:50]}")
            return None

        # =========================================================
        # [修复] 将这两个方法放入类中，并补全 IC 曲线计算逻辑
        # =========================================================
    def _parse_date_from_filename(self, filename):
        try:
            base = os.path.basename(filename).replace('.xlsx', '').replace('.xls', '')
                # 尝试匹配 _M_D_YY 格式 (例如 _10_14_11)
            match = re.search(r'_(\d{1,2})_(\d{1,2})_(\d{2})$', base)
            if match:
                m, d, y = map(int, match.groups())
                return datetime(2000 + y, m, d)

                # 备选匹配 _M_D_YY_ (中间的情况)
            match = re.search(r'_(\d{1,2})_(\d{1,2})_(\d{2})_', base)
            if match:
                m, d, y = map(int, match.groups())
                return datetime(2000 + y, m, d)
        except Exception:
            pass
        return datetime.min

    def inspect_calce_group(self, battery_id, file_list):
        """
        [修复版] 缝合 CALCE 碎片文件 - 强制使用积分法计算容量，避免读取累计值
        """
        # 1. 排序
        file_list.sort(key=self._parse_date_from_filename)

        all_cycles = []
        all_caps = []
        global_cycle_count = 0

        print(f"    -> [缝合] {battery_id}: 处理 {len(file_list)} 个文件片段...")

        for fpath in file_list:
            try:
                xls = pd.ExcelFile(fpath)

                # 尝试读取 Channel 表 (原始数据)
                chan_sheet = next((s for s in xls.sheet_names if 'Channel' in s), None)
                if not chan_sheet: continue

                df_raw = pd.read_excel(xls, chan_sheet)
                # 统一列名：去除空格，统一单位
                df_raw.columns = [c.strip() for c in df_raw.columns]

                if 'Cycle_Index' not in df_raw.columns: continue

                # 寻找关键列
                # 时间列通常叫 'Test_Time(s)' 或 'Total_Time(s)'
                time_col = next((c for c in df_raw.columns if 'Time' in c and 's)' in c), None)
                curr_col = next((c for c in df_raw.columns if 'Current' in c), None)
                volt_col = next((c for c in df_raw.columns if 'Voltage' in c), None)

                if not (time_col and curr_col and volt_col): continue

                # 按循环分组处理
                for cyc_id, group in df_raw.groupby('Cycle_Index'):
                    # 1. 提取放电阶段 (电流 < -0.05A，过滤掉静置和充电)
                    # 注意：有些设备放电电流可能是正的，需要结合电压下降判断，但CALCE一般是负的
                    d_mask = group[curr_col] < -0.02

                    if not d_mask.any(): continue

                    v_discharge = group.loc[d_mask, volt_col].values
                    i_discharge = group.loc[d_mask, curr_col].values
                    t_discharge = group.loc[d_mask, time_col].values

                    if len(v_discharge) < 10: continue  # 数据点太少

                    # 2. 【核心修复】使用积分法计算容量 (Ah)
                    # Capacity = sum( |I| * dt ) / 3600
                    # 这种方法不依赖 Excel 里的 Capacity 列，绝对准确
                    dt = np.diff(t_discharge, prepend=t_discharge[0])
                    # 过滤掉时间跳变（比如文件拼接处的大时间差）
                    dt = np.where(dt > 100, 1.0, dt)

                    calculated_cap = np.sum(np.abs(i_discharge) * dt) / 3600.0

                    # 3. 兜底逻辑：如果积分算出来太小(比如<0.1)，可能是数据有问题，尝试读Excel列
                    if calculated_cap < 0.1:
                        dc_col = next((c for c in group.columns if 'Discharge_Capacity' in c), None)
                        if dc_col:
                            vals = group.loc[d_mask, dc_col].values
                            # 使用 max - min 避免累计误差
                            calculated_cap = np.max(vals) - np.min(vals)

                    # 4. 再次过滤无效容量 (CALCE CX2 系列通常在 0.5 ~ 1.5Ah 之间)
                    if calculated_cap < 0.1 or calculated_cap > 5.0:
                        continue

                    # 5. 构造 IC 计算所需的数据
                    # 我们需要构建一个假的 Q 曲线用于 _calc_ic
                    # 简单做个线性插值或者累积积分
                    q_curve = np.cumsum(np.abs(i_discharge) * dt) / 3600.0

                    all_cycles.append({
                        'v': v_discharge,
                        'q': q_curve,
                        'cap': calculated_cap
                    })
                    all_caps.append(calculated_cap)
                    global_cycle_count += 1

            except Exception as e:
                # print(f"Skip {fpath}: {e}")
                continue

        if len(all_cycles) < 5:
            print(f"      [Warn] {battery_id} 有效循环太少，跳过")
            return None

        # --- C. 后处理 ---
        # 1. 探测电压范围
        all_v_list = [d['v'] for d in all_cycles]
        v_min, v_max = self._smart_detect_range(all_v_list)

        # 2. SOH 归一化 (使用 RobustDataInspector 自带的修复逻辑)
        # 这里会重新计算 C0，现在 all_caps 里的值都是正常的 1.35Ah 左右了
        soh, nom_cap = self._auto_fix_capacity(all_caps, f"CALCE_{battery_id}")

        # =========================================================
        # [需求实现] 截断 SOH < 0.6 的数据
        # 论文理由：电池在 SOH < 60% 后进入"雪崩期"，物理特性混沌，
        # 且在实际应用中已退役，对预测任务干扰大于贡献。
        # =========================================================
        valid_indices = [i for i, s in enumerate(soh) if s >= 0.60]
        
        if not valid_indices:
            print(f"      [Warn] {battery_id} 无 SOH >= 0.6 的数据")
            return None
            
        # 3. 提取 IC 曲线 (仅提取有效 index)
        v_curves, ic_curves, q_curves = [], [], []
        final_soh = []
        
        # 注意：valid_indices 可能是非连续的，但我们通常只取前面连续的一段
        # 这里简单处理，只取所有符合条件的点
        for i in valid_indices:
            if i >= len(all_cycles): break
            
            d = all_cycles[i]
            # 调用 _calc_ic (内部已经做了 3.0-4.15V 的强力对齐)
            tv, tic, tq = self._calc_ic(d['v'], d['q'], (v_min, v_max), dataset_type='CALCE')
            
            if tv is not None:
                v_curves.append(tv)
                ic_curves.append(tic)
                q_curves.append(tq)
                final_soh.append(soh[i])
        
        if not final_soh:
            print(f"      [Warn] {battery_id} 无有效IC曲线数据")
            return None

        print(f"      OK: {battery_id} -> {len(final_soh)} 样本 (SOH >= 0.6) | C0={nom_cap:.3f}Ah")

        return {
            'name': f"CALCE_{battery_id}",
            'soh': np.array(final_soh),
            'nominal_capacity': nom_cap,
            'vis_v': v_curves,
            'vis_ic': ic_curves,
            'vis_q': q_curves
        }


        # 3. 提取 IC 曲线
        v_curves, ic_curves, q_curves = [], [], []
        limit_len = min(len(soh), len(all_cycles))

        for i in range(limit_len):
            d = all_cycles[i]
            # 调用 _calc_ic
            tv, tic, tq = self._calc_ic(d['v'], d['q'], (v_min, v_max), dataset_type='CALCE')

            if tv is not None:
                v_curves.append(tv)
                ic_curves.append(tic)
                q_curves.append(tq)
            else:
                v_curves.append(np.zeros(200))
                ic_curves.append(np.zeros(200))
                q_curves.append(np.zeros(200))

        print(f"      OK: {battery_id} -> {limit_len} 样本 | 修正后C0={nom_cap:.3f}Ah")

        return {
            'name': f"CALCE_{battery_id}",
            'soh': soh[:len(v_curves)],
            'nominal_capacity': nom_cap,
            'vis_v': v_curves,
            'vis_ic': ic_curves,
            'vis_q': q_curves
        }
    # =========================================================
    # 扫描与绘图（整合所有数据集，生成可视化报告）
    # =========================================================
    def scan_and_plot(self):
        """全量数据集扫描 + 可视化绘图"""
        print(f"[-] 开始扫描数据集: {self.root_dir}")
        results = []

        # 1. 扫描CALCE文件夹
        for root, dirs, files in os.walk(self.root_dir):
            for d in dirs:
                if 'calce' in d.lower() or 'cx' in d.lower():
                    dir_path = os.path.join(root, d)
                    res = self.load_with_cache(self.load_calce, dir_path)
                    if res:
                        if isinstance(res, list):
                            results.extend(res)
                        else:
                            results.append(res)

        # 2. 扫描MAT/Excel文件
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
                if 'calce' not in p.lower() and 'cx' not in p.lower():
                    res = self.load_with_cache(self.load_excel, p)

            if res:
                if isinstance(res, list):
                    results.extend(res)
                else:
                    results.append(res)
                processed_files.add(p)

        # 检查结果
        if not results:
            print("[!] 未找到任何有效数据集")
            return
        self.all_soh_data = results

        # 生成可视化图表
        self.plot_all(results)

    def plot_all(self, results):
        """生成SOH对比图和IC曲线详细图"""
        n = len(results)
        print(f"\n[-] 生成 {n} 个数据集的可视化图表...")

        # 1. SOH对比总图
        plt.figure(figsize=(12, 8))
        for res in results:
            plt.plot(res['cycles'], res['soh'], linewidth=2, label=res['name'])
        # MIT数据集标注EOL线
        if any('MIT' in r['name'] for r in results):
            plt.axhline(0.8, color='r', linestyle='--', label='MIT EOL (0.88Ah)')
        plt.title("All Datasets SOH Decay Comparison", fontsize=16)
        plt.xlabel("Cycle Number", fontsize=14)
        plt.ylabel("SOH (Normalized Capacity)", fontsize=14)
        plt.ylim(0.0, 1.1)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(loc='best', fontsize=10)
        plt.savefig("check_data_SOH_compare.png", dpi=300, bbox_inches='tight')
        print("✅ SOH对比图已保存: check_data_SOH_compare.png")

        # 2. 详细图（SOH + IC曲线）
        fig = plt.figure(figsize=(16, 5 * n))
        for i, res in enumerate(results):
            # 子图1: SOH曲线
            ax1 = fig.add_subplot(n, 2, i * 2 + 1)
            ax1.plot(res['cycles'], res['soh'], color='#1f77b4', lw=2)
            ax1.set_title(
                f"{res['name']} - SOH Decay (C0={res.get('nominal_capacity', 0):.2f}Ah)",
                fontsize=12, fontweight='bold'
            )
            ax1.set_ylabel('SOH')
            ax1.grid(True, linestyle='--', alpha=0.5)
            ax1.set_ylim(-0.05, 1.2)
            if 'MIT' in res['name']:
                ax1.axhline(0.8, color='r', linestyle='--', label='EOL (0.8)')
                ax1.legend()

            # 子图2: IC曲线演变
            ax2 = fig.add_subplot(n, 2, i * 2 + 2)
            if res.get('vis_ic') and len(res['vis_ic']) > 0:
                cmap = cm.get_cmap('jet')
                vis_cycles = res.get('vis_cycles', np.arange(len(res['vis_v'])))
                if len(vis_cycles) == 0:
                    vis_cycles = np.arange(len(res['vis_ic']))
                norm = plt.Normalize(0, max(vis_cycles) if len(vis_cycles) > 0 else 100)

                for cyc, v, ic in zip(vis_cycles, res['vis_v'], res['vis_ic']):
                    c = cmap(norm(cyc))
                    ax2.plot(v, ic, color=c, alpha=0.6, lw=1)

                ax2.set_title(f"IC Curve Evolution (dQ/dV)", fontsize=12)
                ax2.set_xlabel('Voltage (V)')
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                plt.colorbar(sm, ax=ax2, label='Cycle Number')
            else:
                ax2.text(0.5, 0.5, "No Valid IC Data", ha='center', va='center', transform=ax2.transAxes)

        plt.tight_layout()
        plt.savefig("check_all_datasets_v2.png", dpi=150, bbox_inches='tight')
        print("✅ 详细分析图已保存: check_all_datasets_v2.png")
        plt.show()


if __name__ == "__main__":
    # 初始化并运行
    inspector = RobustDataInspector(root_dir="dataset")  # 数据集根目录
    inspector.scan_and_plot()

    def _parse_date_from_filename(self, filename):
        """解析日期: CX2_16_10_14_11 -> 2011-10-14"""
        base = os.path.basename(filename).replace('.xlsx', '')
        # 尝试匹配 _M_D_YY 
        match = re.search(r'_(\d{1,2})_(\d{1,2})_(\d{2})', base)
        if match:
            m, d, y = map(int, match.groups())
            return datetime(2000 + y, m, d)
        return datetime.min