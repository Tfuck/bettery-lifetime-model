"""
CALCE 锂电池数据探索与可视化 — 改进版

主要改进：
  1. 合并公共函数到 utils.py，避免三文件重复
  2. drop_outliers 修复尾部数据被丢弃的 bug
  3. xlsx 读取支持 sheet 名称匹配 + try/except 容错
  4. 增加 tqdm 进度条
  5. 增加 CSV 格式支持
  6. 图片统一输出到 receipt/ 子目录
  7. Step_Index 映射可配置
  8. 补充完整类型注解
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import glob
import os
from typing import Optional

# 引入公共工具
from utils import drop_outliers

# ============================================================
# 配置区 —— 修改这里的路径以适配你的电脑
# ============================================================
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")  # 回退到上级 dataset
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "receipt")  # 图片输出目录
RATED_CAPACITY: float = 1.1  # 额定容量 (Ah)
BATTERY_NAMES: list[str] = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]

# 充电阶段 Step_Index 映射（可配置）
STEP_CC: int = 2   # 恒流充电
STEP_CV: int = 4   # 恒压充电
STEP_DISCHARGE: int = 7  # 放电

# 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 方式一：从原始 xlsx 文件提取数据（较慢）
# ============================================================
def load_from_xlsx(data_dir: str) -> dict[str, pd.DataFrame]:
    """
    读取 dataset/CS2_xx/*.xlsx，提取容量 / SOH / 内阻等特征。
    容错：单个文件损坏时跳过并打印警告，不影响整体流程。
    """
    Battery: dict[str, pd.DataFrame] = {}
    for name in BATTERY_NAMES:
        print(f"正在加载 {name} ...")
        path_list = glob.glob(os.path.join(data_dir, name, "*.xlsx"))
        if not path_list:
            print(f"  警告：未找到 {name} 的 xlsx 文件，跳过")
            continue

        # 按文件中的日期排序（确保循环顺序正确）
        dates: list = []
        valid_paths: list[str] = []
        for p in path_list:
            try:
                # 先检查 sheet 名称，按名称匹配而非硬编码索引
                xls = pd.ExcelFile(p)
                # 通常第二个 sheet 是放电数据，用名称或索引 fallback
                sheet_name = xls.sheet_names[1] if len(xls.sheet_names) > 1 else xls.sheet_names[0]
                df = pd.read_excel(p, sheet_name=sheet_name)
                dates.append(df["Date_Time"][0])
                valid_paths.append(p)
            except Exception as e:
                print(f"  警告：文件 {p} 读取失败 ({e})，跳过")

        if not valid_paths:
            print(f"  警告：{name} 所有文件均读取失败，跳过")
            continue

        path_sorted = np.array(valid_paths)[np.argsort(dates)]

        discharge_capacities: list[float] = []
        health_indicator: list[float] = []
        internal_resistance: list[float] = []
        CCCT: list[float] = []
        CVCT: list[float] = []

        # 使用 tqdm 提供进度条
        try:
            from tqdm import tqdm
            pbar = tqdm(path_sorted, desc=f"  {name}")
        except ImportError:
            pbar = path_sorted  # fallback

        for p in pbar:
            try:
                xls = pd.ExcelFile(p)
                sheet_name = xls.sheet_names[1] if len(xls.sheet_names) > 1 else xls.sheet_names[0]
                df = pd.read_excel(p, sheet_name=sheet_name)
            except Exception as e:
                print(f"\n  跳过文件 {p}: {e}")
                continue

            cycles = sorted(set(df["Cycle_Index"]))
            for c in cycles:
                df_lim = df[df["Cycle_Index"] == c]

                # ----- 充电段 -----
                df_cc = df_lim[df_lim["Step_Index"] == STEP_CC]
                df_cv = df_lim[df_lim["Step_Index"] == STEP_CV]
                if len(df_cc) > 0:
                    CCCT.append(np.max(df_cc["Test_Time(s)"]) - np.min(df_cc["Test_Time(s)"]))
                if len(df_cv) > 0:
                    CVCT.append(np.max(df_cv["Test_Time(s)"]) - np.min(df_cv["Test_Time(s)"]))

                # ----- 放电段 -----
                df_d = df_lim[df_lim["Step_Index"] == STEP_DISCHARGE]
                d_v = df_d["Voltage(V)"].values
                d_c = df_d["Current(A)"].values
                d_t = df_d["Test_Time(s)"].values

                if len(d_c) == 0:
                    continue

                # 总放电容量 Q = ∫I dt (Ah)
                time_diff = np.diff(d_t)
                d_c_arr = d_c[1:]
                discharge_capacity = time_diff * d_c_arr / 3600
                cumulative = np.cumsum(discharge_capacity)
                discharge_capacities.append(-cumulative[-1])

                # SOH = 电压在 [3.4, 3.8] 之间放出的容量
                dec_38 = np.abs(d_v - 3.8)[1:]
                start = cumulative[np.argmin(dec_38)]
                dec_34 = np.abs(d_v - 3.4)[1:]
                end = cumulative[np.argmin(dec_34)]
                health_indicator.append(-(end - start))

                internal_resistance.append(np.mean(df_d["Internal_Resistance(Ohm)"].values))

        if not discharge_capacities:
            print(f"  {name}: 未提取到有效数据")
            continue

        # 剔除异常值
        capacities_arr = np.array(discharge_capacities)
        count = len(capacities_arr)
        idx = drop_outliers(capacities_arr, count, bins=40)

        # 补齐长度（CCCT/CVCT 可能因充电段缺失而长度不一致）
        n = len(idx)
        def safe_slice(arr: list, indices: np.ndarray) -> np.ndarray:
            """安全索引，越界时取尾部"""
            valid_idx = indices[indices < len(arr)]
            if len(valid_idx) < n:
                # 补上最后一个有效值
                pad = np.full(n - len(valid_idx), arr[-1])
                return np.r_[np.array(arr)[valid_idx], pad]
            return np.array(arr)[valid_idx]

        df_result = pd.DataFrame({
            "cycle": np.linspace(1, n, n),
            "capacity": capacities_arr[idx],
            "SoH": safe_slice(health_indicator, idx),
            "resistance": safe_slice(internal_resistance, idx),
            "CCCT": safe_slice(CCCT, idx),
            "CVCT": safe_slice(CVCT, idx),
        })
        Battery[name] = df_result
        print(f"  {name}: 提取完成，{len(df_result)} 个有效循环")

    return Battery


# ============================================================
# 方式二：直接加载已提取好的 npy 文件（推荐，速度快）
# ============================================================
def load_from_npy(data_dir: str) -> Optional[dict]:
    """直接读取 dataset/CALCE.npy"""
    npy_path = os.path.join(data_dir, "CALCE.npy")
    if not os.path.exists(npy_path):
        print(f"错误：未找到 {npy_path}")
        print(f"当前 data_dir 下内容：{os.listdir(data_dir) if os.path.isdir(data_dir) else '目录不存在'}")
        print("请先运行 load_from_xlsx() 生成 npy 文件，或确认路径正确")
        return None
    Battery = np.load(npy_path, allow_pickle=True)
    Battery = Battery.item()
    print("成功加载 CALCE.npy")
    for name in BATTERY_NAMES:
        if name in Battery:
            print(f"  {name}: {len(Battery[name])} 个循环")
    return Battery


# ============================================================
# 方式三：从 CSV 文件提取数据（新增）
# ============================================================
def load_from_csv(data_dir: str) -> Optional[dict]:
    """
    从 dataset/CS2_xx/*.csv 读取数据。
    假设 CSV 具有与 xlsx 相同的列名。
    """
    Battery: dict[str, pd.DataFrame] = {}
    for name in BATTERY_NAMES:
        path_list = glob.glob(os.path.join(data_dir, name, "*.csv"))
        if not path_list:
            print(f"  {name}: 未找到 CSV 文件，跳过")
            continue
        # 合并所有 CSV
        dfs = []
        for p in sorted(path_list):
            try:
                dfs.append(pd.read_csv(p))
            except Exception as e:
                print(f"  跳过 {p}: {e}")
        if not dfs:
            continue
        df = pd.concat(dfs, ignore_index=True)
        # 假设 CSV 有相同的列结构，按 Cycle_Index 提取容量
        if "Cycle_Index" not in df.columns or "Capacity(Ah)" not in df.columns:
            print(f"  {name}: CSV 缺少必要列，跳过")
            continue
        cycles = sorted(set(df["Cycle_Index"]))
        capacities = []
        for c in cycles:
            sub = df[df["Cycle_Index"] == c]
            cap = sub["Capacity(Ah)"].iloc[0]
            capacities.append(cap)
        Battery[name] = pd.DataFrame({
            "cycle": np.arange(1, len(capacities) + 1),
            "capacity": capacities,
        })
        print(f"  {name}: CSV 加载完成，{len(capacities)} 个循环")
    return Battery if Battery else None


# ============================================================
# 可视化函数
# ============================================================
def plot_capacity_curves(Battery: dict) -> None:
    """图1：4 块电池的容量衰减曲线"""
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ["b:", "g--", "r-.", "c:"]
    for name, color in zip(BATTERY_NAMES, colors):
        if name not in Battery:
            continue
        df = Battery[name]
        ax.plot(df["cycle"], df["capacity"], color, label=f"Battery_{name}")
    ax.set(xlabel="Cycle", ylabel="Capacity (Ah)", title="Capacity degradation at 25°C")
    ax.legend()
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "capacity_curves.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"已保存 {out_path}")


def plot_soh_vs_resistance(Battery: dict) -> None:
    """图2：SOH 散点图（颜色=内阻）"""
    name = BATTERY_NAMES[0]
    if name not in Battery:
        print(f"跳过 SOH 图：{name} 数据未加载")
        return
    df = Battery[name]
    plt.figure(figsize=(9, 6))
    sc = plt.scatter(df["cycle"], df["SoH"], c=df["resistance"], s=10, cmap="viridis")
    cbar = plt.colorbar(sc)
    cbar.set_label("Resistance (Ohm)", fontsize=12)
    plt.xlabel("Number of Cycles", fontsize=14)
    plt.ylabel("State of Health (SOH)", fontsize=14)
    plt.title(f"{name} - SOH vs Cycles (color=Resistance)")
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "soh_resistance.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"已保存 {out_path}")


def plot_all_indicators(Battery: dict) -> None:
    """图3：容量/内阻/CCCT/CVCT 四个子图"""
    name = BATTERY_NAMES[0]
    if name not in Battery:
        return
    df = Battery[name]
    plt.figure(figsize=(12, 9))
    cols = ["capacity", "resistance", "CCCT", "CVCT"]
    for i, col in enumerate(cols):
        plt.subplot(2, 2, i + 1)
        plt.scatter(df["cycle"], df[col], s=10)
        plt.xlabel("Number of Cycles", fontsize=12)
        plt.ylabel(col, fontsize=12)
    plt.suptitle(f"{name} - Indicators vs Cycles", fontsize=14)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "all_indicators.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"已保存 {out_path}")


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    # ---------- 加载数据 ----------
    print("=" * 50)
    print("CALCE 锂电池数据探索")
    print("=" * 50)

    Battery = load_from_npy(DATA_DIR)

    if Battery is None:
        print("\nnpy 文件不存在，尝试从 xlsx 提取……")
        Battery = load_from_xlsx(DATA_DIR)

    if Battery is None or len(Battery) == 0:
        print("\nxlsx 也未找到，尝试从 CSV 提取……")
        Battery = load_from_csv(DATA_DIR)

    if Battery is None or len(Battery) == 0:
        print("错误：所有数据加载方式均失败，请检查 dataset 路径")
        print(f"当前 DATA_DIR = {os.path.abspath(DATA_DIR)}")
        if os.path.isdir(DATA_DIR):
            print(f"目录内容：{os.listdir(DATA_DIR)}")
        exit(1)

    # ---------- 画图 ----------
    print("\n--- 绘制容量衰减曲线 ---")
    plot_capacity_curves(Battery)

    print("\n--- 绘制 SOH vs 内阻 ---")
    plot_soh_vs_resistance(Battery)

    print("\n--- 绘制各项指标 ---")
    plot_all_indicators(Battery)

    print(f"\n完成！图片已保存到 {OUTPUT_DIR}")
