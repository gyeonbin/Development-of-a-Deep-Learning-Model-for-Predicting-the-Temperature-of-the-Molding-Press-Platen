"""
해당코드는 데이터를
"""


import pandas as pd
import numpy as np

def find_all_cycles(df, min_records=30):
    pressure = df["VacuumLevel"].values
    cycles = []
    i = 0
    while i < len(pressure) - 1:
        if pressure[i] == 0 and pressure[i + 1] > 0:
            zero_start = i
            rise_start = i + 1
            drop_idx = rise_start
            while drop_idx < len(pressure) and pressure[drop_idx] > 0:
                drop_idx += 1
            if drop_idx == len(pressure):
                break
            cycle_len = drop_idx - rise_start
            if cycle_len >= min_records:
                cycles.append((zero_start, rise_start, drop_idx, cycle_len))
                i = drop_idx
            else:
                i = drop_idx
        else:
            i += 1
    return cycles

def calc_stats(array, desc):
    if len(array) == 0:
        print(f"{desc}: 데이터 없음.")
        return
    array_sorted = sorted(array)
    n = len(array_sorted)
    cut = int(n * 0.15)
    trimmed = array_sorted[cut: n - cut] if n > 2 * cut else array_sorted

    mean_val = np.mean(trimmed)
    median_val = np.median(trimmed)
    max_val = np.max(trimmed)
    min_val = np.min(trimmed)

    print(f"\n=== {desc} ===")
    print(f"전체 개수: {n}")
    print(f"Trimmed 개수: {len(trimmed)} (앞뒤 각 {cut}개 제거)")
    print(f"평균값: {mean_val:.2f}")
    print(f"중앙값: {median_val:.2f}")
    print(f"최대값: {max_val}")
    print(f"최소값: {min_val}")

def analyze_cycle_distances(df_path):
    df = pd.read_csv(df_path)
    cycles = find_all_cycles(df, min_records=30)

    if len(cycles) < 2:
        print("사이클 수가 부족합니다.")
        return

    # =======================
    # 1. 사이클 길이 통계
    # =======================
    cycle_lengths = [c[3] for c in cycles]
    calc_stats(cycle_lengths, "사이클 길이 (하강구간 길이)")

    # =======================
    # 2. 종료점 ~ 다음 시작점 거리
    # =======================
    start_indices = [c[1] for c in cycles]
    end_indices = [c[2] for c in cycles]
    gap_end_to_next_start = []
    for i in range(len(cycles) - 1):
        dist = start_indices[i + 1] - end_indices[i]
        gap_end_to_next_start.append(dist)
    calc_stats(gap_end_to_next_start, "종료점 ~ 다음 시작점 거리")

    # =======================
    # 3. 0에서 압력 상승 후 다시 0까지 거리
    # =======================
    rise_distances = [c[2] - c[0] for c in cycles]
    calc_stats(rise_distances, "0에서 상승 시작 후 다시 0까지 거리")


if __name__ == "__main__":
    df_path = "./preprocessed_data/final_merged_1st-6.25-7.9.csv"
    analyze_cycle_distances(df_path)
