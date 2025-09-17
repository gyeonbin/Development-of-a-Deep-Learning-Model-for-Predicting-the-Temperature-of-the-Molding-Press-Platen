import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import matplotlib.pyplot as plt
import os

# ==============================
# 사이클 추출 함수
# ==============================
def find_all_cycles(df, min_records=30):
    pressure = df["VacuumLevel"].values
    cycles = []
    i = 0
    while i < len(pressure) - 1:
        if pressure[i] == 0 and pressure[i + 1] > 0:
            rise_start = i + 1
            drop_idx = rise_start
            while drop_idx < len(pressure) and pressure[drop_idx] > 0:
                drop_idx += 1
            if drop_idx == len(pressure):
                break
            cycle_len = drop_idx - rise_start
            if cycle_len >= min_records:
                cycles.append((rise_start, drop_idx, cycle_len))
                i = drop_idx
            else:
                i = drop_idx
        else:
            i += 1
    return cycles

# ==============================
# 그룹 분할 함수 (길이 & gap 둘 다)
# ==============================
def split_clusters_combined(cycles, df, max_length=130, max_gap_sec=130):
    clusters = []
    current_cluster = []

    for i in range(len(cycles)):
        start_idx, end_idx, length = cycles[i]

        # 길이 초과 사이클이면 그룹 분기점
        if length > max_length:
            if current_cluster:
                clusters.append(current_cluster)
            current_cluster = []
            continue  # 이 사이클은 그룹에 포함시키지 않음

        if i > 0:
            prev_end_idx = cycles[i - 1][1]
            curr_start_idx = cycles[i][0]

            prev_end_time = df.loc[prev_end_idx, "Time"]
            curr_start_time = df.loc[curr_start_idx, "Time"]
            gap_sec = (curr_start_time - prev_end_time).total_seconds()

            if gap_sec > max_gap_sec:
                if current_cluster:
                    clusters.append(current_cluster)
                current_cluster = []

        current_cluster.append(cycles[i])

    if current_cluster:
        clusters.append(current_cluster)

    return clusters

# ==============================
# event 조건 체크
# ==============================
def check_event_conditions(df, start_idx, end_idx):
    events_series = df.loc[start_idx:end_idx, "event"].fillna('')
    event_list = []
    for ev_str in events_series:
        splitted = ev_str.split(';')
        for ev in splitted:
            if ev in ["작업시작", "가류종료"]:
                event_list.append(ev)
    for i in range(len(event_list) - 1):
        if event_list[i] == "가류종료" and event_list[i + 1] == "작업시작":
            return False  # 정상
    return True  # 비정상

# ==============================
# pair 평가 및 plot 저장
# ==============================
def evaluate_pair(df, first_cycle, second_cycle, pair_num, save_dir, padding=200):
    cond_result = check_event_conditions(df, first_cycle[0], first_cycle[1])
    temp = df["UpperPlateSetTemperature"].values
    has_215 = 215 in temp[second_cycle[0]:second_cycle[1]+1]
    if cond_result and has_215:
        label = "TP"
    elif cond_result and not has_215:
        label = "FP"
    elif not cond_result and not has_215:
        label = "TN"
    elif not cond_result and has_215:
        label = "FN"
    else:
        label = "UNK"

    start_idx = first_cycle[0]
    end_idx = second_cycle[1]
    plot_start = max(0, start_idx - padding)
    plot_end = min(len(df) - 1, end_idx + padding)

    section = df.iloc[plot_start:plot_end + 1]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(section["Time"], section["UpperPlateSetTemperature"], color="red", label="Temperature")
    ax.plot(section["Time"], section["VacuumLevel"], color="blue", label="VacuumLevel")
    ax.plot(section["Time"], section["Hydraulics"], color="green", label="Hydraulics")

    ax.axvline(df.loc[start_idx, "Time"], color="black", linestyle="--", linewidth=1.5)
    ax.axvline(df.loc[end_idx, "Time"], color="black", linestyle="--", linewidth=1.5)

    ax.set_ylabel("Values")
    ax.legend()

    plt.title(f"Pair {pair_num} - {label} | 1st: {start_idx}-{first_cycle[1]}, 2nd: {second_cycle[0]}-{end_idx}")
    plt.xticks(rotation=45)
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"pair_{pair_num}_{label}.png")
    plt.savefig(save_path)
    plt.close()

    return label

# ==============================
# main
# ==============================
if __name__ == "__main__":
    df_path = "./preprocessed_data/final_merged.csv"
    df_all = pd.read_csv(df_path)
    df_all["Time"] = pd.to_datetime(df_all["Time"])
    df_all = df_all.iloc[:1024820].reset_index(drop=True)

    max_length = 130
    max_gap_sec = 130

    cycles = find_all_cycles(df_all, min_records=30)

    # 그룹 분할 시 길이 조건 포함
    clusters = split_clusters_combined(cycles, df_all, max_length=max_length, max_gap_sec=max_gap_sec)

    TP = FP = TN = FN = 0
    save_dir = "./plot_results_test"
    global_pair_num = 1

    for cluster_cycles in clusters:
        if len(cluster_cycles) < 2:
            continue

        futures = []
        for i in range(len(cluster_cycles) - 1):
            first_cycle = cluster_cycles[i]
            second_cycle = cluster_cycles[i + 1]
            futures.append((first_cycle, second_cycle, global_pair_num))
            global_pair_num += 1

        results = []
        with ProcessPoolExecutor(max_workers=28) as executor:
            tasks = [executor.submit(evaluate_pair, df_all, f, s, n, save_dir) for f, s, n in futures]
            for fut in tqdm(as_completed(tasks), total=len(tasks), desc="Evaluating pairs"):
                label = fut.result()
                results.append(label)
                if label == "TP":
                    TP += 1
                elif label == "FP":
                    FP += 1
                elif label == "TN":
                    TN += 1
                elif label == "FN":
                    FN += 1

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    acc = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0

    print("\n=== Total Confusion Matrix Counts ===")
    print(f"TP: {TP}, FP: {FP}, TN: {TN}, FN: {FN}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Accuracy: {acc:.4f}")

