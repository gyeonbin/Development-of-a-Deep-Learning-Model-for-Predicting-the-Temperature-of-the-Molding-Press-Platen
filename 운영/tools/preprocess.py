"""
해당파일은 raw_data 폴더안에 있는 pressure,temp,time 폴더에 있는 파일들을 합쳐서 하나의 파일로 합쳐주는 코드입니다.
부모폴더 경로를 안에 6-27,6-28... 해당 폴더들 안에 3개의 파일이 들어있도록 설정한다면 파일을 감지해서 하나의 파일로 합쳐줍니다.
"""

import pandas as pd
import numpy as np
from datetime import timedelta
import os

class TimeDataReconstructor:
    def __init__(self):
        self.raw_data = None
        self.reconstructed_log = None

    def load_time_data(self, file_path):
        if not os.path.exists(file_path):
            print(f"❌ 파일 없음: {file_path}")
            return False

        print(f"📂 이벤트 데이터 로드: {file_path}")
        try:
            df = pd.read_csv(file_path)
            df['code'] = df['name'].apply(lambda x: x.split('_')[-1] if pd.notna(x) and '_' in str(x) else None)
            df['Time'] = pd.to_datetime(df['Time'])
            self.raw_data = df
            return True
        except Exception as e:
            print(f"❌ 데이터 로드 실패: {e}")
            return False

    def reconstruct_datetime_from_codes(self):
        if self.raw_data is None:
            print("❌ 원본 데이터가 없습니다.")
            return False

        df = self.raw_data.copy()
        target_codes = ['D3800', 'D3801', 'D3802', 'D3820', 'D3821', 'D3822', 'D3823']

        grouped = df.groupby('Time')
        reconstructed_records = []
        last_main_time = None

        for time_key, group in grouped:
            codes_in_group = group['code'].tolist()

            # 7개 코드 모두 있어야 사용
            if not all(code in codes_in_group for code in target_codes):
                continue

            try:
                value_map = {row['code']: int(float(row['value'])) for _, row in group.iterrows() if pd.notna(row['value'])}

                # D3800: 연월
                year = 2000 + int(f"{value_map['D3800']:04d}"[:2])
                month = int(f"{value_map['D3800']:04d}"[2:])

                # D3801: 일시
                day = int(f"{value_map['D3801']:04d}"[:2])
                hour = int(f"{value_map['D3801']:04d}"[2:])

                # D3802: 분초
                minute = int(f"{value_map['D3802']:04d}"[:2])
                second = int(f"{value_map['D3802']:04d}"[2:])

                main_time = pd.Timestamp(year, month, day, hour, minute, second)

                # 날짜 경계 보정
                if last_main_time and main_time < last_main_time:
                    main_time += pd.Timedelta(days=1)

                reconstructed_records.append({'time': main_time, 'event': '작업시작'})
                last_main_time = main_time

                # 이벤트 코드들 (분초 기준)
                event_mapping = {
                    'D3820': '진공시작',
                    'D3821': '진공종료',
                    'D3822': '가류시작',
                    'D3823': '가류종료'
                }

                for code, event_name in event_mapping.items():
                    minute_e = int(f"{value_map[code]:04d}"[:2])
                    second_e = int(f"{value_map[code]:04d}"[2:])

                    base_time = pd.Timestamp(year, month, day, hour, 0, 0)
                    event_time = base_time + timedelta(minutes=minute_e, seconds=second_e)

                    if event_time < main_time:
                        event_time += pd.Timedelta(days=1)

                    reconstructed_records.append({'time': event_time, 'event': event_name})

            except Exception as e:
                print(f"⚠️ 파싱 오류 (Time: {time_key}): {e}")
                continue

        self.reconstructed_log = pd.DataFrame(reconstructed_records)
        if len(self.reconstructed_log) > 0:
            self.reconstructed_log = self.reconstructed_log.sort_values('time').drop_duplicates(subset=['time', 'event']).reset_index(drop=True)
        return len(self.reconstructed_log) > 0

    def get_reconstructed_log(self):
        return self.reconstructed_log.copy() if self.reconstructed_log is not None else pd.DataFrame()

def merge_and_align(temp_path, pressure_path, event_logs):
    temp_df = pd.read_csv(temp_path)
    pressure_df = pd.read_csv(pressure_path)

    temp_df["Time"] = pd.to_datetime(temp_df["Time"])
    pressure_df["Time"] = pd.to_datetime(pressure_df["Time"])

    # ✅ 중복 체크 및 출력
    dup_temp = temp_df[temp_df["Time"].duplicated(keep=False)]
    dup_pressure = pressure_df[pressure_df["Time"].duplicated(keep=False)]

    print(f"\n=== 중복 체크: {os.path.basename(temp_path)} ===")
    print(f"Temp 중복 row 개수: {len(dup_temp)}")
    if not dup_temp.empty:
        print(dup_temp.sort_values("Time"))

    print(f"\n=== 중복 체크: {os.path.basename(pressure_path)} ===")
    print(f"Pressure 중복 row 개수: {len(dup_pressure)}")
    if not dup_pressure.empty:
        print(dup_pressure.sort_values("Time"))

    # ✅ 중복 제거 (첫 번째 row만 남김)
    temp_df = temp_df.drop_duplicates(subset=["Time"], keep="first")
    pressure_df = pressure_df.drop_duplicates(subset=["Time"], keep="first")
    print("✅ 중복 drop 완료")

    all_times = pd.date_range(start=max(temp_df["Time"].min(), pressure_df["Time"].min()),
                              end=min(temp_df["Time"].max(), pressure_df["Time"].max()),
                              freq="S")

    temp_df = temp_df.set_index("Time").reindex(all_times).reset_index().rename(columns={"index": "Time"})
    pressure_df = pressure_df.set_index("Time").reindex(all_times).reset_index().rename(columns={"index": "Time"})

    merged_df = pd.merge(temp_df, pressure_df, on="Time", how="outer")

    merged_df = merged_df.rename(columns={
        "상열판 설정온도": "UpperPlateSetTemperature",
        "유압 압력": "Hydraulics",
        "진공도": "VacuumLevel"
    })

    merged_df["event"] = ""
    event_map = event_logs.groupby("time")["event"].apply(lambda x: ";".join(x)).to_dict()

    for ev_time, ev_text in event_map.items():
        idx_list = merged_df.index[merged_df["Time"] == ev_time].tolist()
        if idx_list:
            idx = idx_list[0]
            merged_df.at[idx, "event"] = ev_text

    return merged_df

def main(base_dir="./raw_data/1st/", temp_name="temp.csv", pressure_name="pressure.csv", time_name="time.csv"):
    folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    all_dfs = []

    for folder in sorted(folders):
        folder_path = os.path.join(base_dir, folder)
        temp_path = os.path.join(folder_path, temp_name)
        pressure_path = os.path.join(folder_path, pressure_name)
        code_path = os.path.join(folder_path, time_name)

        if not (os.path.exists(code_path) and os.path.exists(temp_path) and os.path.exists(pressure_path)):
            print(f"❌ 폴더 {folder}: 필요한 파일 없음, 스킵")
            continue

        reconstructor = TimeDataReconstructor()
        if not reconstructor.load_time_data(code_path):
            continue
        if not reconstructor.reconstruct_datetime_from_codes():
            continue

        event_log = reconstructor.get_reconstructed_log()
        merged_df = merge_and_align(temp_path, pressure_path, event_log)
        all_dfs.append(merged_df)

    final_df = pd.concat(all_dfs, ignore_index=True)
    os.makedirs("./preprocessed_data/", exist_ok=True)
    save_path = "./preprocessed_data/final_merged_1st.csv"
    final_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"✅ 전체 merged 데이터 저장 완료: {save_path}")

if __name__ == "__main__":
    main(base_dir="./raw_data/1st/", temp_name="temp.csv", pressure_name="pressure.csv", time_name="time.csv")
