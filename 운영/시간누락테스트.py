import pandas as pd

# CSV 로드
df = pd.read_csv("preprocessed_data/final_merged_1st.csv")  # 파일명 수정해

# Time 컬럼을 datetime으로 변환
df["Time"] = pd.to_datetime(df["Time"])

# 시간 차이 계산
df["TimeDiff"] = df["Time"].diff().dt.total_seconds()

# 기준 간격 (예: 1초 간격이라면 1초 이상 차이나면 누락 간주)
expected_gap = 1  # 필요하면 수정

# 누락된 구간 필터링
missing_df = df[df["TimeDiff"] > expected_gap]

print(f"총 누락된 구간 개수: {len(missing_df)}")
if not missing_df.empty:
    print("==== 누락 구간 정보 ====")
    print(missing_df[["Time", "TimeDiff"]])
else:
    print("누락 구간 없음 ✅")
