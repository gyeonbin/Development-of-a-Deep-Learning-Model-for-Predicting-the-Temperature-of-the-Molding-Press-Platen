import pandas as pd
import numpy as np
import os
from pathlib import Path

def classify_and_save_cycles(csv_path="../data/merged.csv", output_dir="../data"):
    """
    작업시작 이벤트를 기준으로 사이클을 나누고 정상/비정상으로 분류하여 저장
    
    Args:
        csv_path: 입력 CSV 파일 경로
        output_dir: 출력 디렉토리 (data 폴더)
    """
    
    # CSV 파일 읽기
    print("📖 CSV 파일을 읽는 중...")
    df = pd.read_csv(csv_path)
    
    # Time 컬럼을 datetime으로 변환
    if "Time" in df.columns:
        df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    
    print(f"총 데이터 행 수: {len(df):,}")
    
    # 작업시작 이벤트 찾기
    print("🔍 작업시작 이벤트를 찾는 중...")
    work_start_mask = df["event"].str.contains("작업시작", na=False)
    work_start_indices = df.index[work_start_mask].tolist()
    
    print(f"총 작업시작 이벤트: {len(work_start_indices)}개")
    
    # 출력 디렉토리 생성
    output_path = Path(output_dir)
    normal_dir = output_path / "normal_cycles"
    abnormal_dir = output_path / "abnormal_cycles"
    
    normal_dir.mkdir(parents=True, exist_ok=True)
    abnormal_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 디렉토리 생성: {normal_dir}, {abnormal_dir}")
    
    # 정상 사이클 기준 설정 (160-180초)
    NORMAL_MIN = 160  # 최소 정상 사이클 길이 (초)
    NORMAL_MAX = 180  # 최대 정상 사이클 길이 (초)
    
    normal_count = 0
    abnormal_count = 0
    cycle_stats = []
    
    print("⚙️ 사이클 분류 및 저장 중...")
    
    # 각 사이클 처리
    for i, start_idx in enumerate(work_start_indices):
        # 다음 작업시작까지의 데이터 추출
        if i < len(work_start_indices) - 1:
            end_idx = work_start_indices[i + 1]
            cycle_data = df.iloc[start_idx:end_idx].copy()
        else:
            # 마지막 사이클은 데이터 끝까지
            cycle_data = df.iloc[start_idx:].copy()
        
        cycle_length = len(cycle_data)
        cycle_duration_seconds = cycle_length  # 1초 간격이므로
        
        # 사이클 정보 저장
        cycle_info = {
            'cycle_id': i + 1,
            'start_idx': start_idx,
            'end_idx': end_idx if i < len(work_start_indices) - 1 else len(df),
            'length': cycle_length,
            'duration_seconds': cycle_duration_seconds,
            'start_time': cycle_data['Time'].iloc[0] if 'Time' in cycle_data.columns else None,
            'end_time': cycle_data['Time'].iloc[-1] if 'Time' in cycle_data.columns else None
        }
        cycle_stats.append(cycle_info)
        
        # 정상/비정상 분류
        if NORMAL_MIN <= cycle_duration_seconds <= NORMAL_MAX:
            # 정상 사이클
            category = "normal"
            save_dir = normal_dir
            normal_count += 1
        else:
            # 비정상 사이클
            category = "abnormal"
            save_dir = abnormal_dir
            abnormal_count += 1
        
        # 파일명 생성 (사이클ID_길이초_카테고리.csv)
        filename = f"cycle_{i+1:04d}_{cycle_duration_seconds:05d}s_{category}.csv"
        filepath = save_dir / filename
        
        # CSV 파일로 저장
        cycle_data.to_csv(filepath, index=False)
        
        # 진행상황 출력 (100개마다)
        if (i + 1) % 100 == 0:
            print(f"  처리 완료: {i+1}/{len(work_start_indices)} 사이클")
    
    # 통계 정보 저장
    stats_df = pd.DataFrame(cycle_stats)
    stats_df.to_csv(output_path / "cycle_statistics.csv", index=False)
    
    # 결과 요약
    print("\n" + "="*60)
    print("🎯 사이클 분류 및 저장 완료!")
    print("="*60)
    print(f"📊 총 사이클 수: {len(work_start_indices):,}")
    print(f"✅ 정상 사이클: {normal_count:,}개 ({normal_count/len(work_start_indices)*100:.1f}%)")
    print(f"⚠️  비정상 사이클: {abnormal_count:,}개 ({abnormal_count/len(work_start_indices)*100:.1f}%)")
    print(f"📏 정상 사이클 기준: {NORMAL_MIN}-{NORMAL_MAX}초")
    print("\n📁 저장 위치:")
    print(f"  정상 사이클: {normal_dir}")
    print(f"  비정상 사이클: {abnormal_dir}")
    print(f"  통계 파일: {output_path / 'cycle_statistics.csv'}")
    
    # 추가 통계
    durations = [stat['duration_seconds'] for stat in cycle_stats]
    print(f"\n📈 사이클 길이 통계:")
    print(f"  평균: {np.mean(durations):.1f}초")
    print(f"  중앙값: {np.median(durations):.1f}초")
    print(f"  최소: {np.min(durations)}초")
    print(f"  최대: {np.max(durations)}초")
    print(f"  표준편차: {np.std(durations):.1f}초")
    
    return stats_df

def analyze_cycle_distribution(stats_df):
    """사이클 분포 분석"""
    print("\n" + "="*60)
    print("📊 상세 사이클 분포 분석")
    print("="*60)
    
    durations = stats_df['duration_seconds']
    
    # 범위별 분류
    ranges = [
        (1, 10, "즉시 재시작"),
        (11, 60, "매우 짧은 사이클"),
        (61, 150, "짧은 사이클"),
        (151, 190, "정상 사이클"),
        (191, 300, "약간 긴 사이클"),
        (301, 900, "중간 지연"),
        (901, 3600, "긴 중단"),
        (3601, float('inf'), "매우 긴 중단")
    ]
    
    for min_dur, max_dur, label in ranges:
        if max_dur == float('inf'):
            mask = durations >= min_dur
            range_text = f"{min_dur}초 이상"
        else:
            mask = (durations >= min_dur) & (durations <= max_dur)
            range_text = f"{min_dur}-{max_dur}초"
        
        count = mask.sum()
        percentage = count / len(durations) * 100
        
        print(f"  {label:12s}: {count:4d}개 ({percentage:5.1f}%) - {range_text}")

if __name__ == "__main__":
    # 사이클 분류 및 저장 실행
    stats_df = classify_and_save_cycles()
    
    # 상세 분포 분석
    analyze_cycle_distribution(stats_df)
    
    print("\n✨ 모든 작업이 완료되었습니다!")
    print("이제 data/normal_cycles와 data/abnormal_cycles 폴더에서")
    print("분류된 사이클 데이터를 확인할 수 있습니다.")