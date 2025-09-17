import pandas as pd
import numpy as np
import os
from pathlib import Path
import glob
import re

def combine_cycles(data_dir="../data", add_cycle_info=True):
    """
    분류된 사이클들을 정상/비정상별로 하나의 CSV 파일로 합치기
    
    Args:
        data_dir: 데이터 디렉토리 경로
        add_cycle_info: 사이클 정보 컬럼 추가 여부
    """
    
    data_path = Path(data_dir)
    normal_dir = data_path / "normal_cycles"
    abnormal_dir = data_path / "abnormal_cycles"
    
    print("🔄 분류된 사이클들을 합치는 중...")
    
    # 정상 사이클 합치기
    print("\n📊 정상 사이클 처리 중...")
    normal_combined = combine_cycle_files(normal_dir, "normal", add_cycle_info)
    
    if normal_combined is not None:
        normal_output = data_path / "normal_cycles_combined.csv"
        normal_combined.to_csv(normal_output, index=False)
        print(f"✅ 정상 사이클 저장: {normal_output}")
        print(f"   총 행 수: {len(normal_combined):,}")
        print(f"   총 사이클 수: {normal_combined['cycle_id'].nunique() if 'cycle_id' in normal_combined.columns else 'N/A'}")
    
    # 비정상 사이클 합치기
    print("\n📊 비정상 사이클 처리 중...")
    abnormal_combined = combine_cycle_files(abnormal_dir, "abnormal", add_cycle_info)
    
    if abnormal_combined is not None:
        abnormal_output = data_path / "abnormal_cycles_combined.csv"
        abnormal_combined.to_csv(abnormal_output, index=False)
        print(f"✅ 비정상 사이클 저장: {abnormal_output}")
        print(f"   총 행 수: {len(abnormal_combined):,}")
        print(f"   총 사이클 수: {abnormal_combined['cycle_id'].nunique() if 'cycle_id' in abnormal_combined.columns else 'N/A'}")
    
    # 전체 합치기 (선택사항)
    print("\n📊 전체 사이클 합치기...")
    all_combined = combine_all_cycles(normal_combined, abnormal_combined)
    
    if all_combined is not None:
        all_output = data_path / "all_cycles_combined.csv"
        all_combined.to_csv(all_output, index=False)
        print(f"✅ 전체 사이클 저장: {all_output}")
        print(f"   총 행 수: {len(all_combined):,}")
        print(f"   총 사이클 수: {all_combined['cycle_id'].nunique() if 'cycle_id' in all_combined.columns else 'N/A'}")
    
    print("\n" + "="*60)
    print("🎉 모든 사이클 합치기 완료!")
    print("="*60)
    
    return normal_combined, abnormal_combined, all_combined

def combine_cycle_files(cycle_dir, cycle_type, add_cycle_info=True):
    """
    특정 디렉토리의 모든 사이클 파일들을 합치기
    
    Args:
        cycle_dir: 사이클 파일들이 있는 디렉토리
        cycle_type: 사이클 타입 ("normal" 또는 "abnormal")
        add_cycle_info: 사이클 정보 추가 여부
    """
    
    if not cycle_dir.exists():
        print(f"⚠️ 디렉토리가 존재하지 않습니다: {cycle_dir}")
        return None
    
    # CSV 파일 목록 가져오기
    csv_files = list(cycle_dir.glob("*.csv"))
    
    if not csv_files:
        print(f"⚠️ CSV 파일이 없습니다: {cycle_dir}")
        return None
    
    print(f"   찾은 파일 수: {len(csv_files)}")
    
    combined_data = []
    
    for i, csv_file in enumerate(sorted(csv_files)):
        try:
            # 파일명에서 사이클 정보 추출
            cycle_info = extract_cycle_info(csv_file.name)
            
            # CSV 파일 읽기
            df = pd.read_csv(csv_file)
            
            if add_cycle_info and cycle_info:
                # 사이클 정보 컬럼 추가
                df['cycle_id'] = cycle_info['cycle_id']
                df['cycle_duration'] = cycle_info['duration']
                df['cycle_type'] = cycle_type
                df['cycle_sequence'] = range(len(df))  # 사이클 내 순서
            
            combined_data.append(df)
            
            # 진행상황 (50개마다)
            if (i + 1) % 50 == 0:
                print(f"   처리 중: {i+1}/{len(csv_files)} 파일")
                
        except Exception as e:
            print(f"⚠️ 파일 읽기 오류: {csv_file.name} - {e}")
            continue
    
    if not combined_data:
        print(f"⚠️ 읽을 수 있는 파일이 없습니다: {cycle_dir}")
        return None
    
    # 모든 데이터 합치기
    combined_df = pd.concat(combined_data, ignore_index=True)
    
    # Time 컬럼이 있으면 datetime으로 변환
    if 'Time' in combined_df.columns:
        combined_df['Time'] = pd.to_datetime(combined_df['Time'], errors='coerce')
    
    print(f"   ✅ 완료: {len(combined_df):,} 행, {len(csv_files)} 사이클")
    
    return combined_df

def extract_cycle_info(filename):
    """
    파일명에서 사이클 정보 추출
    예: cycle_0001_00172s_normal.csv -> {'cycle_id': 1, 'duration': 172}
    """
    
    pattern = r'cycle_(\d+)_(\d+)s_\w+\.csv'
    match = re.match(pattern, filename)
    
    if match:
        return {
            'cycle_id': int(match.group(1)),
            'duration': int(match.group(2))
        }
    
    return None

def combine_all_cycles(normal_df, abnormal_df):
    """정상과 비정상 사이클을 모두 합치기"""
    
    if normal_df is None and abnormal_df is None:
        return None
    elif normal_df is None:
        return abnormal_df
    elif abnormal_df is None:
        return normal_df
    
    # 두 데이터프레임 합치기
    all_df = pd.concat([normal_df, abnormal_df], ignore_index=True)
    
    # 사이클 ID 순으로 정렬
    if 'cycle_id' in all_df.columns:
        all_df = all_df.sort_values(['cycle_id', 'cycle_sequence']).reset_index(drop=True)
    
    return all_df

def analyze_combined_data(data_dir="../data"):
    """합쳐진 데이터 분석"""
    
    data_path = Path(data_dir)
    
    print("\n" + "="*60)
    print("📈 합쳐진 데이터 분석")
    print("="*60)
    
    files_to_analyze = [
        ("normal_cycles_combined.csv", "정상 사이클"),
        ("abnormal_cycles_combined.csv", "비정상 사이클"),
        ("all_cycles_combined.csv", "전체 사이클")
    ]
    
    for filename, label in files_to_analyze:
        filepath = data_path / filename
        
        if not filepath.exists():
            print(f"⚠️ {label} 파일이 없습니다: {filename}")
            continue
        
        print(f"\n📊 {label} 분석:")
        df = pd.read_csv(filepath)
        
        print(f"   총 행 수: {len(df):,}")
        print(f"   컬럼 수: {len(df.columns)}")
        print(f"   컬럼: {list(df.columns)}")
        
        if 'cycle_id' in df.columns:
            unique_cycles = df['cycle_id'].nunique()
            avg_cycle_length = df.groupby('cycle_id').size().mean()
            print(f"   사이클 수: {unique_cycles:,}")
            print(f"   평균 사이클 길이: {avg_cycle_length:.1f} 행")
        
        if 'cycle_duration' in df.columns:
            durations = df.groupby('cycle_id')['cycle_duration'].first()
            print(f"   평균 사이클 시간: {durations.mean():.1f}초")
            print(f"   사이클 시간 범위: {durations.min()}-{durations.max()}초")
        
        # 메모리 사용량
        memory_mb = df.memory_usage(deep=True).sum() / 1024 / 1024
        print(f"   메모리 사용량: {memory_mb:.1f} MB")

if __name__ == "__main__":
    # 사이클 합치기 실행
    normal_df, abnormal_df, all_df = combine_cycles()
    
    # 합쳐진 데이터 분석
    analyze_combined_data()
    
    print("\n✨ 모든 작업이 완료되었습니다!")
    print("\n📁 생성된 파일들:")
    print("  • normal_cycles_combined.csv - 모든 정상 사이클")
    print("  • abnormal_cycles_combined.csv - 모든 비정상 사이클") 
    print("  • all_cycles_combined.csv - 전체 사이클 (정상+비정상)")
    print("\n💡 이제 이 파일들을 머신러닝 학습에 사용할 수 있습니다!")