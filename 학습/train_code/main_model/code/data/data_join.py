import pandas as pd
import numpy as np
from datetime import datetime
import os


def analyze_csv_files(temp_file, pressure_file):
    """CSV 파일들을 분석하여 기본 정보 출력"""

    print("🔍 CSV 파일 분석 중...")
    print("=" * 60)

    # 온도 파일 분석
    print(f"📊 온도 파일 분석: {temp_file}")
    try:
        temp_df = pd.read_csv(temp_file)
        print(f"   📋 컬럼: {list(temp_df.columns)}")
        print(f"   📏 행 수: {len(temp_df):,}")
        print(f"   📅 Time 샘플: {temp_df['Time'].head(3).tolist()}")

        if '상열판 설정온도' in temp_df.columns:
            temp_values = temp_df['상열판 설정온도'].value_counts()
            print(f"   🌡️ 온도 분포: {dict(temp_values)}")

    except Exception as e:
        print(f"   ❌ 오류: {e}")
        return None, None

    print()

    # 유압 파일 분석
    print(f"📊 유압 파일 분석: {pressure_file}")
    try:
        pressure_df = pd.read_csv(pressure_file)
        print(f"   📋 컬럼: {list(pressure_df.columns)}")
        print(f"   📏 행 수: {len(pressure_df):,}")
        print(f"   📅 Time 샘플: {pressure_df['Time'].head(3).tolist()}")

        if '유압 압력' in pressure_df.columns:
            pressure_stats = pressure_df['유압 압력'].describe()
            print(
                f"   💧 유압 통계: 평균 {pressure_stats['mean']:.1f}, 범위 {pressure_stats['min']:.0f}~{pressure_stats['max']:.0f}")

        if '진공도' in pressure_df.columns:
            vacuum_stats = pressure_df['진공도'].describe()
            print(
                f"   🌪️ 진공도 통계: 평균 {vacuum_stats['mean']:.1f}, 범위 {vacuum_stats['min']:.0f}~{vacuum_stats['max']:.0f}")

    except Exception as e:
        print(f"   ❌ 오류: {e}")
        return None, None

    return temp_df, pressure_df


def preprocess_time_columns(df, file_name):
    """Time 컬럼 전처리"""

    print(f"⏰ {file_name} Time 컬럼 전처리 중...")

    # Time 컬럼을 datetime으로 변환
    try:
        # 다양한 시간 형식 시도
        df['Time'] = pd.to_datetime(df['Time'], errors='coerce')

        # 변환 실패한 행 확인
        null_time_count = df['Time'].isnull().sum()
        if null_time_count > 0:
            print(f"   ⚠️ 변환 실패한 Time 값: {null_time_count}개")
            # 실패한 샘플 출력
            failed_samples = df[df['Time'].isnull()]['Time'].head(3)
            print(f"   예시: {failed_samples.tolist()}")

        # 성공한 시간 범위 확인
        if not df['Time'].isnull().all():
            min_time = df['Time'].min()
            max_time = df['Time'].max()
            print(f"   📅 시간 범위: {min_time} ~ {max_time}")
            print(f"   ⏱️ 총 기간: {max_time - min_time}")

        return df

    except Exception as e:
        print(f"   ❌ Time 변환 실패: {e}")
        return df


def join_csv_files(temp_file, pressure_file, output_file=None, join_type='inner'):
    """
    두 CSV 파일을 Time 기준으로 조인

    Args:
        temp_file (str): 온도 데이터 파일 경로
        pressure_file (str): 유압/진공도 데이터 파일 경로
        output_file (str): 출력 파일 경로 (None이면 자동 생성)
        join_type (str): 조인 타입 ('inner', 'outer', 'left', 'right')

    Returns:
        pd.DataFrame: 조인된 데이터프레임
    """

    print("🔗 CSV 파일 조인 작업 시작")
    print("=" * 60)

    # 1. 파일 분석
    temp_df, pressure_df = analyze_csv_files(temp_file, pressure_file)
    if temp_df is None or pressure_df is None:
        print("❌ 파일 로딩 실패")
        return None

    print("\n" + "=" * 60)

    # 2. Time 컬럼 전처리
    temp_df = preprocess_time_columns(temp_df, "온도 파일")
    pressure_df = preprocess_time_columns(pressure_df, "유압 파일")

    # 3. 결측값 제거
    print(f"\n🧹 데이터 정리 중...")

    # Time이 null인 행 제거
    temp_before = len(temp_df)
    temp_df = temp_df.dropna(subset=['Time'])
    temp_after = len(temp_df)
    if temp_before != temp_after:
        print(f"   온도 파일: {temp_before - temp_after}개 행 제거 (Time null)")

    pressure_before = len(pressure_df)
    pressure_df = pressure_df.dropna(subset=['Time'])
    pressure_after = len(pressure_df)
    if pressure_before != pressure_after:
        print(f"   유압 파일: {pressure_before - pressure_after}개 행 제거 (Time null)")

    # 4. 컬럼명 정리 및 선택
    print(f"\n📝 컬럼 정리 중...")

    # 온도 파일에서 필요한 컬럼만 선택
    temp_columns = ['Time', '상열판 설정온도']
    temp_df_clean = temp_df[temp_columns].copy()
    print(f"   온도 파일 선택된 컬럼: {temp_columns}")

    # 유압 파일에서 필요한 컬럼만 선택 (컬럼명 정리)
    pressure_df_clean = pressure_df[['Time', '진공도', '유압 압력']].copy()
    pressure_df_clean = pressure_df_clean.rename(columns={'유압 압력': '유압'})
    print(f"   유압 파일 선택된 컬럼: ['Time', '진공도', '유압'] (유압 압력 → 유압)")

    # 5. 중복 시간 처리
    print(f"\n🔄 중복 시간 처리 중...")

    # 온도 파일 중복 확인
    temp_duplicates = temp_df_clean['Time'].duplicated().sum()
    if temp_duplicates > 0:
        print(f"   온도 파일 중복 시간: {temp_duplicates}개 → 첫 번째 값 유지")
        temp_df_clean = temp_df_clean.drop_duplicates(subset=['Time'], keep='first')

    # 유압 파일 중복 확인
    pressure_duplicates = pressure_df_clean['Time'].duplicated().sum()
    if pressure_duplicates > 0:
        print(f"   유압 파일 중복 시간: {pressure_duplicates}개 → 첫 번째 값 유지")
        pressure_df_clean = pressure_df_clean.drop_duplicates(subset=['Time'], keep='first')

    # 6. 조인 수행
    print(f"\n🔗 조인 수행 중 ({join_type} join)...")

    # Time을 기준으로 조인
    joined_df = pd.merge(
        temp_df_clean,
        pressure_df_clean,
        on='Time',
        how=join_type,
        suffixes=('_temp', '_pressure')
    )

    # 컬럼 순서 조정: Time, 상열판 설정온도, 진공도, 유압
    column_order = ['Time', '상열판 설정온도', '진공도', '유압']
    joined_df = joined_df[column_order]

    # 7. 조인 결과 분석
    print(f"\n📊 조인 결과 분석:")
    print(f"   온도 파일 행 수: {len(temp_df_clean):,}")
    print(f"   유압 파일 행 수: {len(pressure_df_clean):,}")
    print(f"   조인 결과 행 수: {len(joined_df):,}")

    # 조인 효율성 계산
    join_efficiency = len(joined_df) / max(len(temp_df_clean), len(pressure_df_clean)) * 100
    print(f"   조인 효율성: {join_efficiency:.1f}%")

    # 결측값 확인
    missing_info = joined_df.isnull().sum()
    if missing_info.sum() > 0:
        print(f"   조인 후 결측값:")
        for col, missing_count in missing_info.items():
            if missing_count > 0:
                print(f"     {col}: {missing_count}개")

    # 8. 최종 데이터 통계
    print(f"\n📈 최종 데이터 통계:")
    print(f"   시간 범위: {joined_df['Time'].min()} ~ {joined_df['Time'].max()}")

    if '상열판 설정온도' in joined_df.columns:
        temp_dist = joined_df['상열판 설정온도'].value_counts().sort_index()
        print(f"   온도 분포: {dict(temp_dist)}")

    for col in ['진공도', '유압']:
        if col in joined_df.columns:
            stats = joined_df[col].describe()
            print(f"   {col}: 평균 {stats['mean']:.1f}, 범위 {stats['min']:.0f}~{stats['max']:.0f}")

    # 9. 파일 저장
    if output_file is None:
        output_file = f"joined_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    try:
        joined_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n💾 조인 결과 저장: {output_file}")
        print(f"   파일 크기: {os.path.getsize(output_file) / 1024 / 1024:.2f} MB")
    except Exception as e:
        print(f"\n❌ 파일 저장 실패: {e}")

    return joined_df


def analyze_time_alignment(temp_file, pressure_file):
    """두 파일의 시간 정렬 상태 분석"""

    print("🕐 시간 정렬 분석 중...")

    try:
        # 파일 로드
        temp_df = pd.read_csv(temp_file)
        pressure_df = pd.read_csv(pressure_file)

        # Time 컬럼 변환
        temp_df['Time'] = pd.to_datetime(temp_df['Time'])
        pressure_df['Time'] = pd.to_datetime(pressure_df['Time'])

        # 시간 범위 비교
        temp_min, temp_max = temp_df['Time'].min(), temp_df['Time'].max()
        pressure_min, pressure_max = pressure_df['Time'].min(), pressure_df['Time'].max()

        print(f"📅 시간 범위 비교:")
        print(f"   온도 파일: {temp_min} ~ {temp_max}")
        print(f"   유압 파일: {pressure_min} ~ {pressure_max}")

        # 겹치는 시간 범위
        overlap_start = max(temp_min, pressure_min)
        overlap_end = min(temp_max, pressure_max)

        if overlap_start <= overlap_end:
            print(f"   겹치는 구간: {overlap_start} ~ {overlap_end}")
            overlap_duration = overlap_end - overlap_start
            print(f"   겹치는 기간: {overlap_duration}")
        else:
            print(f"   ⚠️ 시간 범위가 겹치지 않습니다!")

        # 공통 시간 포인트 확인
        common_times = set(temp_df['Time']) & set(pressure_df['Time'])
        print(f"   정확히 일치하는 시간: {len(common_times)}개")

        # 시간 간격 분석
        temp_intervals = temp_df['Time'].diff().dropna()
        pressure_intervals = pressure_df['Time'].diff().dropna()

        print(f"📊 시간 간격 분석:")
        print(f"   온도 파일 평균 간격: {temp_intervals.mean()}")
        print(f"   유압 파일 평균 간격: {pressure_intervals.mean()}")

    except Exception as e:
        print(f"❌ 시간 정렬 분석 실패: {e}")


def main():
    """메인 실행 함수"""

    print("🔗 CSV 파일 조인 도구")
    print("=" * 60)

    # 파일 경로 설정 (실제 파일명으로 수정하세요)
    temp_file = "../data/test_data/상열판 온도-data-as-joinbyfield-2025-07-01 17_33_11.csv"
    pressure_file = "../data/test_data/유압_진동-data-as-joinbyfield-2025-07-01 17_34_59.csv"
    output_file = "../data/test_data/온도_유압_진공도_조인2.csv"

    print(f"📂 입력 파일:")
    print(f"   온도 파일: {temp_file}")
    print(f"   유압 파일: {pressure_file}")
    print(f"📤 출력 파일: {output_file}")

    # 파일 존재 확인
    if not os.path.exists(temp_file):
        print(f"❌ 온도 파일을 찾을 수 없습니다: {temp_file}")
        return

    if not os.path.exists(pressure_file):
        print(f"❌ 유압 파일을 찾을 수 없습니다: {pressure_file}")
        return

    print()

    # 시간 정렬 분석 (선택사항)
    analyze_time_alignment(temp_file, pressure_file)

    print("\n" + "=" * 60)

    # 조인 수행
    joined_df = join_csv_files(
        temp_file=temp_file,
        pressure_file=pressure_file,
        output_file=output_file,
        join_type='inner'  # 'inner', 'outer', 'left', 'right' 중 선택
    )

    if joined_df is not None:
        print(f"\n🎉 조인 완료!")
        print(f"   최종 데이터: {len(joined_df):,}행 x {len(joined_df.columns)}열")
        print(f"   컬럼: {list(joined_df.columns)}")

        # 샘플 데이터 출력
        print(f"\n📋 샘플 데이터 (첫 5행):")
        print(joined_df.head().to_string(index=False))
    else:
        print(f"\n❌ 조인 실패!")


# 간단한 사용 예시
def simple_join_example():
    """간단한 조인 예시"""

    # 파일명만 수정하고 실행
    result = join_csv_files(
        temp_file="../data/test_data/상열판 온도-data-as-joinbyfield-2025-07-01 17_30_35.csv",
        pressure_file="../data/test_data/유압_진동-data-as-joinbyfield-2025-07-01 17_31_15.csv",
        output_file="../data/상열판 온도0625~0630_1.csv"
    )

    return result


if __name__ == "__main__":
    # 전체 분석 및 조인 실행
    main()

    # 또는 간단한 조인만 실행하려면:
    # simple_join_example()