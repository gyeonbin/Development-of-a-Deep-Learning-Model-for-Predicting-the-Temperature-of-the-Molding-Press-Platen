import pandas as pd
import numpy as np


def filter_temperature_data(input_csv_path, output_csv_path=None):
    """
    설정온도가 220도, 230도가 아닌 행들을 제외하는 함수

    Args:
        input_csv_path (str): 입력 CSV 파일 경로
        output_csv_path (str): 출력 CSV 파일 경로 (None이면 원본 파일명에 _filtered 추가)

    Returns:
        pd.DataFrame: 필터링된 데이터프레임
    """

    print(f"📂 CSV 파일 로딩 중: {input_csv_path}")

    try:
        # CSV 파일 읽기
        df = pd.read_csv(input_csv_path)

        print(f"✅ 원본 데이터 로딩 완료")
        print(f"   📊 총 행 수: {len(df):,}")
        print(f"   📋 컬럼: {list(df.columns)}")

        # 데이터 타입 확인
        print(f"\n🔍 '상열판 설정온도' 컬럼 분석:")
        print(f"   데이터 타입: {df['상열판 설정온도'].dtype}")

        # 고유값 확인
        unique_temps = df['상열판 설정온도'].value_counts().sort_index()
        print(f"   고유 온도값: {dict(unique_temps)}")

        # 결측값 확인
        missing_count = df['상열판 설정온도'].isnull().sum()
        if missing_count > 0:
            print(f"   ⚠️ 결측값: {missing_count}개")

        # 필터링 전 통계
        total_before = len(df)
        valid_temps = [220, 230]

        print(f"\n🎯 필터링 조건: 설정온도가 {valid_temps}인 행만 유지")

        # 유효한 온도값만 필터링
        filtered_df = df[df['상열판 설정온도'].isin(valid_temps)].copy()

        # 필터링 결과 분석
        total_after = len(filtered_df)
        removed_count = total_before - total_after

        print(f"\n📊 필터링 결과:")
        print(f"   원본 데이터: {total_before:,} 행")
        print(f"   필터링 후: {total_after:,} 행")
        print(f"   제거된 행: {removed_count:,} 행 ({removed_count / total_before * 100:.2f}%)")

        # 필터링 후 온도 분포
        if total_after > 0:
            filtered_temps = filtered_df['상열판 설정온도'].value_counts().sort_index()
            print(f"\n✅ 필터링 후 온도 분포:")
            for temp, count in filtered_temps.items():
                print(f"   {temp}°C: {count:,}개 ({count / total_after * 100:.1f}%)")
        else:
            print("❌ 필터링 후 데이터가 없습니다!")
            return None

        # 출력 파일 경로 설정
        if output_csv_path is None:
            # 원본 파일명에 _filtered 추가
            import os
            base_name = os.path.splitext(input_csv_path)[0]
            extension = os.path.splitext(input_csv_path)[1]
            output_csv_path = f"{base_name}_filtered{extension}"

        # 필터링된 데이터 저장
        filtered_df.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
        print(f"\n💾 필터링된 데이터 저장: {output_csv_path}")

        # 추가 검증
        print(f"\n🔍 저장된 파일 검증:")
        verification_df = pd.read_csv(output_csv_path)
        verification_temps = verification_df['상열판 설정온도'].unique()
        print(f"   저장된 파일의 온도값: {sorted(verification_temps)}")

        return filtered_df

    except FileNotFoundError:
        print(f"❌ 파일을 찾을 수 없습니다: {input_csv_path}")
        return None
    except KeyError:
        print(f"❌ '상열판 설정온도' 컬럼을 찾을 수 없습니다.")
        print(f"   사용 가능한 컬럼: {list(df.columns)}")
        return None
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        return None


def analyze_removed_data(input_csv_path):
    """
    제거될 데이터 상세 분석 (실제 필터링 전 미리보기)

    Args:
        input_csv_path (str): 입력 CSV 파일 경로
    """

    print(f"🔍 제거될 데이터 분석 중...")

    try:
        df = pd.read_csv(input_csv_path)

        # 모든 온도값과 개수
        all_temps = df['상열판 설정온도'].value_counts().sort_index()
        print(f"\n📊 전체 온도값 분포:")
        for temp, count in all_temps.items():
            print(f"   {temp}°C: {count:,}개")

        # 220, 230이 아닌 값들 찾기
        valid_temps = [220, 230]
        invalid_mask = ~df['상열판 설정온도'].isin(valid_temps)
        invalid_data = df[invalid_mask]

        if len(invalid_data) > 0:
            print(f"\n⚠️ 제거될 데이터:")
            invalid_temps = invalid_data['상열판 설정온도'].value_counts().sort_index()
            for temp, count in invalid_temps.items():
                print(f"   {temp}°C: {count:,}개")

            # 샘플 데이터 보기
            print(f"\n📋 제거될 데이터 샘플 (첫 5개):")
            print(invalid_data.head().to_string(index=False))
        else:
            print(f"\n✅ 제거될 데이터가 없습니다! 모든 데이터가 220°C 또는 230°C입니다.")

    except Exception as e:
        print(f"❌ 분석 오류: {e}")


# 메인 실행 함수
def main():
    """메인 실행 함수"""

    print("🌡️ 온도 데이터 필터링 도구")
    print("=" * 50)

    # 파일 경로 설정 (수정하세요)
    input_file = "../data/test_data/온도_유압_진공도_조인2.csv"  # 실제 파일 경로로 변경
    output_file = "../data/test_data/test2.csv"  # 원하는 출력 파일명

    # 1. 제거될 데이터 미리 분석
    print("🔍 1단계: 제거될 데이터 분석")
    analyze_removed_data(input_file)

    print("\n" + "=" * 50)

    # 2. 실제 필터링 실행
    print("🎯 2단계: 데이터 필터링 실행")
    filtered_df = filter_temperature_data(input_file, output_file)

    if filtered_df is not None:
        print(f"\n🎉 필터링 완료!")
        print(f"   입력: {input_file}")
        print(f"   출력: {output_file}")
        print(f"   최종 데이터: {len(filtered_df):,}행")
    else:
        print(f"\n❌ 필터링 실패!")


# 간단한 사용 예시
def simple_filter_example():
    """간단한 사용 예시"""

    # 한 줄로 필터링 (기본 출력 파일명 사용)
    filtered_data = filter_temperature_data("0630.csv")

    # 또는 출력 파일명 지정
    # filtered_data = filter_temperature_data("0630.csv", "clean_data.csv")

    return filtered_data


if __name__ == "__main__":
    # 전체 분석 및 필터링 실행
    main()

    # 또는 간단한 필터링만 실행하려면:
    # simple_filter_example()