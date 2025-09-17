import pandas as pd
import numpy as np

def filter_complete_cycles(input_file, output_file):
    """
    완전한 패턴을 가진 사이클만 필터링하여 새로운 CSV 파일로 저장
    
    완전한 패턴의 조건:
    1. "작업시작" 이벤트로 시작
    2. cycle_sequence가 0부터 시작
    3. 실제 데이터 길이가 cycle_duration과 일치 (±2초 오차 허용)
    4. 센서 값들이 정상 범위 내에 있음
    5. 결측값(null)이 없음
    """
    
    print("CSV 파일 읽는 중...")
    df = pd.read_csv(input_file)
    
    print(f"원본 데이터: {len(df):,}행")
    print(f"고유 사이클 수: {df['cycle_id'].nunique():,}개")
    
    # 사이클별로 그룹화
    cycle_groups = df.groupby('cycle_id')
    
    complete_cycles = []
    analysis_results = []
    
    print("사이클 분석 중...")
    
    for cycle_id, cycle_data in cycle_groups:
        # 기본 정보
        first_row = cycle_data.iloc[0]
        actual_length = len(cycle_data)
        expected_duration = first_row['cycle_duration']
        
        # 완전성 검사
        starts_with_work_start = first_row['event'] == '작업시작'
        starts_with_zero_sequence = first_row['cycle_sequence'] == 0
        length_match = abs(actual_length - expected_duration) <= 2
        
        # 결측값 검사
        has_null_values = cycle_data[['UpperPlateSetTemperature', 'VacuumLevel', 'Hydraulics']].isnull().any().any()
        
        # 센서 값 범위 검사
        temp_normal = True
        sensor_normal = True
        
        if not has_null_values:
            # 온도가 230±10도 범위 내인지 확인
            temp_normal = ((cycle_data['UpperPlateSetTemperature'] >= 220) & 
                          (cycle_data['UpperPlateSetTemperature'] <= 240)).all()
            
            # 진공도와 유압이 정상 범위 내인지 확인
            vacuum_normal = ((cycle_data['VacuumLevel'] >= 0) & 
                           (cycle_data['VacuumLevel'] <= 800)).all()
            hydraulic_normal = ((cycle_data['Hydraulics'] >= 0) & 
                              (cycle_data['Hydraulics'] <= 200)).all()
            sensor_normal = vacuum_normal and hydraulic_normal
        
        # 모든 조건을 만족하는지 확인
        is_complete = (starts_with_work_start and 
                      starts_with_zero_sequence and 
                      length_match and 
                      not has_null_values and 
                      temp_normal and 
                      sensor_normal)
        
        # 분석 결과 저장
        analysis_results.append({
            'cycle_id': cycle_id,
            'starts_with_work_start': starts_with_work_start,
            'starts_with_zero_sequence': starts_with_zero_sequence,
            'length_match': length_match,
            'actual_length': actual_length,
            'expected_duration': expected_duration,
            'has_null_values': has_null_values,
            'temp_normal': temp_normal,
            'sensor_normal': sensor_normal,
            'is_complete': is_complete,
            'start_time': first_row['Time'],
            'end_time': cycle_data.iloc[-1]['Time']
        })
        
        if is_complete:
            complete_cycles.append(cycle_id)
    
    print(f"\n분석 완료!")
    print(f"완전한 패턴을 가진 사이클: {len(complete_cycles):,}개 / {len(analysis_results):,}개")
    
    # 실패 원인 분석
    analysis_df = pd.DataFrame(analysis_results)
    print(f"\n실패 원인 분석:")
    print(f"- 작업시작으로 시작하지 않음: {(~analysis_df['starts_with_work_start']).sum():,}개")
    print(f"- 시퀀스 0으로 시작하지 않음: {(~analysis_df['starts_with_zero_sequence']).sum():,}개")
    print(f"- 길이 불일치: {(~analysis_df['length_match']).sum():,}개")
    print(f"- 결측값 존재: {analysis_df['has_null_values'].sum():,}개")
    print(f"- 온도 이상: {(~analysis_df['temp_normal']).sum():,}개")
    print(f"- 센서값 이상: {(~analysis_df['sensor_normal']).sum():,}개")
    
    if len(complete_cycles) > 0:
        # 완전한 패턴을 가진 사이클의 데이터만 필터링
        print(f"\n완전한 패턴 사이클 데이터 추출 중...")
        complete_data = df[df['cycle_id'].isin(complete_cycles)].copy()
        
        # 시간순으로 정렬
        complete_data = complete_data.sort_values(['cycle_id', 'cycle_sequence'])
        
        print(f"필터링된 데이터: {len(complete_data):,}행")
        
        # 새로운 CSV 파일로 저장
        complete_data.to_csv(output_file, index=False, encoding='utf-8')
        print(f"결과 파일 저장 완료: {output_file}")
        
        # 완전한 사이클 ID 목록도 저장
        cycle_list_file = output_file.replace('.csv', '_cycle_ids.txt')
        with open(cycle_list_file, 'w') as f:
            f.write("완전한 패턴을 가진 사이클 ID 목록:\n")
            for cycle_id in sorted(complete_cycles):
                f.write(f"{cycle_id}\n")
        print(f"사이클 ID 목록 저장: {cycle_list_file}")
        
        # 샘플 데이터 출력
        print(f"\n샘플 데이터 (첫 5행):")
        print(complete_data.head())
        
        return complete_data, complete_cycles, analysis_df
    else:
        print("완전한 패턴을 가진 사이클이 없습니다.")
        print("조건을 완화해서 다시 시도해보세요.")
        return None, [], analysis_df

def filter_with_relaxed_conditions(input_file, output_file):
    """
    완화된 조건으로 사이클 필터링
    """
    print("완화된 조건으로 필터링 시작...")
    
    df = pd.read_csv(input_file)
    cycle_groups = df.groupby('cycle_id')
    
    relaxed_complete_cycles = []
    
    for cycle_id, cycle_data in cycle_groups:
        first_row = cycle_data.iloc[0]
        actual_length = len(cycle_data)
        expected_duration = first_row['cycle_duration']
        
        # 완화된 조건
        starts_with_work_start = first_row['event'] == '작업시작'
        starts_with_zero_sequence = first_row['cycle_sequence'] == 0
        length_reasonable = abs(actual_length - expected_duration) <= 5  # 5초 오차 허용
        
        # 결측값이 10% 미만인지 확인
        null_ratio = cycle_data[['UpperPlateSetTemperature', 'VacuumLevel', 'Hydraulics']].isnull().sum().sum() / (len(cycle_data) * 3)
        few_null_values = null_ratio < 0.1
        
        if (starts_with_work_start and 
            starts_with_zero_sequence and 
            length_reasonable and 
            few_null_values):
            relaxed_complete_cycles.append(cycle_id)
    
    print(f"완화된 조건으로 찾은 사이클: {len(relaxed_complete_cycles):,}개")
    
    if len(relaxed_complete_cycles) > 0:
        relaxed_data = df[df['cycle_id'].isin(relaxed_complete_cycles)].copy()
        relaxed_data = relaxed_data.sort_values(['cycle_id', 'cycle_sequence'])
        
        relaxed_output = output_file.replace('.csv', '_relaxed.csv')
        relaxed_data.to_csv(relaxed_output, index=False, encoding='utf-8')
        print(f"완화된 조건 결과 저장: {relaxed_output}")
        
        return relaxed_data, relaxed_complete_cycles
    
    return None, []

# 실행 예제
if __name__ == "__main__":
    input_file = "../data/normal_cycles_combined.csv"
    output_file = "../data/complete_cycles_filtered.csv"
    
    try:
        # 엄격한 조건으로 필터링
        complete_data, complete_cycles, analysis = filter_complete_cycles(input_file, output_file)
        
        # 완전한 사이클이 없으면 완화된 조건으로 시도
        if len(complete_cycles) == 0:
            print("\n엄격한 조건으로는 완전한 사이클을 찾을 수 없습니다.")
            print("완화된 조건으로 다시 시도합니다...")
            relaxed_data, relaxed_cycles = filter_with_relaxed_conditions(input_file, output_file)
            
            if len(relaxed_cycles) > 0:
                print(f"완화된 조건으로 {len(relaxed_cycles)}개 사이클을 찾았습니다.")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        print("파일 경로와 파일명을 확인해주세요.")