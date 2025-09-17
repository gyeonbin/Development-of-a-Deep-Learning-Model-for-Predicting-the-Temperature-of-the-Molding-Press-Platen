import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import os


# ===============================
# 단방향 LSTM 모델 클래스 (훈련 코드와 동일)
# ===============================
class UnidirectionalLSTM(nn.Module):
    """단방향 LSTM 모델 - 실시간 예측에 적합"""

    def __init__(self, input_size=2, hidden_size=64, num_layers=2, dropout=0.2):
        super(UnidirectionalLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # 단방향 LSTM 레이어
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=False  # 단방향으로 변경!
        )

        # 3개의 Fully Connected 레이어 (단방향이므로 hidden_size 사용)
        self.fc1 = nn.Linear(hidden_size, 32)  # *2 제거 (단방향)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 16)
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(16, 1)

        # 활성화 함수
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]  # 마지막 시간 단계만 사용

        out = self.relu(self.fc1(lstm_out))
        out = self.dropout1(out)
        out = self.relu(self.fc2(out))
        out = self.dropout2(out)
        out = self.sigmoid(self.fc3(out))

        return out


# ===============================
# 안전한 모델 로딩 (단방향 LSTM용)
# ===============================
def load_model_safely():
    model_dir = "../models/"
    model_path = os.path.join(model_dir, "model2.pth")

    try:
        print(f"📦 단방향 LSTM 모델 로딩 중: {model_path}")

        # PyTorch 2.6+ 호환 로딩
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

        print("✅ 체크포인트 로딩 성공")
        print(f"📋 사용 가능한 키: {list(checkpoint.keys())}")

        # 설정 로드
        config = checkpoint['model_config']
        scaler = checkpoint['scaler']

        # 클래스 가중치 정보도 로드 (있는 경우)
        class_weights = checkpoint.get('class_weights', None)
        pos_weight = checkpoint.get('pos_weight', None)

        print(f"📊 모델 설정: {config}")
        if class_weights is not None:
            print(f"⚖️ 클래스 가중치: {class_weights}")

        # 단방향 LSTM 모델 생성
        model = UnidirectionalLSTM(
            input_size=config['input_size'],
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        )

        # state_dict 로딩
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        print("✅ 단방향 LSTM 모델 로딩 완료!")

        return model, scaler, config, class_weights

    except Exception as e:
        print(f"❌ 모델 로딩 실패: {e}")
        print("다음을 확인해주세요:")
        print("1. 모델 파일이 존재하는지 확인")
        print("2. 단방향 LSTM 모델로 훈련된 파일인지 확인")
        print("3. 파일 경로가 올바른지 확인")
        return None, None, None, None


# ===============================
# 데이터 전처리 (훈련 코드 방식)
# ===============================
def preprocess_test_data(csv_path):
    print(f"📊 테스트 데이터 로딩: {csv_path}")

    # CSV 로드
    test_df = pd.read_csv(csv_path)

    print(f"원본 컬럼: {list(test_df.columns)}")
    print(f"데이터 크기: {test_df.shape}")

    # 올바른 컬럼명 매핑 (훈련 코드와 동일)
    column_mapping = {
        "상열판 설정온도": "UpperPlateSetTemperature",
        "진공도": "VacuumLevel",
        "유압": "Hydraulics"  # HydraulicPressure가 아님!
    }

    test_df = test_df.rename(columns=column_mapping)
    print(f"매핑 후 컬럼: {list(test_df.columns)}")

    # 필수 컬럼 확인
    required_cols = ["VacuumLevel", "Hydraulics"]
    missing_cols = [col for col in required_cols if col not in test_df.columns]

    if missing_cols:
        raise ValueError(f"필수 컬럼이 없습니다: {missing_cols}")

    # 데이터 타입 변환 및 결측값 처리
    for col in required_cols:
        test_df[col] = pd.to_numeric(test_df[col], errors='coerce')

    if "UpperPlateSetTemperature" in test_df.columns:
        test_df["UpperPlateSetTemperature"] = pd.to_numeric(test_df["UpperPlateSetTemperature"], errors='coerce')
        # null 값을 230으로 채우기 (훈련 코드 방식) - pandas 경고 해결
        test_df["UpperPlateSetTemperature"] = test_df["UpperPlateSetTemperature"].fillna(230)

    # 결측값 제거
    test_df = test_df.dropna(subset=required_cols)

    # 0값을 양수 최소값으로 대체 (센서 오류 처리)
    for col in required_cols:
        zero_mask = test_df[col] == 0
        if zero_mask.any():
            min_positive = test_df[test_df[col] > 0][col].min()
            test_df.loc[zero_mask, col] = min_positive
            print(f"⚠️ {col} 컬럼의 0값 {zero_mask.sum()}개를 {min_positive:.2f}로 대체")

    print(f"전처리 후 데이터 크기: {test_df.shape}")

    # 데이터 통계 출력
    print(f"\n📈 데이터 통계:")
    for col in required_cols:
        print(f"  {col}: 평균 {test_df[col].mean():.2f}, 표준편차 {test_df[col].std():.2f}")
        print(f"    범위: {test_df[col].min():.2f} ~ {test_df[col].max():.2f}")

    if "UpperPlateSetTemperature" in test_df.columns:
        temp_dist = test_df["UpperPlateSetTemperature"].value_counts().sort_index()
        print(f"  온도 분포: {dict(temp_dist)}")

    return test_df


# ===============================
# 시퀀스 생성 (훈련 코드와 동일한 방식)
# ===============================
def create_sequences(test_df, scaler, sequence_length=10):
    print(f"🔄 시퀀스 생성 중 (길이: {sequence_length})...")

    # 시간 기반 사이클 구분 (훈련 코드 방식)
    if 'Time' in test_df.columns:
        print("⏰ Time 컬럼 기반 사이클 구분")
        test_df['Time'] = pd.to_datetime(test_df['Time'])
        test_df = test_df.sort_values('Time').reset_index(drop=True)
        test_df['time_diff'] = test_df['Time'].diff().dt.total_seconds()
        cycle_breaks = test_df['time_diff'] > 10  # 10초 이상 간격이면 새 사이클
        test_df['cycle_id'] = cycle_breaks.cumsum()
        test_df['cycle_sequence'] = test_df.groupby('cycle_id').cumcount()
    else:
        # Time 컬럼이 없는 경우 - 고정 길이로 구분
        print("📏 고정 길이 기반 사이클 구분")
        cycle_length = 170  # 훈련 데이터 평균 길이
        test_df['cycle_id'] = test_df.index // cycle_length
        test_df['cycle_sequence'] = test_df.index % cycle_length

    cycle_count = test_df['cycle_id'].nunique()
    avg_cycle_length = test_df.groupby('cycle_id').size().mean()
    print(f"생성된 사이클 수: {cycle_count}")
    print(f"평균 사이클 길이: {avg_cycle_length:.1f}")

    sequences = []
    targets = []
    indices = []

    # 사이클별 시퀀스 생성 (훈련 코드와 동일)
    valid_cycles = 0
    for cycle_id in test_df['cycle_id'].unique():
        cycle_data = test_df[test_df['cycle_id'] == cycle_id].sort_values('cycle_sequence')

        if len(cycle_data) <= sequence_length:
            print(f"⚠️ 사이클 {cycle_id}: 길이 {len(cycle_data)} < {sequence_length}, 스킵")
            continue

        valid_cycles += 1
        cycle_sequences = 0

        # 슬라이딩 윈도우: 과거 sequence_length 시점 → 현재 예측
        for i in range(sequence_length, len(cycle_data)):
            # 과거 데이터로 시퀀스 생성 (단방향에 적합)
            sequence = []
            for j in range(i - sequence_length, i):  # t-10 ~ t-1
                sequence.append([
                    cycle_data.iloc[j]['VacuumLevel'],
                    cycle_data.iloc[j]['Hydraulics']
                ])

            sequences.append(sequence)
            indices.append(cycle_data.iloc[i].name)  # 현재 시점(t)의 원본 인덱스
            cycle_sequences += 1

            # 타겟 (현재 시점 t의 온도 제어)
            if 'UpperPlateSetTemperature' in cycle_data.columns:
                temp = cycle_data.iloc[i]['UpperPlateSetTemperature']
                target = 1 if temp == 220 else 0  # 220도=1, 230도=0
                targets.append(target)

        if cycle_id < 5:  # 첫 5개 사이클 정보 출력
            print(f"  사이클 {cycle_id}: {len(cycle_data)}개 데이터 → {cycle_sequences}개 시퀀스")

    if len(sequences) == 0:
        raise ValueError("생성된 시퀀스가 없습니다. 데이터가 너무 짧거나 사이클 길이가 부족합니다.")

    print(f"✅ 유효 사이클: {valid_cycles}/{cycle_count}")

    # 정규화 (훈련 시 사용한 scaler 적용)
    sequences = np.array(sequences)
    print(f"🔄 정규화 적용 중... (시퀀스 shape: {sequences.shape})")

    sequences_reshaped = sequences.reshape(-1, 2)
    sequences_normalized = scaler.transform(sequences_reshaped)
    sequences_normalized = sequences_normalized.reshape(sequences.shape)

    print(f"✅ 총 {len(sequences)}개 시퀀스 생성 완료")

    if targets:
        target_220_count = sum(targets)
        target_230_count = len(targets) - target_220_count
        print(f"📊 타겟 분포:")
        print(f"  220도: {target_220_count}개 ({target_220_count / len(targets) * 100:.1f}%)")
        print(f"  230도: {target_230_count}개 ({target_230_count / len(targets) * 100:.1f}%)")

    return sequences_normalized, targets, indices


# ===============================
# 실시간 예측 시뮬레이션
# ===============================
def real_time_prediction_demo(model, scaler):
    """실시간 예측 데모"""
    print("\n🎮 실시간 예측 시뮬레이션 (단방향 LSTM)")
    print("종료하려면 'quit'를 입력하세요.")

    sequence_length = 10

    while True:
        try:
            vacuum_input = input("\n진공도 입력 (예: 724): ")
            if vacuum_input.lower() == 'quit':
                break

            hydraulics_input = input("유압 입력 (예: 75): ")
            if hydraulics_input.lower() == 'quit':
                break

            vacuum = float(vacuum_input)
            hydraulics = float(hydraulics_input)

            # 단순 시퀀스 생성 (현재 값으로 과거 시퀀스 채우기)
            sequence = np.array([[vacuum, hydraulics]] * sequence_length)
            sequence_normalized = scaler.transform(sequence.reshape(-1, 2)).reshape(1, sequence_length, 2)

            # 예측
            with torch.no_grad():
                sequence_tensor = torch.FloatTensor(sequence_normalized)
                probability = model(sequence_tensor).cpu().numpy()[0][0]

            should_control_220 = probability > 0.5
            target_temperature = 220 if should_control_220 else 230
            confidence = max(probability, 1 - probability)

            print(f"\n🔮 단방향 LSTM 예측 결과:")
            print(f"목표 온도: {target_temperature}°C")
            print(f"예측 확률: {probability:.4f}")
            print(f"신뢰도: {confidence * 100:.1f}%")

            if target_temperature == 220:
                print(f"⚠️ 온도 제어 실행: 230°C → 220°C (7초간)")
            else:
                print("✅ 현재 온도 유지: 230°C")

        except ValueError:
            print("❌ 올바른 숫자를 입력해주세요.")
        except KeyboardInterrupt:
            break

    print("\n👋 실시간 예측 시뮬레이션을 종료합니다.")


# ===============================
# 메인 실행 함수
# ===============================
def main():
    print("🌡️ 단방향 LSTM 상열판 온도 제어 모델 테스트")
    print("=" * 65)

    # 1. 단방향 LSTM 모델 로딩
    model, scaler, config, class_weights = load_model_safely()
    if model is None:
        print("❌ 모델 로딩 실패. 프로그램 종료.")
        return

    print(f"🏗️ 모델 아키텍처: 단방향 LSTM")
    print(f"📊 모델 파라미터: {sum(p.numel() for p in model.parameters()):,}개")

    # 2. 테스트 데이터 로딩
    csv_path = "../data/test_data/test1.csv"  # 실제 경로로 변경하세요

    try:
        test_df = preprocess_test_data(csv_path)
    except Exception as e:
        print(f"❌ 데이터 로딩 실패: {e}")
        return

    # 3. 시퀀스 생성
    try:
        X_sequences, y_targets, indices = create_sequences(test_df, scaler, sequence_length=10)
    except Exception as e:
        print(f"❌ 시퀀스 생성 실패: {e}")
        return

    # 4. 배치 예측 수행
    print("\n🔮 단방향 LSTM 예측 수행 중...")

    X_tensor = torch.tensor(X_sequences, dtype=torch.float32)
    batch_size = 64  # 메모리 효율을 위한 배치 처리

    all_probabilities = []

    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i + batch_size]
            batch_outputs = model(batch)
            all_probabilities.extend(batch_outputs.cpu().numpy().flatten())

    probabilities = np.array(all_probabilities)
    predictions = (probabilities > 0.5).astype(int)

    print(f"✅ 예측 완료: {len(predictions)}개 예측")

    # 5. 결과 분석
    print(f"\n📊 단방향 LSTM 예측 결과 분석:")
    pred_220_count = sum(predictions)
    pred_230_count = len(predictions) - pred_220_count

    print(f"예측 분포:")
    print(f"  220도 제어: {pred_220_count}개 ({pred_220_count / len(predictions) * 100:.1f}%)")
    print(f"  230도 유지: {pred_230_count}개 ({pred_230_count / len(predictions) * 100:.1f}%)")

    # 확률 분포 분석
    print(f"\n📈 확률 분포:")
    print(f"  평균 확률: {probabilities.mean():.4f}")
    print(f"  표준편차: {probabilities.std():.4f}")
    print(f"  최소값: {probabilities.min():.4f}")
    print(f"  최대값: {probabilities.max():.4f}")

    # 6. 정확도 평가 (실제 라벨이 있는 경우)
    if y_targets:
        y_true = np.array(y_targets)

        # 정확도 계산
        accuracy = accuracy_score(y_true, predictions)

        print(f"\n🎯 단방향 LSTM 성능 평가:")
        print(f"정확도: {accuracy * 100:.1f}%")

        # 혼동 행렬 (220도=1, 230도=0)
        cm = confusion_matrix(y_true, predictions, labels=[0, 1])
        print(f"\n혼동 행렬:")
        print(f"        예측")
        print(f"실제    230도  220도")
        print(f"230도    {cm[0, 0]:4d}   {cm[0, 1]:4d}")
        print(f"220도    {cm[1, 0]:4d}   {cm[1, 1]:4d}")

        # 상세 분류 리포트
        target_names = ["230도", "220도"]
        print(f"\n📈 상세 분류 리포트:")
        print(classification_report(y_true, predictions, labels=[0, 1], target_names=target_names, zero_division=0))

        # 오류 분석
        errors = y_true != predictions
        error_count = sum(errors)

        if error_count > 0:
            print(f"\n❌ 오류 분석:")
            print(f"총 오류: {error_count}개 ({error_count / len(predictions) * 100:.1f}%)")

            # 놓친 220도 제어 (False Negative)
            missed_220 = sum((y_true == 1) & (predictions == 0))
            print(f"놓친 220도 제어 (FN): {missed_220}개")

            # 불필요한 220도 제어 (False Positive)
            false_220 = sum((y_true == 0) & (predictions == 1))
            print(f"불필요한 220도 제어 (FP): {false_220}개")

            # 민감도와 특이도
            if cm[1, 1] + cm[1, 0] > 0:  # 실제 220도가 있는 경우
                sensitivity = cm[1, 1] / (cm[1, 1] + cm[1, 0])  # 재현율
                print(f"민감도 (220도 감지율): {sensitivity:.3f}")

            if cm[0, 0] + cm[0, 1] > 0:  # 실제 230도가 있는 경우
                specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1])  # 특이도
                print(f"특이도 (230도 유지율): {specificity:.3f}")

    # 7. 결과 저장
    results_df = pd.DataFrame({
        'original_index': indices,
        'probability': probabilities,
        'predicted_temp': [220 if p == 1 else 230 for p in predictions],
        'actual_temp': [220 if t == 1 else 230 for t in y_targets] if y_targets else [None] * len(predictions)
    })

    output_path = "../results/test_results_unidirectional.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n💾 결과 저장: {output_path}")

    print(f"\n🎉 단방향 LSTM 테스트 완료!")

    # 8. 실시간 예측 데모 (선택사항)
    demo_response = input("\n실시간 예측 데모를 실행하시겠습니까? (y/n): ")
    if demo_response.lower() == 'y':
        real_time_prediction_demo(model, scaler)


if __name__ == "__main__":
    main()