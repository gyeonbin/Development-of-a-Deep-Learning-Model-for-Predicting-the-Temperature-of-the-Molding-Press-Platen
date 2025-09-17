import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns
from tqdm import tqdm
import warnings
import os

warnings.filterwarnings('ignore')

# GPU 사용 가능 여부 확인
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = 'cpu'
print(f"사용 장치: {device}")


class TemperatureControlDataset(Dataset):
    """상열판 온도 제어를 위한 데이터셋 클래스"""

    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class UnidirectionalLSTM(nn.Module):
    """단방향 LSTM 모델 (실시간 예측에 적합)"""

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
            bidirectional=False  # 단방향으로 변경
        )

        # Fully Connected 레이어 (hidden_size * 2 → hidden_size로 수정)
        self.fc1 = nn.Linear(hidden_size, 32)  # *2 제거 (단방향이므로)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 16)
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(16, 1)

        # 활성화 함수
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)

        # 마지막 시간 단계의 출력 사용
        lstm_out = lstm_out[:, -1, :]

        # Fully connected layers
        out = self.relu(self.fc1(lstm_out))
        out = self.dropout1(out)
        out = self.relu(self.fc2(out))
        out = self.dropout2(out)
        out = self.sigmoid(self.fc3(out))

        return out


def calculate_class_weights(targets):
    """클래스 불균형 처리를 위한 가중치 계산"""
    # 클래스별 개수 계산
    unique_classes = np.unique(targets)
    class_counts = np.bincount(targets.astype(int))

    print(f"\n📊 클래스 분포:")
    print(f"클래스 0 (230°C): {class_counts[0]:,}개 ({class_counts[0] / len(targets) * 100:.2f}%)")
    print(f"클래스 1 (220°C): {class_counts[1]:,}개 ({class_counts[1] / len(targets) * 100:.2f}%)")

    # 불균형 비율 계산
    imbalance_ratio = class_counts[0] / class_counts[1]
    print(f"불균형 비율: {imbalance_ratio:.2f}:1")

    # sklearn을 사용한 클래스 가중치 계산
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=targets
    )

    print(f"계산된 클래스 가중치:")
    print(f"클래스 0 (230°C): {class_weights[0]:.4f}")
    print(f"클래스 1 (220°C): {class_weights[1]:.4f}")

    # PyTorch에서 사용할 pos_weight 계산 (BCEWithLogitsLoss용)
    pos_weight = torch.FloatTensor([class_weights[1] / class_weights[0]]).to(device)
    print(f"BCEWithLogitsLoss pos_weight: {pos_weight.item():.4f}")

    return class_weights, pos_weight


def augment_data(sequences, targets, augmentation_factor=2, noise_level=0.05):
    """데이터 증강 - 노이즈 추가로 더 robust한 모델 생성"""
    print(f"\n데이터 증강 시작 (증강 배수: {augmentation_factor}, 노이즈 레벨: {noise_level})")

    augmented_sequences = []
    augmented_targets = []

    # 원본 데이터 추가
    augmented_sequences.extend(sequences)
    augmented_targets.extend(targets)

    # 소수 클래스(220도)에 더 많은 증강 적용
    minority_class = 1  # 220도
    majority_class = 0  # 230도

    minority_indices = np.where(targets == minority_class)[0]
    majority_indices = np.where(targets == majority_class)[0]

    # 소수 클래스 증강 (더 많이)
    minority_augment_factor = augmentation_factor * 2
    for _ in range(minority_augment_factor - 1):
        for idx in minority_indices:
            noise = np.random.normal(0, noise_level, sequences[idx].shape)
            augmented_seq = sequences[idx] + noise
            augmented_sequences.append(augmented_seq)
            augmented_targets.append(targets[idx])

    # 다수 클래스 증강 (적게)
    for _ in range(augmentation_factor - 1):
        for idx in majority_indices:
            noise = np.random.normal(0, noise_level, sequences[idx].shape)
            augmented_seq = sequences[idx] + noise
            augmented_sequences.append(augmented_seq)
            augmented_targets.append(targets[idx])

    print(f"증강 완료: {len(sequences)} → {len(augmented_sequences)} 시퀀스")

    # 증강 후 클래스 분포 확인
    augmented_targets_np = np.array(augmented_targets)
    class_counts_after = np.bincount(augmented_targets_np.astype(int))
    print(f"증강 후 클래스 분포:")
    print(f"클래스 0 (230°C): {class_counts_after[0]:,}개 ({class_counts_after[0] / len(augmented_targets_np) * 100:.2f}%)")
    print(f"클래스 1 (220°C): {class_counts_after[1]:,}개 ({class_counts_after[1] / len(augmented_targets_np) * 100:.2f}%)")

    return np.array(augmented_sequences), np.array(augmented_targets)


def create_sequence_data(df, sequence_length=10):
    """시계열 시퀀스 데이터 생성 - 슬라이딩 윈도우 방식"""
    sequences = []
    targets = []
    cycle_info = []  # 디버깅을 위한 사이클 정보

    print(f"슬라이딩 윈도우 방식으로 시퀀스 생성 (윈도우 크기: {sequence_length}초)")

    # 사이클별로 처리
    for cycle_id in df['cycle_id'].unique():
        cycle_data = df[df['cycle_id'] == cycle_id].sort_values('cycle_sequence')

        if len(cycle_data) <= sequence_length:
            continue

        cycle_sequences = 0
        cycle_220_targets = 0

        # 슬라이딩 윈도우: 매 초마다 새로운 시퀀스 생성
        # 0~9초 -> 10초 예측, 1~10초 -> 11초 예측, 2~11초 -> 12초 예측 ...
        for i in range(sequence_length, len(cycle_data)):
            # 입력 시퀀스: 과거 sequence_length 시점의 진공도, 유압
            sequence = []
            for j in range(i - sequence_length, i):
                sequence.append([
                    cycle_data.iloc[j]['VacuumLevel'],
                    cycle_data.iloc[j]['Hydraulics']
                ])

            sequences.append(sequence)

            # 타겟: 현재 시점의 온도 제어 (220도면 1, 230도면 0)
            current_temp = cycle_data.iloc[i]['UpperPlateSetTemperature']
            target = 1 if current_temp == 220 else 0
            targets.append(target)

            # 사이클 정보 저장 (디버깅용)
            cycle_info.append({
                'cycle_id': cycle_id,
                'time_start': i - sequence_length,
                'time_end': i - 1,
                'predict_time': i,
                'target': target
            })

            cycle_sequences += 1
            if target == 1:
                cycle_220_targets += 1

        # 사이클별 통계 출력 (첫 10개 사이클만)
        if cycle_id < 10:
            print(f"  사이클 {cycle_id}: {cycle_sequences}개 시퀀스, 220도 타겟 {cycle_220_targets}개")

    print(f"총 생성된 시퀀스: {len(sequences)}")
    print(f"220도 제어 타겟: {sum(targets)} ({sum(targets) / len(targets) * 100:.2f}%)")

    return np.array(sequences), np.array(targets), cycle_info


def validate_and_clean_data(df):
    """데이터 검증 및 정리"""
    print("\n🔍 데이터 품질 검증 중...")

    original_len = len(df)

    # 1. 이상값 검출 및 처리
    for col in ['VacuumLevel', 'Hydraulics']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        if len(outliers) > 0:
            print(f"  {col} 이상값 {len(outliers)}개 발견 (범위: {lower_bound:.1f}~{upper_bound:.1f})")
            # 이상값을 경계값으로 클리핑
            df[col] = df[col].clip(lower_bound, upper_bound)

    # 2. 온도 값 검증
    valid_temps = [220, 230]
    invalid_temp_mask = ~df['UpperPlateSetTemperature'].isin(valid_temps)
    if invalid_temp_mask.sum() > 0:
        print(f"  비정상 온도값 {invalid_temp_mask.sum()}개 발견 - 제거")
        df = df[~invalid_temp_mask]

    # 3. 사이클 연속성 검증
    problem_cycles = []
    for cycle_id in df['cycle_id'].unique():
        cycle_data = df[df['cycle_id'] == cycle_id].sort_values('cycle_sequence')

        # 시퀀스 연속성 확인
        expected_sequence = list(range(cycle_data['cycle_sequence'].min(),
                                       cycle_data['cycle_sequence'].max() + 1))
        actual_sequence = cycle_data['cycle_sequence'].tolist()

        if len(actual_sequence) != len(expected_sequence) or actual_sequence != expected_sequence:
            problem_cycles.append(cycle_id)

    if problem_cycles:
        print(f"  시퀀스 불연속 사이클 {len(problem_cycles)}개 발견 - 제거")
        df = df[~df['cycle_id'].isin(problem_cycles)]

    # 4. 최소 길이 사이클 필터링
    cycle_lengths = df.groupby('cycle_id').size()
    short_cycles = cycle_lengths[cycle_lengths < 20].index.tolist()  # 20초 미만 사이클 제거

    if short_cycles:
        print(f"  너무 짧은 사이클 {len(short_cycles)}개 제거 (20초 미만)")
        df = df[~df['cycle_id'].isin(short_cycles)]

    print(f"  데이터 정리 완료: {original_len:,} → {len(df):,} ({(len(df) / original_len * 100):.1f}%)")

    return df


def load_and_preprocess_data(csv_file='complete_cycles_filtered.csv'):
    """실제 CSV 데이터 로드 및 전처리"""
    print(f"실제 CSV 데이터 로딩 중: {csv_file}")

    try:
        # 실제 CSV 파일 읽기
        df = pd.read_csv(csv_file)

        print(f"✅ 데이터 로딩 성공!")
        print(f"총 데이터 포인트: {len(df):,}")
        print(f"컬럼: {list(df.columns)}")

        # 기본 데이터 검증
        required_columns = ['cycle_id', 'cycle_sequence', 'VacuumLevel', 'Hydraulics', 'UpperPlateSetTemperature']
        missing_columns = [col for col in required_columns if col not in df.columns]

        if missing_columns:
            print(f"❌ 필수 컬럼이 없습니다: {missing_columns}")
            return None

        # 데이터 타입 확인 및 변환
        df['cycle_id'] = df['cycle_id'].astype(int)
        df['cycle_sequence'] = df['cycle_sequence'].astype(int)
        df['VacuumLevel'] = pd.to_numeric(df['VacuumLevel'], errors='coerce')
        df['Hydraulics'] = pd.to_numeric(df['Hydraulics'], errors='coerce')
        df['UpperPlateSetTemperature'] = pd.to_numeric(df['UpperPlateSetTemperature'], errors='coerce')

        # 결측값 처리
        print(f"결측값 확인:")
        for col in required_columns:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                print(f"  {col}: {missing_count}개 결측값")

        # 결측값이 있는 행 제거
        df = df.dropna(subset=required_columns)
        print(f"결측값 제거 후 데이터: {len(df):,}개")

        # 데이터 품질 검증 및 정리
        df = validate_and_clean_data(df)

        # 기본 통계
        print(f"\n📊 최종 데이터 통계:")
        print(f"사이클 수: {df['cycle_id'].nunique()}")
        print(f"평균 사이클 길이: {df.groupby('cycle_id').size().mean():.1f}초")
        print(f"온도 분포:")
        temp_counts = df['UpperPlateSetTemperature'].value_counts().sort_index()
        for temp, count in temp_counts.items():
            print(f"  {temp}°C: {count:,}개 ({count / len(df) * 100:.1f}%)")

        # 진공도, 유압 통계
        print(f"\n진공도 통계: 평균 {df['VacuumLevel'].mean():.1f}, 표준편차 {df['VacuumLevel'].std():.1f}")
        print(f"유압 통계: 평균 {df['Hydraulics'].mean():.1f}, 표준편차 {df['Hydraulics'].std():.1f}")

        # 220도 제어 패턴 분석
        temp_220_df = df[df['UpperPlateSetTemperature'] == 220]
        if len(temp_220_df) > 0:
            print(f"\n🎯 220도 제어 패턴 분석:")
            print(f"220도 제어 시 평균 진공도: {temp_220_df['VacuumLevel'].mean():.1f}")
            print(f"220도 제어 시 평균 유압: {temp_220_df['Hydraulics'].mean():.1f}")

            # 220도 제어가 발생하는 사이클 시점 분석
            cycle_analysis = temp_220_df.groupby('cycle_id')['cycle_sequence'].agg(['min', 'max', 'count'])
            print(f"220도 제어 평균 시작 시점: {cycle_analysis['min'].mean():.1f}초")
            print(f"220도 제어 평균 지속 시간: {cycle_analysis['count'].mean():.1f}초")

        return df

    except FileNotFoundError:
        print(f"❌ 파일을 찾을 수 없습니다: {csv_file}")
        print("현재 디렉토리에 'complete_cycles_filtered.csv' 파일이 있는지 확인해주세요.")
        return None
    except Exception as e:
        print(f"❌ 데이터 로딩 중 오류 발생: {e}")
        return None


def train_model(model, train_loader, val_loader, class_weights, pos_weight, num_epochs=50, learning_rate=0.001):
    """모델 훈련 - 가중치 적용된 손실 함수 사용"""

    # 가중치 적용된 손실 함수 사용
    # BCEWithLogitsLoss 사용 (더 안정적)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 모델의 마지막 레이어에서 sigmoid 제거 (BCEWithLogitsLoss 사용 시)
    # 기존 모델 구조 유지하되, 손실 계산 시 logits 사용
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    print("모델 훈련 시작... (클래스 가중치 적용)")
    print(f"pos_weight: {pos_weight.item():.4f}")

    for epoch in range(num_epochs):
        # 훈련 모드
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for sequences, targets in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
            sequences = sequences.to(device)
            targets = targets.to(device).unsqueeze(1)

            optimizer.zero_grad()

            # 모델 출력 (sigmoid 적용됨)
            outputs = model(sequences)

            # BCEWithLogitsLoss를 위해 logits 필요 - sigmoid 이전 값 사용
            # 임시로 sigmoid 역변환 (실제로는 모델 구조를 수정하는 것이 좋음)
            # 여기서는 기존 BCELoss 사용
            criterion_bce = nn.BCELoss()

            # 클래스 가중치를 수동으로 적용
            loss_weights = torch.where(targets == 1,
                                       torch.tensor(class_weights[1], device=device),
                                       torch.tensor(class_weights[0], device=device))

            loss = criterion_bce(outputs, targets)
            weighted_loss = (loss * loss_weights.view(-1, 1)).mean()

            weighted_loss.backward()
            optimizer.step()

            train_loss += weighted_loss.item()
            predicted = (outputs > 0.5).float()
            train_total += targets.size(0)
            train_correct += (predicted == targets).sum().item()

        # 검증 모드
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences = sequences.to(device)
                targets = targets.to(device).unsqueeze(1)

                outputs = model(sequences)

                # 검증에서도 가중치 적용
                loss_weights = torch.where(targets == 1,
                                           torch.tensor(class_weights[1], device=device),
                                           torch.tensor(class_weights[0], device=device))

                loss = criterion_bce(outputs, targets)
                weighted_loss = (loss * loss_weights.view(-1, 1)).mean()

                val_loss += weighted_loss.item()
                predicted = (outputs > 0.5).float()
                val_total += targets.size(0)
                val_correct += (predicted == targets).sum().item()

        # 학습률 스케줄러 업데이트
        scheduler.step(val_loss / len(val_loader))

        # 메트릭 계산
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch + 1}/{num_epochs}:')
            print(f'  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}')
            print(f'  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}')

    return train_losses, val_losses, train_accuracies, val_accuracies


def evaluate_model(model, test_loader):
    """모델 평가"""
    model.eval()
    all_predictions = []
    all_targets = []
    all_probabilities = []

    with torch.no_grad():
        for sequences, targets in test_loader:
            sequences = sequences.to(device)
            outputs = model(sequences)

            probabilities = outputs.cpu().numpy()
            predictions = (outputs > 0.35).float().cpu().numpy()

            all_predictions.extend(predictions)
            all_targets.extend(targets.numpy())
            all_probabilities.extend(probabilities)

    # 메트릭 계산
    accuracy = accuracy_score(all_targets, all_predictions)
    precision = precision_score(all_targets, all_predictions, zero_division=0)
    recall = recall_score(all_targets, all_predictions, zero_division=0)
    f1 = f1_score(all_targets, all_predictions, zero_division=0)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': all_predictions,
        'targets': all_targets,
        'probabilities': all_probabilities
    }


def predict_temperature_control(model, scaler, vacuum_level, hydraulics, sequence_length=10):
    """실시간 온도 제어 예측"""
    model.eval()

    # 시퀀스 생성 (단순화: 현재 값으로 시퀀스 채우기)
    sequence = np.array([[vacuum_level, hydraulics]] * sequence_length)

    # 정규화
    sequence_normalized = scaler.transform(sequence.reshape(-1, 2)).reshape(1, sequence_length, 2)

    # 예측
    with torch.no_grad():
        sequence_tensor = torch.FloatTensor(sequence_normalized).to(device)
        probability = model(sequence_tensor).cpu().numpy()[0][0]

    # 결과 해석
    should_control_220 = probability > 0.5
    target_temperature = 220 if should_control_220 else 230
    confidence = max(probability, 1 - probability)

    return {
        'target_temperature': target_temperature,
        'probability': probability,
        'confidence': confidence,
        'control_duration': 7 if should_control_220 else 0  # 7초간 제어
    }


def plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies):
    """훈련 과정 시각화"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # 손실 그래프
    ax1.plot(train_losses, label='Train Loss', color='blue')
    ax1.plot(val_losses, label='Validation Loss', color='red')
    ax1.set_title('모델 손실 (가중치 적용)')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Weighted Loss')
    ax1.legend()
    ax1.grid(True)

    # 정확도 그래프
    ax2.plot(train_accuracies, label='Train Accuracy', color='blue')
    ax2.plot(val_accuracies, label='Validation Accuracy', color='red')
    ax2.set_title('모델 정확도')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(targets, predictions):
    """혼동 행렬 시각화"""
    cm = confusion_matrix(targets, predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['230°C', '220°C'],
                yticklabels=['230°C', '220°C'])
    plt.title('혼동 행렬 (불균형 조정 후)')
    plt.ylabel('실제')
    plt.xlabel('예측')
    plt.show()


def main(csv_file='complete_cycles_filtered.csv'):
    """메인 실행 함수"""
    print("🌡️ PyTorch 단방향 LSTM 상열판 온도 제어 모델 (불균형 데이터 대응)")
    print("=" * 70)

    # 1. 실제 CSV 데이터 로드 및 전처리
    df = load_and_preprocess_data(csv_file)

    if df is None:
        print("❌ 데이터 로딩에 실패했습니다. 프로그램을 종료합니다.")
        return

    # 데이터 품질 검증
    if len(df) < 1000:
        print("⚠️  경고: 데이터가 너무 적습니다. 모델 성능이 제한될 수 있습니다.")

    cycle_count = df['cycle_id'].nunique()
    if cycle_count < 10:
        print("⚠️  경고: 사이클 수가 너무 적습니다. 최소 10개 이상의 사이클이 필요합니다.")
        return

    temp_220_ratio = (df['UpperPlateSetTemperature'] == 220).mean()
    if temp_220_ratio < 0.01:
        print("⚠️  경고: 220도 제어 데이터가 너무 적습니다. 불균형 데이터셋입니다.")
    elif temp_220_ratio > 0.5:
        print("⚠️  경고: 220도 제어 데이터가 너무 많습니다. 데이터를 확인해주세요.")

    # 2. 시퀀스 데이터 생성 (슬라이딩 윈도우 방식)
    print("\n시퀀스 데이터 생성 중...")
    sequences, targets, cycle_info = create_sequence_data(df, sequence_length=10)

    print(f"\n📈 슬라이딩 윈도우 결과:")
    print(f"생성된 시퀀스 수: {len(sequences):,}")
    print(f"220도 제어 비율: {targets.mean() * 100:.2f}%")

    # 2.5. 클래스 가중치 계산 (불균형 데이터 대응)
    class_weights, pos_weight = calculate_class_weights(targets)

    # 시퀀스 생성 예시 출력
    print(f"\n🔍 슬라이딩 윈도우 예시 (사이클 0):")
    cycle_0_info = [info for info in cycle_info[:5] if info['cycle_id'] == 0]
    for i, info in enumerate(cycle_0_info):
        print(
            f"  시퀀스 {i + 1}: {info['time_start']}~{info['time_end']}초 → {info['predict_time']}초 예측 (타겟: {'220°C' if info['target'] else '230°C'})")

    # 3. 데이터 증강 (불균형 고려)
    print(f"\n데이터 증강 적용 중 (불균형 고려)...")
    sequences_aug, targets_aug = augment_data(sequences, targets, augmentation_factor=2, noise_level=0.02)

    print(f"최종 훈련 데이터: {len(sequences_aug):,}개 시퀀스")
    print(f"증강 후 220도 제어 비율: {targets_aug.mean() * 100:.2f}%")

    # 증강 후 클래스 가중치 재계산
    class_weights_aug, pos_weight_aug = calculate_class_weights(targets_aug)

    # 4. 데이터 정규화
    print("\n데이터 정규화 중...")
    scaler = StandardScaler()
    sequences_reshaped = sequences_aug.reshape(-1, 2)
    sequences_normalized = scaler.fit_transform(sequences_reshaped)
    sequences_normalized = sequences_normalized.reshape(sequences_aug.shape)

    # 5. 데이터 분할
    X_train, X_temp, y_train, y_temp = train_test_split(
        sequences_normalized, targets_aug, test_size=0.3, random_state=42, stratify=targets_aug
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"훈련 데이터: {len(X_train)}")
    print(f"검증 데이터: {len(X_val)}")
    print(f"테스트 데이터: {len(X_test)}")

    # 6. 데이터 로더 생성
    train_dataset = TemperatureControlDataset(X_train, y_train)
    val_dataset = TemperatureControlDataset(X_val, y_val)
    test_dataset = TemperatureControlDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 7. 모델 생성 (단방향 LSTM)
    model = UnidirectionalLSTM(
        input_size=2,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ).to(device)

    print(f"\n📡 단방향 LSTM 모델 구조:")
    print(model)
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

    # 8. 모델 훈련 (클래스 가중치 적용)
    train_losses, val_losses, train_accuracies, val_accuracies = train_model(
        model, train_loader, val_loader, class_weights_aug, pos_weight_aug,
        num_epochs=50, learning_rate=0.001
    )

    # 9. 훈련 과정 시각화
    plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies)

    # 10. 모델 평가
    print("\n모델 평가 중...")
    import time
    start = time.time()
    results = evaluate_model(model, test_loader)
    end_time = time.time()
    print(end_time - start)

    print(f"\n📊 최종 성능 메트릭 (불균형 조정 후):")
    print(f"정확도: {results['accuracy']:.4f}")
    print(f"정밀도: {results['precision']:.4f}")
    print(f"재현율: {results['recall']:.4f}")
    print(f"F1 점수: {results['f1']:.4f}")

    # 11. 혼동 행렬 시각화
    plot_confusion_matrix(results['targets'], results['predictions'])

    # 12. 실시간 예측 예시 (실제 데이터 기반)
    print("\n🎯 실시간 예측 예시:")

    # 실제 데이터에서 대표적인 케이스 추출
    temp_230_sample = df[df['UpperPlateSetTemperature'] == 230].iloc[0]
    temp_220_sample = df[df['UpperPlateSetTemperature'] == 220].iloc[0] if len(
        df[df['UpperPlateSetTemperature'] == 220]) > 0 else None

    test_cases = [
        (temp_230_sample['VacuumLevel'], temp_230_sample['Hydraulics']),  # 실제 230도 조건
    ]

    if temp_220_sample is not None:
        test_cases.append((temp_220_sample['VacuumLevel'], temp_220_sample['Hydraulics']))  # 실제 220도 조건

    # 추가 테스트 케이스 (실제 데이터 범위 내)
    vacuum_range = (df['VacuumLevel'].min(), df['VacuumLevel'].max())
    hydraulics_range = (df['Hydraulics'].min(), df['Hydraulics'].max())

    test_cases.extend([
        (np.random.uniform(*vacuum_range), np.random.uniform(*hydraulics_range)),
        (np.random.uniform(*vacuum_range), np.random.uniform(*hydraulics_range)),
    ])

    for i, (vacuum, hydraulics) in enumerate(test_cases, 1):
        prediction = predict_temperature_control(model, scaler, vacuum, hydraulics)
        print(f"\n예시 {i}:")
        print(f"  입력 - 진공도: {vacuum:.1f}, 유압: {hydraulics:.1f}")
        print(f"  예측 온도: {prediction['target_temperature']}°C")
        print(f"  예측 확률: {prediction['probability']:.4f}")
        print(f"  신뢰도: {prediction['confidence']:.4f}")
        if prediction['target_temperature'] == 220:
            print(f"  제어 시간: {prediction['control_duration']}초")

    # 13. 모델 저장
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'class_weights': class_weights_aug,
        'pos_weight': pos_weight_aug,
        'model_config': {
            'input_size': 2,
            'hidden_size': 64,
            'num_layers': 2,
            'dropout': 0.2
        }
    }, './models/model2.pth')

    print("\n✅ 모델이 'unidirectional_lstm_temperature_control.pth'로 저장되었습니다.")
    print("\n🚀 단방향 LSTM 모델 훈련 및 평가가 완료되었습니다!")


# 추가 유틸리티 함수
def load_trained_model(model_path='./models/unidirectional_lstm_temperature_control2.pth'):
    """훈련된 모델 로드"""
    checkpoint = torch.load(model_path, map_location=device)

    config = checkpoint['model_config']
    model = UnidirectionalLSTM(**config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    scaler = checkpoint['scaler']
    class_weights = checkpoint['class_weights']

    return model, scaler, class_weights


def real_time_control_system(model, scaler):
    """실시간 제어 시스템 시뮬레이션"""
    print("🎮 실시간 제어 시스템 시뮬레이션 (단방향 LSTM)")
    print("종료하려면 'quit'를 입력하세요.")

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

            prediction = predict_temperature_control(model, scaler, vacuum, hydraulics)

            print(f"\n🔮 예측 결과 (단방향 LSTM):")
            print(f"목표 온도: {prediction['target_temperature']}°C")
            print(f"신뢰도: {prediction['confidence'] * 100:.1f}%")

            if prediction['target_temperature'] == 220:
                print(f"⚠️  온도 제어 실행: 230°C → 220°C ({prediction['control_duration']}초간)")
            else:
                print("✅ 현재 온도 유지: 230°C")

        except ValueError:
            print("❌ 올바른 숫자를 입력해주세요.")
        except KeyboardInterrupt:
            break

    print("\n👋 실시간 제어 시스템을 종료합니다.")


if __name__ == "__main__":
    # CSV 파일 경로 확인
    csv_file = './data/complete_cycles_filtered.csv'
    if not os.path.exists(csv_file):
        print(f"❌ CSV 파일을 찾을 수 없습니다: {csv_file}")
        print("다음 중 하나를 확인해주세요:")
        print("1. 파일이 현재 디렉토리에 있는지 확인")
        print("2. 파일명이 정확한지 확인")
        print("3. 파일 경로를 수정하거나 파일을 이동")
        csv_file = input("CSV 파일 경로를 입력하세요 (Enter시 기본값 사용): ").strip()
        if not csv_file:
            csv_file = 'code/model/complete_cycles_filtered.csv'

    try:
        main(csv_file)

        # 실시간 제어 시스템 실행 (선택사항)
        response = input("\n실시간 제어 시스템을 실행하시겠습니까? (y/n): ")
        if response.lower() == 'y':
            try:
                model, scaler, class_weights = load_trained_model()
                real_time_control_system(model, scaler)
            except FileNotFoundError:
                print("❌ 훈련된 모델 파일을 찾을 수 없습니다. 먼저 모델을 훈련해주세요.")
    except KeyboardInterrupt:
        print("\n\n👋 프로그램이 사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n❌ 실행 중 오류 발생: {e}")
        print("데이터 파일과 라이브러리 설치를 확인해주세요.")