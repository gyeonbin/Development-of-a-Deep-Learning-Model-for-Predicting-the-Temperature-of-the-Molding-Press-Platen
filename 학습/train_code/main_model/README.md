# 성형공정 상합판 온도 예측 모델 (Deep Learning for Matching Plate Temperature Prediction)

## 📖 내용설명

이 폴더는 **성형공정(Molding Process)**에서 상합판(Upper Matching
Plate)의 온도를 예측하기 위한 **딥러닝 학습 코드**를 포함하고 있습니다.\

### 🎯 주요 목적

-   성형공정 데이터(진공도, 유압 등 센서 데이터)를 기반으로 상합판 온도
    예측
-   온도 변화를 시계열로 학습할 수 있는 LSTM 기반 모델 구현
-   불균형 데이터셋 보정 및 학습 안정성 확보
-   추후 공정 제어 시스템에 적용할 수 있는 기반 모델 제공

------------------------------------------------------------------------

## 📁 파일 구조

    main_model/
    ├── code/                        # 학습 및 모델 관련 코드
    │   ├── data/                    # 데이터 처리 스크립트
    │   ├── model/                   # LSTM 모델 정의 및 학습 코드
    │   └── cycle/                   # 주기 데이터 전처리 코드
    ├── data/                        # 데이터셋
    │   ├── complete_cycles_filtered.csv
    │   └── test_data/
    ├── models/                      # 학습된 모델 저장소
    │   └── model2.pth
    └── README.md                    # 프로젝트 설명

