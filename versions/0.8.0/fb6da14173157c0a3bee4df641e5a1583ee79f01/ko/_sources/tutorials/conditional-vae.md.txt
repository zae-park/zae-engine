# 조건부 Variational AutoEncoder 구성

모델 아키텍처는 forward에서 반환되는 텐서를 정의하고, 연구자는 학습 목표를 정의합니다. 이 예제는 Trainer에 의존하지 않고 기존 [VAE](../api/models/VAE) 빌더에 조건 벡터와 사용자 정의 손실 함수를 조합합니다.

이미지의 형태는 (B, 1, 32, 32), one-hot 조건은 (B, 2)입니다. 4단계 인코더는 공간 크기 2 × 2, 채널 32개인 특징을 생성하므로 encoder_output_shape를 [32, 2, 2]로 지정합니다. 모델은 복원 이미지, 잠재 평균과 로그 분산을 반환하며 뒤 두 텐서의 형태는 (B, 8)입니다.

손실은 평균제곱 복원 오차와 표준 정규분포에 대한 KL divergence의 배치 평균을 조합합니다. 계수 0.01은 예시로 선택한 연구 설정이지 패키지 기본값이나 논문 벤치마크가 아닙니다.

```{literalinclude} /examples/conditional_vae.py
:language: python
```

`python conditional_vae.py`로 실행하세요. 출력 계약, 잠재 변수 계산의 gradient, 옵티마이저 갱신 1회, 조건 누락 오류를 검증합니다. Reparameterization은 확률적 연산이며 갱신에 성공했다고 생성 모델의 품질까지 확인한 것은 아닙니다.

조건 인코딩, 잠재 공간 크기, 손실을 연구 목적에 맞게 변경하세요. 단계 수나 블록을 바꾸면 `encoder_output_shape`도 맞춰야 합니다. 일반 모델 변환 개선은 Phase 2, 배포 및 diffusion/contrastive 학습 검증은 Phase 3~4 작업입니다.
