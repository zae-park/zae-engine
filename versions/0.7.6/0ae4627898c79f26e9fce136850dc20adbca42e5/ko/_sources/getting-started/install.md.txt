# 설치 및 버전 선택

## 공개 패키지

[PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에서 환경에 맞는 PyTorch를 선택한 후 zae-engine을 설치합니다.

```bash
python -m pip install zae-engine
zae hello
```

현재 개발 검증 기준은 Python 3.11과 PyTorch 2.5.1 CPU입니다. Python 3.10은 빌드만 검증되었습니다. 가상 환경 사용을 권장합니다. PyPI의 최신 패키지가 이 문서와 동일한 소스 버전이라는 보장은 없습니다.

## 소스에서 설치

문서와 일치하는 예제를 실행하려면 해당 소스 커밋 또는 릴리스 태그를 체크아웃한 후 설치합니다.

```bash
python -m pip install .
python -m pip check
zae hello
```

재현 가능한 개발 환경은 [저장소 CPU 테스트 절차](https://github.com/zae-park/zae-engine/blob/dev/docs/handoff/CURRENT.md)와 `requirements-cpu-py311.txt`를 참고합니다.

## 선택 의존성

- `pip install "zae-engine[bert]"`: Transformers 선택 의존성을 설치합니다.
- `pip install "zae-engine[web_log]"`: 현재 소스 패키지의 웹 로거 선택 의존성을 설치합니다.
- torchvision의 사전 학습 가중치를 사용하려면 호환되는 torchvision과 다운로드가 필요합니다.
- CUDA 및 분산 학습은 별도 검증 대상입니다. CPU 테스트 통과가 모든 GPU 조합의 동작을 보장하지 않습니다.

첫 번째 예제는 CPU와 로컬에서 생성한 데이터만 사용합니다.
