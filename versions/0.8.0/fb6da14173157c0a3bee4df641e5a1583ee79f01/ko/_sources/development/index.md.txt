# 개발 및 기여

이 문서는 빌드에 사용된 소스 버전을 설명합니다. 개발 산출물은 릴리스나 실제 배포를 증명하지 않습니다. 브라우저 제목의 버전은 패키지 메타데이터를 기준으로 표시합니다.

- [로드맵과 단계별 검증 기준](https://github.com/zae-park/zae-engine/blob/dev/TODO.md)
- [현재 구현 및 검증 사항](https://github.com/zae-park/zae-engine/blob/dev/docs/handoff/CURRENT.md)
- [기여 방법 및 검수 규칙](https://github.com/zae-park/zae-engine/blob/dev/AGENTS.md)
- [릴리스와 변경 사항](https://github.com/zae-park/zae-engine/releases)

구현마다 공개 import, 호환성, 설치된 wheel 테스트를 검토합니다. CUDA, 전체 사전 학습 가중치, 온라인 로거, 내보낸 모델의 런타임 일치 여부는 별도로 검증해야 합니다.

[문서 기여 가이드](https://github.com/zae-park/zae-engine/blob/dev/docs/README.md)에서 문서 빌드 방법을 확인하세요. 직접 작성한 한국어 및 영어 페이지는 경로 단위로 대응하며, 자동 생성된 Python Docstring은 원문 언어를 유지합니다.

## 문서 채널

- [안정](https://zae-park.github.io/zae-engine/): 승인된 마지막 main 배포.
- [개발](https://zae-park.github.io/zae-engine/dev/): 검증된 최신 dev 소스.
- [버전 보관본](https://zae-park.github.io/zae-engine/versions/): 패키지 메타데이터 버전과 소스 커밋별 안정 문서 스냅샷.

빌드 산출물에 build-info.json을 포함해 소스 커밋, 채널 및 로컬 변경 여부를 기록합니다. 문서 버전은 PyPI 릴리스 완료를 의미하지 않습니다. 승인된 안정 문서 배포 시 버전 보관본을 생성합니다.
