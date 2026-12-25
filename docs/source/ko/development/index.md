# 개발 및 기여

이 문서는 빌드에 사용된 소스 버전을 설명합니다. 개발 산출물은 릴리스나 실제 배포를 증명하지 않습니다. 브라우저 제목의 버전은 패키지 메타데이터를 기준으로 표시합니다.

- [로드맵과 단계별 검증 기준](https://github.com/zae-park/zae-engine/blob/dev/TODO.md)
- [현재 구현 및 검증 사항](https://github.com/zae-park/zae-engine/blob/dev/docs/handoff/CURRENT.md)
- [기여 방법 및 검수 규칙](https://github.com/zae-park/zae-engine/blob/dev/AGENTS.md)
- [릴리스와 변경 사항](https://github.com/zae-park/zae-engine/releases)

구현마다 공개 import, 호환성, 설치된 wheel 테스트를 검토합니다. CUDA, 전체 사전 학습 가중치, 온라인 로거, 내보낸 모델의 런타임 일치 여부는 별도로 검증해야 합니다.

[문서 기여 가이드](https://github.com/zae-park/zae-engine/blob/dev/docs/README.md)에서 문서 빌드 방법을 확인하세요. 직접 작성한 한국어 및 영어 페이지는 경로 단위로 대응하며, 자동 생성된 Python Docstring은 원문 언어를 유지합니다.
