#!/bin/bash
# Label Studio 켜기 (점 직접 표시용). 브라우저에서 http://localhost:8080 을 열어요.
# - 사용 통계 보내기와 새 버전 확인을 꺼요 (내 컴퓨터 밖으로 나가는 요청 줄이기)
# - 표시 데이터는 detect/label/ls-data/ 에 저장돼요 (저장소에는 안 올라가요)
cd "$(dirname "$0")/.."
export COLLECT_ANALYTICS=false
export LATEST_VERSION_CHECK=false
export LABEL_STUDIO_BASE_DATA_DIR="$(pwd)/label/ls-data"
export DATA_UPLOAD_MAX_NUMBER_FILES=200   # 기본값 100이라 150장을 한 번에 못 올려요
exec .venv-label/bin/label-studio start --port "${1:-8080}" --no-browser
