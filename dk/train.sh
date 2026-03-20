#!/bin/bash

if [ -f .env ]; then
    # 过滤掉注释 空行, 将变量导出为环境变量
    export $(grep -v '^#' .env | xargs)
    echo "[INFO] 已从 .env 加载配置"
fi

echo "[INFO] root path: ${ROOT_PATH}"
cd ${ROOT_PATH}

LOG_FILE=${ROOT_PATH}/logs/train.log
echo "[INFO] log file: ${LOG_FILE}"

python -m src.trainer 2>&1 | tee -a "$LOG_FILE"