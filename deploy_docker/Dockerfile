FROM python:3.12-slim

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG INSTALL_LOCAL_MODELS=false
ARG INSTALL_DB_DRIVERS=false

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# 安装健康检查工具 curl 与开源中文字体（匹配 core/exporter.py 中的 wqy-zenhei 探测路径）
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        fonts-wqy-zenhei \
    && rm -rf /var/lib/apt/lists/*

# 先拷依赖清单以最大化复用 Docker 层缓存
COPY requirements.txt requirements-local.txt /app/

RUN pip install --no-cache-dir -i "${PIP_INDEX_URL}" --upgrade pip \
    && if [ "${INSTALL_LOCAL_MODELS}" = "true" ]; then \
        pip install --no-cache-dir -i "${PIP_INDEX_URL}" -r /app/requirements-local.txt; \
    else \
        pip install --no-cache-dir -i "${PIP_INDEX_URL}" -r /app/requirements.txt; \
    fi \
    && if [ "${INSTALL_DB_DRIVERS}" = "true" ]; then \
        pip install --no-cache-dir -i "${PIP_INDEX_URL}" "pymysql>=1.1.0" "psycopg[binary]>=3.1.0"; \
    fi

COPY . /app

RUN cp /app/deploy_docker/entrypoint.sh /usr/local/bin/entrypoint.sh \
    && sed -i 's/\r$//' /usr/local/bin/entrypoint.sh \
    && chmod +x /usr/local/bin/entrypoint.sh \
    && mkdir -p /app/docs /app/data /app/models

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8501/_stcore/health || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["streamlit", "run", "web_ui.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
