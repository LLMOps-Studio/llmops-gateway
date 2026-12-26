FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home --uid 10001 gateway
# A volume here takes this owner. Without it, the gateway cannot save changes.
RUN install -d -o gateway -g gateway -m 0700 /var/lib/evenbeam-gateway

COPY config/gateway.example.yaml /etc/evenbeam-gateway/gateway.yaml
ENV GATEWAY_CONFIG=/etc/evenbeam-gateway/gateway.yaml \
    GATEWAY_KEYS_FILE=/etc/evenbeam-gateway/keys.yaml

USER gateway
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"
CMD ["evenbeam-gateway", "serve", "--port", "8080"]
