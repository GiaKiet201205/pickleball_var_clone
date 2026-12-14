#!/usr/bin/env bash
# Temporary HTTPS URL for the React UI, API and live WebSocket (Linux).
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x .venv/bin/python ]]; then
  app_python="$PWD/.venv/bin/python"
else
  app_python="$(command -v python || command -v python3)"
fi
command -v npm >/dev/null || { echo 'Thiếu npm. Hãy cài Node.js trước.'; exit 1; }
command -v curl >/dev/null || { echo 'Thiếu curl. Cài bằng: sudo apt install curl'; exit 1; }
"$app_python" -c 'import uvicorn, fastapi' || { echo 'Chưa cài môi trường backend. Hãy chạy setup trước.'; exit 1; }

mkdir -p outputs/share
tunnel_bin="$(command -v cloudflared || true)"
if [[ -z "$tunnel_bin" ]]; then
  tunnel_bin="$PWD/outputs/share/cloudflared"
  if [[ ! -x "$tunnel_bin" ]]; then
    [[ "$(uname -s)" == Linux ]] || { echo 'Hãy cài cloudflared rồi chạy lại script.'; exit 1; }
    case "$(uname -m)" in
      x86_64) tunnel_arch=amd64 ;;
      aarch64|arm64) tunnel_arch=arm64 ;;
      *) echo 'Kiến trúc chưa hỗ trợ tải tự động. Hãy cài cloudflared.'; exit 1 ;;
    esac
    echo 'Đang tải cloudflared từ bản phát hành chính thức…'
    curl --fail --location --retry 2 --output "$tunnel_bin.download" \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$tunnel_arch"
    chmod +x "$tunnel_bin.download"
    mv "$tunnel_bin.download" "$tunnel_bin"
  fi
fi

echo 'Đang build giao diện…'
if [[ ! -d frontend/node_modules ]]; then (cd frontend && npm ci); fi
(cd frontend && VITE_API_BASE='' npm run build)

share_port="${SHARE_PORT:-8765}"
"$app_python" - "$share_port" <<'PY'
import socket, sys
try:
    port = int(sys.argv[1])
    if not 1 <= port <= 65535:
        raise ValueError('port ngoài phạm vi')
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', port))
except (OSError, ValueError) as error:
    raise SystemExit(f'Cổng chia sẻ không dùng được: {error}. Thử SHARE_PORT=8766 bash share_app.sh')
PY
backend_pid=''
cleanup() {
  if [[ -n "$backend_pid" ]]; then
    kill "$backend_pid" 2>/dev/null || true
    wait "$backend_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Đang khởi động nhận diện. Log: $PWD/outputs/share/backend.log"
"$app_python" -m uvicorn backend.share:app --host 127.0.0.1 --port "$share_port" \
  > outputs/share/backend.log 2>&1 &
backend_pid=$!
ready=false
for ((attempt=0; attempt<240; attempt++)); do
  if ! kill -0 "$backend_pid" 2>/dev/null; then
    cat outputs/share/backend.log
    exit 1
  fi
  if curl --silent --fail --max-time 1 "http://127.0.0.1:$share_port/api/health" >/dev/null; then
    # Catch a port conflict rather than sharing an unrelated server.
    sleep .2
    if kill -0 "$backend_pid" 2>/dev/null; then ready=true; break; fi
  fi
  sleep 1
done
if [[ "$ready" != true ]]; then
  echo 'Backend chưa sẵn sàng. Xem outputs/share/backend.log rồi chạy lại.'
  tail -n 30 outputs/share/backend.log
  exit 1
fi
echo 'Copy URL https://…trycloudflare.com xuất hiện bên dưới và gửi cho người khác.'
echo 'Giữ máy và terminal này mở. Nhấn Ctrl+C để tắt chia sẻ.'
"$tunnel_bin" --no-autoupdate tunnel --url "http://127.0.0.1:$share_port"
