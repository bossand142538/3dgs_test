#!/bin/zsh -l
set -e
cd "${0:A:h}"
url=http://127.0.0.1:4173
if curl -fsS --max-time 2 "$url/api/jobs" 2>/dev/null | /usr/bin/grep -q '^\['; then
  exec open "$url/"
fi
export PATH="/opt/homebrew/bin:$PATH"
if ! command -v npm >/dev/null && [[ -s "${NVM_DIR:-$HOME/.nvm}/nvm.sh" ]]; then
  source "${NVM_DIR:-$HOME/.nvm}/nvm.sh"
fi
if [[ ! -x web/node_modules/.bin/vite ]]; then
  npm --prefix web ci
fi
exec npm --prefix web run dev -- --open
