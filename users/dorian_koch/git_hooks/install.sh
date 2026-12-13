#!/bin/sh
# Install our git hooks (symlinks) into the setup's two code repos. Idempotent; refuses to replace a foreign hook.
# this file is <setup>/projects/i6_experiments/users/dorian_koch/git_hooks/install.sh
SETUP=$(cd "$(dirname "$(readlink -f "$0")")/../../../../.." && pwd)
if [ ! -f "$SETUP/settings.py" ] || [ ! -d "$SETUP/projects/i6_experiments/.git" ]; then
  echo "$SETUP is not a setup root: run the main setup's copy of this script" >&2
  exit 1
fi
SRC=$SETUP/projects/i6_experiments/users/dorian_koch/git_hooks
for repo in "$SETUP/projects/i6_experiments" "$SETUP/projects/2025-10-speech-llm"; do
  dst=$repo/.git/hooks/pre-commit
  if [ -e "$dst" ] && [ "$(readlink "$dst")" != "$SRC/pre-commit" ]; then
    echo "$dst exists and is not ours: not replaced" >&2
    continue
  fi
  ln -sfn "$SRC/pre-commit" "$dst" && echo "installed $dst"
done
