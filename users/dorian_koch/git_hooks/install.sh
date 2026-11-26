#!/bin/sh
# Install our git hooks (symlinks) into the setup's two code repos. Idempotent; refuses to replace a foreign hook.
SETUP=/home/tt201262/setups/2026-01-speech-llm
SRC=$SETUP/projects/i6_experiments/users/dorian_koch/git_hooks
for repo in "$SETUP/projects/i6_experiments" "$SETUP/projects/2025-10-speech-llm"; do
  dst=$repo/.git/hooks/pre-commit
  if [ -e "$dst" ] && [ "$(readlink "$dst")" != "$SRC/pre-commit" ]; then
    echo "$dst exists and is not ours: not replaced" >&2
    continue
  fi
  ln -sfn "$SRC/pre-commit" "$dst" && echo "installed $dst"
done
