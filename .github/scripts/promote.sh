#!/usr/bin/env bash
# Move the tested commit into the next branch and push it. Used by workflows/promote.yml.
#   usage: promote.sh <commit-sha> <target-branch>
# Writes sha=<new head of the target> to $GITHUB_OUTPUT so the next step tests exactly that.
# Everything is inside main() so bash has read the whole script before it switches branches.
set -euo pipefail

main() {
  local sha="$1" target="$2"

  git config user.name "github-actions[bot]"
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

  if git ls-remote --exit-code --heads origin "$target" >/dev/null; then
    git fetch origin "$target"
    git checkout -B "$target" FETCH_HEAD
    if git merge-base --is-ancestor "$sha" HEAD; then
      echo "$target already contains ${sha::7} - nothing to promote."
    else
      # Fast-forward keeps the branches identical; a merge commit only if the target
      # has commits of its own.
      git merge --ff-only "$sha" || git merge --no-edit -m "Promote ${sha::7} to $target" "$sha"
      git push origin "HEAD:$target"
    fi
  else
    echo "$target does not exist yet - creating it at ${sha::7}."
    git checkout -B "$target" "$sha"
    git push origin "HEAD:$target"
  fi

  echo "sha=$(git rev-parse HEAD)" >>"$GITHUB_OUTPUT"
}

main "$@"
