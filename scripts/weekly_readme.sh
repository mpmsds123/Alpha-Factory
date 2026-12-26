#!/bin/zsh
# Weekly README update for this repository and the sibling scanner, run by launchd on Sundays
# at 21:30 Pacific, after both daily runs end. It works in its own clones under
# ~/.alpha_factory/weekly, so a running program and uncommitted work are never touched, and
# it pushes only README.md. launchd may not read ~/Desktop from a shell (Python may), so the job
# starts this file from its own clone and git never touches the Desktop folders. Each repository is independent: one failing does not stop the other.
#   DRY_RUN=1 scripts/weekly_readme.sh    everything except the push
setopt no_unset
cd "$HOME"
FACTORY_DIR="$HOME/Desktop/brain-alpha-pipeline"
SCANNER_DIR="$HOME/Desktop/因子挖掘/scanner"
WORK="$HOME/.alpha_factory/weekly"
NAME="mpmsds123"
EMAIL="332281884+mpmsds123@users.noreply.github.com"

# The week ends on the last Sunday, also when the Mac was asleep and the job runs late.
DAY=$(date -v-"$(( $(date +%u) % 7 ))"d +%F)
mkdir -p "$WORK"
echo "===== weekly README, week ending $DAY, $(date '+%F %T')"

notify() { osascript -e "display notification \"$1\" with title \"Weekly README\"" >/dev/null 2>&1; }

# clone <repository> <name>: a clean clone of origin/main in $WORK/<name>
clone() {
  local url dir="$WORK/$2"
  url="https://github.com/$NAME/$1.git"
  if [[ ! -d "$dir/.git" ]]; then git clone -q "$url" "$dir" || return 1; fi
  git -C "$dir" fetch -q origin main && git -C "$dir" checkout -q -f -B main origin/main \
    && git -C "$dir" reset -q --hard origin/main \
    && git -C "$dir" config user.name "$NAME" && git -C "$dir" config user.email "$EMAIL"
}

# publish <dir>: commit and push, only if README.md alone changed
publish() {
  local changed
  changed=$(git -C "$1" -c core.quotepath=off status --porcelain)
  if [[ -z "$changed" ]]; then echo "already current"; return 0; fi
  if [[ "$changed" != " M README.md" ]]; then echo "unexpected changes: $changed"; return 1; fi
  git -C "$1" commit -q -m "Weekly README $DAY" -- README.md || return 1
  if [[ -n "${DRY_RUN:-}" ]]; then echo "dry run, not pushed"; return 0; fi
  git -C "$1" push -q origin main
}

factory() {
  local dir="$WORK/factory" venv="$FACTORY_DIR/.venv/bin"
  clone Alpha-Factory factory || return 1
  "$venv/python" -m alpha_orchestrator.factory.cli weekly --write --day "$DAY" --config "$dir/factory.yaml" || return 1
  (cd "$dir" && "$venv/python" -m pytest -q --no-cov tests/test_public_files.py) || return 1
  publish "$dir"
}

scanner() {
  local dir="$WORK/scanner"
  clone alpha-scanner-dev scanner || return 1
  (cd "$dir" && python3 -m bscan.weekly_readme README.md --runs "$SCANNER_DIR/runs" --day "$DAY") || return 1
  publish "$dir"
}

failed=()
echo "-- factory"; factory || failed+=(factory)
echo "-- scanner"; scanner || failed+=(scanner)
if (( ${#failed} )); then
  echo "FAILED: $failed"; notify "Not updated: $failed. See ~/.alpha_factory/logs/weekly_readme.log"; exit 1
fi
notify "Both READMEs are up to date"
