#!/bin/zsh
# Installs Plouf in one double-click: checks the Mac, builds the app, puts it in Applications and
# opens it. Works alone or from the repository. Never asks for an administrator password.
#
#   PLOUF_DEST=/folder    installs somewhere other than /Applications
#   PLOUF_SOURCE=/folder  where the sources go when this file is alone (~/Plouf-0.6.0)
#   PLOUF_OPEN=0          does not open the app at the end
set -u
VERSION=0.6.0
REPO=MalphasXIII/Plouf
DEST=${PLOUF_DEST:-/Applications}
SOURCE=${PLOUF_SOURCE:-$HOME/Plouf-$VERSION}
HERE=${0:A:h}
LOG=$HOME/Library/Logs/Plouf/install.log
mkdir -p "${LOG:h}"; : > "$LOG"

if [[ -t 1 ]]; then O=$'\e[38;5;214m' G=$'\e[90m' B=$'\e[1m' R=$'\e[31m' N=$'\e[0m'; else O= G= B= R= N=; fi
stop() {
  print "\n${R}  ✗ $1${N}"; shift
  for line in "$@"; do print "    $line"; done
  print
  [[ -t 0 ]] && read -sk "?  Press any key to close."
  exit 1
}
ok() { print "${O}  ■${N} $1 ${G}${2:-}${N}"; }
# Runs a long command, its output in the log, with squares that move on.
work() {
  local title=$1 start=$SECONDS i=0 child full=■■■■■■■■■■ empty=··········; shift
  "$@" >> "$LOG" 2>&1 & child=$!
  trap "kill $child 2>/dev/null; print '\n  Stopped.'; exit 130" INT TERM
  while kill -0 $child 2>/dev/null; do
    if [[ -t 1 ]]; then
      printf "\r  %s%s%s%s %s %s%d s%s " "$O" "${full:0:$((i % 10 + 1))}" "$G" "${empty:0:$((9 - i % 10))}" "$N$title" "$G" $((SECONDS - start)) "$N"
    fi
    i=$((i + 1)); sleep 0.4
  done
  trap - INT TERM
  wait $child; local result=$?
  [[ -t 1 ]] && printf "\r\e[K"
  (( result == 0 )) && ok "$title" "$((SECONDS - start)) s"
  return $result
}

print "\n${O}${B}  P L O U F   $VERSION${N}\n${G}  Installer. Log: ${LOG/#$HOME/~}${N}\n"

# 1. The Mac
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || stop "Plouf needs an Apple Silicon Mac."
system=$(sw_vers -productVersion)
(( ${system%%.*} >= 27 )) || stop "Plouf needs macOS 27 or later." "This Mac runs $system."
ok "$(sysctl -n machdep.cpu.brand_string)" "$(( $(sysctl -n hw.memsize) / 1073741824 )) GB, macOS $system"

# 2. The tools
xcodebuild -version >/dev/null 2>&1 || stop "Xcode is missing." \
  "1. Install Xcode from the App Store and open it once." \
  "2. If needed: sudo xcode-select -s /Applications/Xcode.app" "3. Run this file again."
xcode=$(xcodebuild -version | awk 'NR == 1 { print $2 }')
(( ${xcode%%.*} >= 26 )) || stop "Plouf needs Xcode 26 or later." "Found: $xcode."
if ! xcrun metal --version >/dev/null 2>&1; then
  print "  The Metal compiler is missing. Apple ships it separately."
  answer=n; [[ -t 0 ]] && read -k 1 "answer?  Download it from Apple now? (y/n) "
  print
  [[ $answer == [yY] ]] || stop "The Metal compiler is required." "Command: xcodebuild -downloadComponent MetalToolchain"
  work "Metal compiler" xcodebuild -downloadComponent MetalToolchain || stop "The download failed." "Details: $LOG"
fi
ok "Xcode $xcode"
python=
for candidate in python3.13 python3.14 python3.12 python3 /opt/homebrew/bin/python3.{13,14,12}(N); do
  command -v $candidate >/dev/null 2>&1 || continue
  $candidate -c 'import sys; raise SystemExit(not ((3, 12) <= sys.version_info[:2] < (3, 15)))' 2>/dev/null && { python=$candidate; break; }
done
[[ -n $python ]] || stop "Python 3.12, 3.13 or 3.14 is missing." \
  "With Homebrew: brew install python@3.13" "Otherwise: https://www.python.org/downloads/macos/"
ok "$($python --version)"

# 3. The sources: the repository this file is in, else a fresh copy
if [[ -f $HERE/Makefile && -d $HERE/runtime && -e $HERE/.git ]]; then
  SOURCE=$HERE
elif [[ ! -e $SOURCE ]]; then
  fetch() {
    if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then gh repo clone $REPO "$SOURCE"
    else GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="ssh -o BatchMode=yes" git clone git@github.com:$REPO.git "$SOURCE" ||
      GIT_TERMINAL_PROMPT=0 git clone https://github.com/$REPO.git "$SOURCE"; fi
  }
  work "Fetching the sources" fetch || stop "GitHub did not hand over the sources." \
    "The repository is private: this Mac must be signed in to an invited GitHub account." \
    "Easiest way: brew install gh && gh auth login" "Then run this file again."
elif [[ ! -f $SOURCE/Makefile || ! -e $SOURCE/.git ]]; then
  stop "$SOURCE already exists and is not a copy of Plouf." "Rename that folder, then run this file again."
fi
ok "Sources" "${SOURCE/#$HOME/~}"
free=$(( $(df -k "$SOURCE" | awk 'NR == 2 { print $4 }') / 1048576 ))
(( free >= 6 )) || stop "Building Plouf takes 6 GB of free space." "$free GB left."

# 4. Build
cd "$SOURCE" || exit 1
work "Metal engine" make -j$(sysctl -n hw.ncpu) all PYTHON_CANDIDATES=$python || stop "The engine did not build." "Details: $LOG"
work "App" make app RELEASE_VERSION=$VERSION PYTHON_CANDIDATES=$python || stop "The app did not build." "Details: $LOG"

# 5. Install, the previous version to the Trash
mkdir -p "$DEST" 2>/dev/null; [[ -w $DEST ]] || { DEST=$HOME/Applications; mkdir -p "$DEST"; }
target=$DEST/Plouf.app
if pgrep -f "^$target/Contents/MacOS/" >/dev/null; then
  stop "Plouf is open." "Quit it, then run this file again. Everything is built: it will be quick."
fi
new=$DEST/.Plouf-$$.app
work "Copy to ${DEST/#$HOME/~}" ditto dist/Plouf.app "$new" && codesign --verify --deep --strict "$new" 2>> "$LOG" ||
  { rm -rf "$new"; stop "The copy failed. Nothing was replaced." "Details: $LOG"; }
if [[ -e $target ]]; then
  old="$HOME/.Trash/Plouf $(date +%Y-%m-%d\ %H.%M.%S).app"
  mv "$target" "$old" || { rm -rf "$new"; stop "The previous version could not be moved to the Trash."; }
  ok "Previous version" "in the Trash"
fi
mv "$new" "$target" || stop "The last step failed." "The built app is in $SOURCE/dist."
rm -rf dist/Plouf.app  # Spotlight would show this copy as a second Plouf

print "\n${O}${B}  Plouf $VERSION is installed.${N}"
print "  Models page: download or pick a model. Then Server: Start.\n"
[[ ${PLOUF_OPEN:-1} == 1 ]] && open "$target"
exit 0
