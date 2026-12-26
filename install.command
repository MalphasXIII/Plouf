#!/bin/zsh
# Installe Plouf en un double-clic : vérifie le Mac, construit l'application, la met dans
# Applications et l'ouvre. Seul ou dans le dépôt. Ne demande jamais de mot de passe administrateur.
#
#   PLOUF_DEST=/dossier   installe ailleurs que dans /Applications
#   PLOUF_SOURCE=/dossier où copier les sources quand ce fichier est seul (~/Plouf-0.6.0)
#   PLOUF_OPEN=0          n'ouvre pas l'application à la fin
set -u
VERSION=0.6.0
REPO=MalphasXIII/Plouf
DEST=${PLOUF_DEST:-/Applications}
SOURCE=${PLOUF_SOURCE:-$HOME/Plouf-$VERSION}
HERE=${0:A:h}
LOG=$HOME/Library/Logs/Plouf/installation.log
mkdir -p "${LOG:h}"; : > "$LOG"

if [[ -t 1 ]]; then O=$'\e[38;5;214m' G=$'\e[90m' B=$'\e[1m' R=$'\e[31m' N=$'\e[0m'; else O= G= B= R= N=; fi
stop() {
  print "\n${R}  ✗ $1${N}"; shift
  for line in "$@"; do print "    $line"; done
  print
  [[ -t 0 ]] && read -sk "?  Une touche pour fermer."
  exit 1
}
ok() { print "${O}  ■${N} $1 ${G}${2:-}${N}"; }
# Lance une commande longue, son texte dans le journal, avec des carrés qui avancent.
work() {
  local title=$1 start=$SECONDS i=0 child; shift
  "$@" >> "$LOG" 2>&1 & child=$!
  trap "kill $child 2>/dev/null; print '\n  Arrêté.'; exit 130" INT TERM
  while kill -0 $child 2>/dev/null; do
    if [[ -t 1 ]]; then
      printf "\r  %s%s%s%s %s %s%d s%s " "$O" "${(l:$((i % 10 + 1))::■:)}" "$G" "${(l:$((9 - i % 10))::·:)}" "$N$title" "$G" $((SECONDS - start)) "$N"
    fi
    i=$((i + 1)); sleep 0.4
  done
  trap - INT TERM
  wait $child; local result=$?
  [[ -t 1 ]] && printf "\r\e[K"
  (( result == 0 )) && ok "$title" "$((SECONDS - start)) s"
  return $result
}

print "\n${O}${B}  P L O U F   $VERSION${N}\n${G}  Installation. Journal : ${LOG/#$HOME/~}${N}\n"

# 1. Le Mac
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || stop "Plouf demande un Mac Apple Silicon."
system=$(sw_vers -productVersion)
(( ${system%%.*} >= 27 )) || stop "Plouf demande macOS 27 ou plus récent." "Ce Mac est en $system."
ok "$(sysctl -n machdep.cpu.brand_string)" "$(( $(sysctl -n hw.memsize) / 1073741824 )) Go, macOS $system"

# 2. Les outils
xcodebuild -version >/dev/null 2>&1 || stop "Il manque Xcode." \
  "1. Installe Xcode depuis l'App Store et ouvre-le une fois." \
  "2. Si besoin : sudo xcode-select -s /Applications/Xcode.app" "3. Relance ce fichier."
xcode=$(xcodebuild -version | awk 'NR == 1 { print $2 }')
(( ${xcode%%.*} >= 26 )) || stop "Plouf demande Xcode 26 ou plus récent." "Version trouvée : $xcode."
if ! xcrun metal --version >/dev/null 2>&1; then
  print "  Il manque le compilateur Metal, qu'Apple fournit à part."
  answer=n; [[ -t 0 ]] && read -k 1 "answer?  Le télécharger depuis Apple maintenant ? (o/n) "
  print
  [[ $answer == [oOyY] ]] || stop "Le compilateur Metal est nécessaire." "Commande : xcodebuild -downloadComponent MetalToolchain"
  work "Compilateur Metal" xcodebuild -downloadComponent MetalToolchain || stop "Le téléchargement a échoué." "Détails : $LOG"
fi
ok "Xcode $xcode"
python=
for candidate in python3.13 python3.14 python3.12 python3 /opt/homebrew/bin/python3.{13,14,12}(N); do
  command -v $candidate >/dev/null 2>&1 || continue
  $candidate -c 'import sys; raise SystemExit(not ((3, 12) <= sys.version_info[:2] < (3, 15)))' 2>/dev/null && { python=$candidate; break; }
done
[[ -n $python ]] || stop "Il manque Python 3.12, 3.13 ou 3.14." \
  "Avec Homebrew : brew install python@3.13" "Sinon : https://www.python.org/downloads/macos/"
ok "$($python --version)"

# 3. Les sources : celles du dépôt où est ce fichier, sinon une copie neuve
if [[ -f $HERE/Makefile && -d $HERE/runtime && -e $HERE/.git ]]; then
  SOURCE=$HERE
elif [[ ! -e $SOURCE ]]; then
  fetch() {
    if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then gh repo clone $REPO "$SOURCE"
    else GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="ssh -o BatchMode=yes" git clone git@github.com:$REPO.git "$SOURCE" ||
      GIT_TERMINAL_PROMPT=0 git clone https://github.com/$REPO.git "$SOURCE"; fi
  }
  work "Copie des sources" fetch || stop "GitHub n'a pas donné les sources." \
    "Le dépôt est privé : il faut un compte GitHub invité, connecté sur ce Mac." \
    "Le plus simple : brew install gh && gh auth login" "Puis relance ce fichier."
elif [[ ! -f $SOURCE/Makefile || ! -e $SOURCE/.git ]]; then
  stop "$SOURCE existe déjà et n'est pas une copie de Plouf." "Renomme ce dossier, puis relance."
fi
ok "Sources" "${SOURCE/#$HOME/~}"
free=$(( $(df -k "$SOURCE" | awk 'NR == 2 { print $4 }') / 1048576 ))
(( free >= 6 )) || stop "Il faut 6 Go libres pour construire Plouf." "Il en reste $free."

# 4. Construire
cd "$SOURCE" || exit 1
work "Moteur Metal" make -j$(sysctl -n hw.ncpu) all PYTHON_CANDIDATES=$python || stop "Le moteur ne s'est pas construit." "Détails : $LOG"
work "Application" make app RELEASE_VERSION=$VERSION PYTHON_CANDIDATES=$python || stop "L'application ne s'est pas construite." "Détails : $LOG"

# 5. Installer, l'ancienne version à la corbeille
mkdir -p "$DEST" 2>/dev/null; [[ -w $DEST ]] || { DEST=$HOME/Applications; mkdir -p "$DEST"; }
target=$DEST/Plouf.app
if pgrep -f "^$target/Contents/MacOS/" >/dev/null; then
  stop "Plouf est ouvert." "Quitte-le, puis relance ce fichier. Tout est déjà construit : ce sera rapide."
fi
new=$DEST/.Plouf-$$.app
work "Copie dans ${DEST/#$HOME/~}" ditto dist/Plouf.app "$new" && codesign --verify --deep --strict "$new" 2>> "$LOG" ||
  { rm -rf "$new"; stop "La copie a échoué. Rien n'a été remplacé." "Détails : $LOG"; }
if [[ -e $target ]]; then
  old="$HOME/.Trash/Plouf $(date +%Y-%m-%d\ %Hh%M%S).app"
  mv "$target" "$old" || { rm -rf "$new"; stop "L'ancienne version n'a pas pu être mise à la corbeille."; }
  ok "Ancienne version" "dans la corbeille"
fi
mv "$new" "$target" || stop "La mise en place a échoué." "L'application construite est dans $SOURCE/dist."

print "\n${O}${B}  Plouf $VERSION est installé.${N}"
print "  Page Models : télécharger ou choisir un modèle. Puis Server : Start.\n"
[[ ${PLOUF_OPEN:-1} == 1 ]] && open "$target"
exit 0
