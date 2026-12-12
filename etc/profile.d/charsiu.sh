# Suggest the setup once, on the first interactive login, and never again.
#
# It does NOT auto-run a full-screen wizard at every login -- that is hostile
# on a board people ssh into to do other things. It runs once, and only on a
# real terminal, and only when charsiu has never been set up.
case "$-" in *i*) ;; *) return 2>/dev/null || true ;; esac
[ -t 0 ] && [ -t 1 ] || return 2>/dev/null || true
# The setup marks itself done beside the config it wrote, which for anybody
# but root is ~/.charsiu: checking /etc alone kept this line coming back at
# every login after the setup had been finished.
[ -e /etc/charsiu/.setup-done ] && return 2>/dev/null || true
[ -e "${CHARSIU_HOME:-$HOME/.charsiu}/.setup-done" ] && return 2>/dev/null || true
# A MODEL IN THE CONFIG IS SET UP TOO. Only the setup walk writes the stamp;
# the installer or `charsiu pull` can write [model] path, and then a bare
# charsiu goes to the home screen, never writes the stamp, and this line
# came back at every login for good. The config charsiu reads is the user's
# when there is one, else /etc's.
_charsiu_ini="${CHARSIU_HOME:-$HOME/.charsiu}/config.ini"
[ -r "$_charsiu_ini" ] || _charsiu_ini=/etc/charsiu/config.ini
if [ -r "$_charsiu_ini" ] && [ -n "$(awk -F= '
	/^[[:space:]]*\[/ { s = $0; gsub(/[][[:space:]]/, "", s); next }
	s == "model" { k = $1; gsub(/[[:space:]]/, "", k)
		if (k == "path") { v = substr($0, index($0, "=") + 1); gsub(/^[[:space:]]+|[[:space:]]+$/, "", v); print v; exit } }
	' "$_charsiu_ini" 2>/dev/null)" ]; then
	unset _charsiu_ini; return 2>/dev/null || true
fi
unset _charsiu_ini
command -v charsiu-config >/dev/null 2>&1 || return 2>/dev/null || true
printf '\n  charsiu is not set up yet. Type %scharsiu%s to start.\n\n' \
       "$(printf '\033[1m')" "$(printf '\033[0m')"
