# Keep the stable install path so an already-running shell survives upgrades.
set -g __plouf_completion_source (builtin realpath -s -- (status filename))

function __plouf_models
    # The helper beside the script's current target, found again each time.
    set -l helper (path dirname -- (path resolve -- $__plouf_completion_source))/models
    test -x $helper
    and $helper
end

# As in Bash and Zsh: only the value of --model, and only after `plouf serve`.
function __plouf_model_value
    set -l words (commandline -opc)
    test "$words[2]" = serve
    and not string match -qr -- '^-[^=]*$' (commandline -ct)
end

function __plouf_local_file_value
    set -l words (commandline -opc)
    test "$words[2]" = serve; or return 1
    contains -- -- $words[3..-1]; and return 1
    contains -- "$words[-1]" --model-dir --draft-model --mmproj --lora --chat-template-file
    or string match -qr -- '^--(model-dir|draft-model|mmproj|lora|chat-template-file)=' (commandline -ct)
end

complete -c plouf -f
complete -c plouf -n 'test (count (commandline -opc)) -eq 1' -a 'serve claude codex opencode hermes pi'
complete -c plouf -n __plouf_model_value -l model -x -a '(__plouf_models)'
complete -c plouf -n __plouf_local_file_value -F
