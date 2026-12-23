#!/bin/zsh
cd ~/Plouf-mtp; make -j10 build/plouf build/plouf.metallib build/host-step.metallib > /tmp/claude-501/mk-mtp.log 2>&1 && echo compile || /usr/bin/grep -E "error:|\*\*\*" /tmp/claude-501/mk-mtp.log | head -30
