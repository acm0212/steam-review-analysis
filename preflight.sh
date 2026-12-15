#!/usr/bin/env bash
set -u

project="$HOME/steam-review-work"
mkdir -p "$project"
if ! cd "$project"; then
    exit 1
fi

printf 'Project location\n'
pwd -P
printf '\nCourse storage quota\n'
if command -v quotavstor >/dev/null 2>&1; then
    quotavstor csds438
else
    printf 'quotavstor is not available in this shell.\n'
fi

printf '\nFilesystem space (separate from the course quota)\n'
df -h "$project"
printf '\nCPU partition limits\n'
sinfo -p markov_cpu -o '%P %l %m %c'
printf '\nAvailable Python modules\n'
if type module >/dev/null 2>&1; then
    module avail Python/ 2>&1
else
    printf 'The module command is not available in this shell.\n'
fi
printf '\nCurrent Python\n'
python3 --version 2>&1
printf '\nProject permissions\n'
getfacl -p "$project"
