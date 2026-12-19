#!/usr/bin/env bash
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
test_dir=$(mktemp -d)
trap 'rm -f -- "$test_dir/videostab" "$test_dir/a clip.mov" "$test_dir/calls" "$test_dir/expected" "$test_dir/stdout" "$test_dir/stderr"; rmdir -- "$test_dir"' EXIT

cat > "$test_dir/videostab" <<'EOF'
#!/usr/bin/env bash
set -eu
input=$1
shift
mode= engine= method=- output=
while (( $# )); do
    case "$1" in
        -mode) mode=$2 ;;
        -engine) engine=$2 ;;
        -method) method=$2 ;;
        -o) output=$2 ;;
        *) printf 'Unexpected argument: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift 2
done
printf '%s|%s|%s|%s|%s\n' "$input" "$mode" "$engine" "$method" "$output" >> "$CALLS"
[[ "$method" != homography ]]
EOF
chmod +x "$test_dir/videostab"
touch "$test_dir/a clip.mov"

if CALLS="$test_dir/calls" BUILD_DIR="$test_dir" \
    "$script_dir/test/run-all.sh" "$test_dir/a clip.mov" PaddingX \
    > "$test_dir/stdout" 2> "$test_dir/stderr"; then
    printf 'Expected a nonzero exit after a failed run\n' >&2
    exit 1
fi

for method in similarity homography phase-similarity phase; do
    printf '%s|paddingx|OpenCV|%s|%s\n' "$test_dir/a clip.mov" "$method" \
        "$test_dir/a clip-paddingx-opencv-$method.mp4" >> "$test_dir/expected"
done
for engine in FilmCraft FFmpeg; do
    printf '%s|paddingx|%s|-|%s\n' "$test_dir/a clip.mov" "$engine" \
        "$test_dir/a clip-paddingx-${engine,,}.mp4" >> "$test_dir/expected"
done
diff -u "$test_dir/expected" "$test_dir/calls"
grep -q 'Failed: OpenCV homography' "$test_dir/stderr"
grep -q '1 stabilization run(s) failed' "$test_dir/stderr"
