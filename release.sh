#!/bin/sh
# release.sh [base URL]: what a release holds, into dist/: the wheel, and pagepair-<version>.txt, every package of a
# PagePair with its exact version and checksums, PagePair's own wheel among them at the base URL (the GitHub release's when
# none is given), and pagepair.rb, the Homebrew formula for them. `uv pip sync --require-hashes` installs from the list
# alone. Needs uv. It publishes nothing.
set -eu
cd "$(dirname "$0")"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
base=${1:-https://github.com/kano5266/pagepair/releases/download/v$version}
wheel=pagepair-$version-py3-none-any.whl
list=pagepair-$version.txt
rm -rf build/lib build/bdist.* dist
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) uv build --quiet --wheel --out-dir dist
{
  uv export --quiet --locked --no-dev --no-emit-project --no-header --no-annotate --format requirements.txt
  printf 'pagepair @ %s/%s --hash=sha256:%s\n' "$base" "$wheel" "$(shasum -a 256 "dist/$wheel" | cut -d' ' -f1)"
} > "dist/$list"
sed "s|@VERSION@|$version|g; s|@BASE@|$base|; s|@SUM@|$(shasum -a 256 "dist/$list" | cut -d' ' -f1)|" pagepair.rb.in > dist/pagepair.rb
cd dist && shasum -a 256 "$wheel" "$list"
