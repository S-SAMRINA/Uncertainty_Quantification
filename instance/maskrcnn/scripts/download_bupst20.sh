#!/bin/bash
# Download BUP-ST20 (doi:10.60507/FK2/NUMVO1) on Bender.
# Usage:  bash scripts/download_bupst20.sh /path/to/BUPST20_raw [--with-depth]
# Default: RGB + annotations + small metadata (~27 GB). Depth (+5 GB) only with --with-depth.
set -euo pipefail

DEST=${1:?give destination dir}
WITH_DEPTH=${2:-}
API=https://bonndata.uni-bonn.de/api/access/datafile
mkdir -p "$DEST" && cd "$DEST"

# id  md5  filename
FILES="
13975 9e1281c84ef1f5824d196d1c8ec426a2 ReadMe.txt
13875 dcf653a6d147f9c6eb577b7f65ce000a train_valid_eval_splits.yaml
13876 ed212b2055b08b635f263320a42dec15 cam_params.yaml
13897 30831e1ba9bab6fbaa91fd347ce5d855 how_to_use_BUPST20.md
13899 aa1af827322e4ae5dc3f0dc668af7562 dataset_structure.md
13872 2ac75afc241e63577b6f02c9efcd4de4 bupst20_odometry.tar.gz
13873 006394bef43394378798f2c49304a9a8 bupst20_annotations.tar.gz
13867 ddc88c6f9dc72f1cbe6b534ec782d64c bupst20_rgb.tar.gz.aa
13869 81bc52858c4892402a1fedfe1ab90707 bupst20_rgb.tar.gz.ab
13866 93338ef9591e503e1dec8da6b604e2f9 bupst20_rgb.tar.gz.ac
13864 6e19dd2a7a0444d63ee08e473a84301d bupst20_rgb.tar.gz.ad
13865 74b70f880f50c033bf2971013079144a bupst20_rgb.tar.gz.ae
13863 252b920bac08bc0930a21a770569a738 bupst20_rgb.tar.gz.af
13868 abd54e3866adab851cb575d1d3a58d36 bupst20_rgb.tar.gz.ag
"
if [ "$WITH_DEPTH" = "--with-depth" ]; then
FILES="$FILES
13871 e02acce17d6b766c3b70f539541a23a0 bupst20_depth.tar.gz.aa
13870 a6b7214d30e3dd9b38d964a58fe71870 bupst20_depth.tar.gz.ab
"
fi

echo "$FILES" | while read -r id md5 name; do
  [ -z "$id" ] && continue
  if [ -f "$name" ] && echo "$md5  $name" | md5sum -c --quiet 2>/dev/null; then
    echo "[ok]   $name (already downloaded)"; continue
  fi
  echo "[get]  $name"
  # -C - resumes a partial download; retries for flaky connections
  curl -L --fail --retry 5 --retry-delay 10 -C - -o "$name" "$API/$id"
  echo "$md5  $name" | md5sum -c || { echo "MD5 mismatch for $name — delete it and rerun"; exit 1; }
done

echo
echo "Downloads done. Next:"
echo "  cd $DEST && cat bupst20_rgb.tar.gz.a* | tar -xzf -   # -> BUPST20/rgb (~75 GB)"
echo "  then delete the bupst20_rgb.tar.gz.a* parts to free ~30 GB"
echo "  DO NOT untar annotations (150 GB) — convert_to_coco.py reads the .tar.gz directly."
