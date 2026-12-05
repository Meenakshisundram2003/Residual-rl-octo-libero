
#!/bin/bash

# baseline-FAIL vs residual-SUCCESS side-by-side clips using the ffmpeg CLI (no imageio)

set -u

BASE=$1; RES=$2; OUT=$3; MAX=${4:-10}

mkdir -p "$OUT"

FF=${FF:-$(/scratch/$USER/envs/libero/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")}

FONT=$(ls /usr/share/fonts/dejavu/DejaVuSans.ttf /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf 2>/dev/null | head -1)

n=0

for b in "$BASE"/state*_seed*_fail.mp4; do

  [ -e "$b" ] || continue

  key=$(basename "$b" _fail.mp4)

  r="$RES/${key}_success.mp4"

  [ -e "$r" ] || continue

  o="$OUT/${key}_side_by_side.mp4"

  if [ -n "$FONT" ]; then

    F="[0:v]pad=iw:ih+16:0:16:black,drawtext=fontfile=$FONT:text='Baseline (Octo)\: FAIL':x=4:y=2:fontsize=12:fontcolor=white[a];[1:v]pad=iw:ih+16:0:16:black,drawtext=fontfile=$FONT:text='Octo + residual\: SUCCESS':x=4:y=2:fontsize=12:fontcolor=white[b];[a][b]hstack=inputs=2,pad=iw+16:ih:8:0:white"

  else

    F="[0:v][1:v]hstack=inputs=2"

  fi

  "$FF" -y -loglevel error -i "$b" -i "$r" -filter_complex "$F" -c:v libx264 -pix_fmt yuv420p "$o" 2>/dev/null || "$FF" -y -loglevel error -i "$b" -i "$r" -filter_complex "[0:v][1:v]hstack=inputs=2" -c:v libx264 -pix_fmt yuv420p "$o"

  if [ -s "$o" ]; then echo "made $o"; n=$((n+1)); else echo "FAILED $key"; fi

  [ $n -ge $MAX ] && break

done

echo "$n side-by-side clips in $OUT"

