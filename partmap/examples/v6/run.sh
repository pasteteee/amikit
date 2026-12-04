#!/bin/sh
# usage: run.sh <toy> ; writes /mnt/project-files/part-maps/v6/<toy>
cd "$(dirname "$0")" && python3 "$1.py" >/dev/null && cd /home/user && \
AMIKIT_MODELS=${AMIKIT_MODELS:-/tmp/models} python3 -m amikit.partmap.segment amikit/partmap/examples/v6/$1/labels.json /tmp/pm6/$1 | grep -E "FAIL|wrote" && \
python3 -c "
from PIL import Image; import time; im=Image.open('/tmp/pm6/$1/sheet.png'); w=im.width; h=min(im.height,1070); p='/tmp/t/c6_$1_%d.png'%time.time(); im.crop((0,0,w,h)).resize((1400,int(1400*h/w))).save(p); print(p)"
