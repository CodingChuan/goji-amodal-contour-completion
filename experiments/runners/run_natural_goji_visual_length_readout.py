"""Read exact pixel chords only after source validity and recognition are confirmed."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stereo_goji.draft5_internal_chord import longest_internal_chord_optimized, supercover_pixels

RECOGNITION = {'recognized', 'unrecognized', 'unresolved'}


def summarize(rows):
    seen = set()
    eligible = recognized = invalid = 0
    for row in rows:
        view = row['view']
        if view in seen:
            raise ValueError(f'duplicate review record: {view}')
        seen.add(view)
        validity, status = row['validity'], row['recognition_status']
        if validity == 'invalid':
            if status is not None or not row.get('validity_reason'):
                raise ValueError(f'invalid view requires only a source validity reason: {view}')
            invalid += 1
        elif validity == 'valid' and status in RECOGNITION:
            eligible += 1
            recognized += status == 'recognized'
        else:
            raise ValueError(f'invalid review status: {view}')
    return dict(valid=eligible, invalid=invalid, recognized=recognized,
                not_recognized=eligible-recognized,
                recognition_rate=recognized/eligible if eligible else None,
                meets_90_percent=(10*recognized >= 9*eligible) if eligible else None)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_bound(row, kind, mode):
    path = ROOT / row[f'{kind}_path']
    if sha256(path) != row[f'{kind}_sha256']:
        raise ValueError(f'{kind} hash mismatch: {row["view"]}')
    with Image.open(path) as source:
        return np.asarray(source.convert(mode))


def read_line(row):
    if row['validity'] != 'valid' or row['recognition_status'] != 'recognized':
        return dict(status='not_requested', length_px=None, endpoints_xy=None)
    mask = read_bound(row, 'mask', 'L')
    solved = longest_internal_chord_optimized(mask, time_limit_seconds=2)
    chord = solved.chord
    if not (solved.optimality_proven and chord.valid):
        return dict(status='readout_failed', length_px=None, endpoints_xy=None,
                    reason=chord.reason or solved.status)
    endpoints = chord.start_xy, chord.end_xy
    if not all(mask[y, x] for x, y in supercover_pixels(*endpoints)):
        raise RuntimeError(f'longest chord crossed background: {row["view"]}')
    return dict(status='drawn', length_px=chord.length_px, endpoints_xy=endpoints)


def draw_line(row, line, output):
    rgb = read_bound(row, 'image', 'RGB')
    crop = row.get('display_crop_xyxy', (0, 0, rgb.shape[1], rgb.shape[0]))
    photo = Image.fromarray(rgb).crop(tuple(crop))
    width, height = photo.size
    photo = photo.resize((width*3,height*3), Image.Resampling.BICUBIC)
    shift = np.array(crop[:2])
    points = [tuple((np.array(xy)-shift)*3) for xy in line['endpoints_xy']]
    draw = ImageDraw.Draw(photo)
    draw.line(points, fill='#1af1fa', width=5)
    for x,y in points:
        draw.ellipse((x-5,y-5,x+5,y+5),fill='#1af1fa',outline='#123642',width=2)
    photo.save(output)


def overview(items, output):
    if not items:
        return
    columns = 4
    cell_w,cell_h = 245,300
    page = Image.new('RGB', (columns*cell_w, ((len(items)+columns-1)//columns)*cell_h), '#edf1f5')
    label = ImageDraw.Draw(page)
    font = ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',18)
    for i,(view,path,line) in enumerate(items):
        x,y=(i%columns)*cell_w,(i//columns)*cell_h
        label.text((x+12,y+8),f'{view} · {line["length_px"]:.1f} px',font=font,fill='#203449')
        with Image.open(path) as original:
            image=original.copy()
        image.thumbnail((cell_w-12,cell_h-40))
        page.paste(image,(x+(cell_w-image.width)//2,y+33))
    page.save(output)


def run(manifest, output):
    started=time.monotonic()
    document=json.loads(manifest.read_text())
    rows=document['rows']
    summary=summarize(rows)
    output.mkdir(exist_ok=False)
    plots=output/'length_lines'
    plots.mkdir()
    results=[]
    items=[]
    for row in rows:
        if time.monotonic()-started > 58:
            raise TimeoutError('readout budget exceeded')
        line=read_line(row)
        record=dict(view=row['view'],validity=row['validity'],recognition_status=row['recognition_status'],
                    validity_reason=row.get('validity_reason'),**line)
        if line['status']=='drawn':
            target=plots/f"{row['view']}.png"
            draw_line(row,line,target)
            record['line_image_sha256']=sha256(target)
            items.append((row['view'],target,line))
        results.append(record)
    overview(items,output/'length_lines_overview.png')
    receipt=dict(evaluation_kind=document['evaluation_kind'],summary=summary,drawn=len(items),
                 manifest_sha256=sha256(manifest),elapsed_seconds=time.monotonic()-started,rows=results)
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({**summary,'drawn':len(items)},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.manifest,args.output)
