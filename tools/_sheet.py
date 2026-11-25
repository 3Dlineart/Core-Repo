import cv2, glob, numpy as np, os
paths = sorted(glob.glob('tests/real/*.jpg')) + ['tests/images/portrait.png','tests/images/dog.png','tests/images/cat.png','tests/images/house.png'] + sorted(glob.glob('.cloud-attachments/*.webp'))
tiles=[]
for p in paths:
    im=cv2.imread(p)
    if im is None: print('unreadable',p); continue
    h,w=im.shape[:2]; s=min(1.0, 300.0/max(h,w))
    t=cv2.resize(im,(max(1,int(w*s)),max(1,int(h*s))))
    canvas=np.full((360,320,3),255,np.uint8)
    y=(340-t.shape[0])//2
    canvas[10:10+t.shape[0],(320-t.shape[1])//2:(320-t.shape[1])//2+t.shape[1]]=t
    cv2.putText(canvas, os.path.basename(p)[:34], (6,355), cv2.FONT_HERSHEY_SIMPLEX, 0.42,(0,0,0),1,cv2.LINE_AA)
    tiles.append(canvas)
for i in range(0,len(tiles),4):
    row=tiles[i:i+4]
    while len(row)<4: row.append(np.full((360,320,3),255,np.uint8))
    cv2.imwrite(f'.tmp_sheet_{i//4}.png', np.hstack(row))
print('tiles',len(tiles))
