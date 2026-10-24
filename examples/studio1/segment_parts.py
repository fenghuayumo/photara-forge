import os
import json
from pathlib import Path
import numpy as np
from PIL import Image
from photara_forge.reference.learned_backends import Sam3Backend
out=Path(os.environ.get('PHOTARA_PART_MASKS_OUT','outputs/studio1_part_masks'));out.mkdir(exist_ok=True)
rgb=np.array(Image.open(os.environ['PHOTARA_REFERENCE_IMAGE']).convert('RGB'))
sam=Sam3Backend(os.environ['PHOTARA_SAM_CHECKPOINT'],threshold=.35)
metadata={}
for name,prompt in [('island','laboratory island workbench'),('cupboard','wall mounted cabinet'),('exhaust','red and white articulated laboratory extraction arm'),('countertop','black laboratory island countertop')]:
 result=sam.segment(rgb,prompt)
 if not len(result.masks):
  metadata[name]={'prompt':prompt,'status':'no_instance'};continue
 for i,mask in enumerate(result.masks):Image.fromarray(mask.astype(np.uint8)*255).save(out/f'{name}_candidate_{i}.png')
 # Studio1-specific verified instance: countertop 0 is the central island;
 # the highest-confidence countertop instance belongs to the wall counter.
 selected=0 if name=='countertop' else int(np.argmax(result.scores));mask=result.masks[selected]
 Image.fromarray(mask.astype(np.uint8)*255).save(out/f'{name}.png')
 metadata[name]={'prompt':prompt,'scores':result.scores.tolist(),'selected':selected,'pixels':int(mask.sum())}
 print(name,metadata[name],flush=True)
sam.close();(out/'sam_receipt.json').write_text(json.dumps(metadata,indent=2))
