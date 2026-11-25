"""Human-review images; never used as model input."""
from PIL import Image,ImageDraw,ImageFont
import numpy as np

def font(size):
    try:return ImageFont.truetype('DejaVuSans.ttf',size)
    except OSError:return ImageFont.load_default(size=size)

def make_figure(path,image_id,rgb,target,predictions,metrics,kind,demo=False):
    names=list(predictions)
    width=5*256;height=350
    canvas=Image.new('RGB',(width,height),'white');d=ImageDraw.Draw(canvas)
    banner=('SYNTHETIC DEMO - NOT MODEL RESULTS | ' if demo else '')+f'{kind.upper()} | {image_id}'
    d.text((10,8),banner,fill='black',font=font(17))
    columns=[('Original',rgb),('Ground truth',Image.fromarray(target.astype(np.uint8)*255).convert('RGB'))]
    for name in names:columns.append((name,Image.fromarray(predictions[name].astype(np.uint8)*255).convert('RGB')))
    for j,(name,tile) in enumerate(columns):
        d.text((j*256+8,38),name[:26],fill='black',font=font(17));canvas.paste(tile,(j*256,65))
        if j>=2:
            s=metrics[names[j-2]];d.text((j*256+8,328),f'IoU {s["iou"]:.3f}  Dice {s["dice"]:.3f}',fill='black',font=font(14))
    canvas.save(path)
