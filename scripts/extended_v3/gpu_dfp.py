"""Run the published TF2DeepFloorplan SavedModel on CUDA. Save full resolution class maps."""
import os,time,hashlib,json
from pathlib import Path
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"]="true"
import tensorflow as tf
import numpy as np
from PIL import Image
with open('dfp_model.zip','rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='7791f0d4bc4c01375a4bc409cb983d200be4b5e04e370e12d0ddc9413d2b9590'
dev=tf.config.list_physical_devices('GPU')
assert dev, "CUDA GPU required"
gpu=tf.config.experimental.get_device_details(dev[0])['device_name']
print(tf.__version__,gpu,flush=True)
out=Path('dfp_raw')
out.mkdir(exist_ok=True)
with tf.device('/GPU:0'):
    model=tf.saved_model.load('dfp/model/store')
    func=model.signatures["serving_default"]
    print(func.structured_input_signature,func.structured_outputs,flush=True)
    files=sorted(Path('input').glob('*.png'))
    assert len(files)==140
    for f in files:
        dest=out/f.name
        if dest.exists(): continue
        start=time.time()
        im=np.asarray(Image.open(f).convert('RGB'))
        x=tf.image.resize(tf.convert_to_tensor(im),[512,512])/255.
        pred=func(x[None])
        assert all('GPU:0' in a.device for a in pred.values())
        maps={a.shape[-1]:tf.argmax(tf.image.resize(a,im.shape[:2]),axis=-1)[0].numpy().astype('uint8') for a in pred.values()}
        assert set(maps)=={3,9}
        Image.fromarray(np.stack([maps[9],maps[3],np.zeros_like(maps[3])],axis=-1)).save(dest)
        print(f.name,round(time.time()-start,3),tf.config.experimental.get_memory_info('GPU:0')['peak'],np.unique(maps[9]),flush=True)
        if os.environ.get('SMOKE') and f.stem=='002': break
print('done',len(list(out.glob('*.png'))))
