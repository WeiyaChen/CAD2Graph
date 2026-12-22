"""Cross-check the optimized mask decoder against the cited TF2 port and test world coordinates."""
from pathlib import Path
from typing import Tuple
from scipy import ndimage
import numpy as np
import json,cv2,ast,warnings,hashlib
from PIL import Image
from extract import BASE,post_dfp,CoordinateFrame,convert
def reference():
    # Read only the four published NumPy/OpenCV functions, without importing TensorFlow.
    src=BASE/'assets/TF2DeepFloorplan/src/dfp'
    env=dict(np=np,cv2=cv2,ndimage=ndimage,Tuple=Tuple)
    for file in ['utils/util.py','deploy.py']:
        source=(src/file).read_text('utf8')
        for func in ast.parse(source).body:
            if isinstance(func,ast.FunctionDef) and func.name in ('flood_fill','refine_room_region','fill_break_line','post_process'):
                exec(compile(ast.Module(body=[func],type_ignores=[]),file,'exec'),env)
    return env['post_process']
def test_maps():
    ref=reference()
    rng=np.random.default_rng(42)
    for i in range(24):
        r=rng.integers(0,7,(7,9),dtype='uint8').repeat(10,0).repeat(10,1)
        b=rng.choice([0,1,2],r.shape,p=[.95,.02,.03]).astype('uint8')
        r[:8,:]=0
        r[:,20:40]=0
        b[15:25,:]=2
        b[:,50]=1
        if i==0: r[:]=0
        if i==1: b[:]=0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rr,bb=ref(r[:,:,None].astype('float32'),b[:,:,None].astype('float32'),r.shape)
        rr[bb!=0]=0
        assert np.array_equal(rr.squeeze(),post_dfp(r,b)),i
def test_frames():
    rows=json.loads((BASE/'images.json').read_text('utf8'))
    assert len(rows)==140
    for meta in rows:
        f=BASE/'input'/meta['image']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['image_sha256']
        assert list(Image.open(f).size)==meta['size'] and not meta['uses_gt']
        x,y,w,h=meta['cropped_view']
        m=meta['scale']
        ref=meta['drawing_y_reference']
        fr=CoordinateFrame('svg',x,y,w,h,m,ref)
        assert np.allclose(fr.normalized_to_world([0.,0.]),[x/m,(ref-y)/m])
        assert np.allclose(fr.normalized_to_world([1.,1.]),[(x+w)/m,(ref-y-h)/m])
        for dim in (512,1024):
            wh=np.array(meta['size'])
            new=wh*dim/max(wh)
            size=new.astype(int) if dim==512 else new
            off=(dim-size)//2 if dim==512 else 0
            norm=np.array([.3,.7])
            px=norm*size+off
            assert np.allclose(fr.normalized_to_world((px-off)/size),[(x+w*.3)/m,(ref-y-h*.7)/m])
if __name__=='__main__':
    test_maps()
    test_frames()
    print("PASS 24 source parity tests, 140 image hashes and frame transforms")
