import sys,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import scores,binary,index_predictions,load_annotations,write_csv

class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((256,256),np.uint8);self.a[0,:4]=1
    def test_perfect(self):self.assertEqual(scores(self.a,self.a)['iou'],1)
    def test_disjoint(self):
        b=np.zeros_like(self.a);b[1,:4]=255
        self.assertEqual(scores(self.a,b)['dice'],0)
    def test_partial_exact(self):
        b=np.zeros_like(self.a);b[0,2:6]=255
        self.assertAlmostEqual(scores(self.a,b)['iou'],1/3);self.assertEqual(scores(self.a,b)['dice'],0.5)
    def test_empty_policy(self):
        z=np.zeros_like(self.a)
        self.assertEqual(scores(z,z)['dice'],1);self.assertEqual(scores(z,self.a)['iou'],0)
    def test_boundary(self):
        g=np.zeros_like(self.a);g.flat[:100]=1;p=np.zeros_like(g);p.flat[:65]=1
        self.assertEqual(scores(p,g)['failed'],0)
        p.flat[64]=0;self.assertEqual(scores(p,g)['failed'],1)
    def test_probability_not_silently_thresholded(self):
        with self.assertRaises(ValueError):binary(np.ones((256,256))*0.2)
    def test_nan_and_shape(self):
        with self.assertRaises(ValueError):binary(np.full((256,256),np.nan))
        with self.assertRaises(ValueError):binary(np.zeros((255,256)))
    def test_encoding(self):self.assertEqual(scores(self.a*255,self.a)['dice'],1)
    def test_prediction_filenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);Image.fromarray(self.a).save(p/'ISIC_1_pred.png')
            self.assertEqual(len(index_predictions(p,['ISIC_1'])),1)
            with self.assertRaises(ValueError):index_predictions(p,['ISIC_2'])
            Image.fromarray(self.a).save(p/'ISIC_1.png')
            with self.assertRaises(ValueError):index_predictions(p,['ISIC_1'])
    def test_unknown_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.csv';write_csv(p,[dict(image_id='ISIC_1',hair='yes')])
            with self.assertRaises(ValueError):load_annotations(p,{'ISIC_1'})
if __name__=='__main__':unittest.main()
