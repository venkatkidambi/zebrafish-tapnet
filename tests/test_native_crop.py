"""Native crop coordinate and real-context preservation checks."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import track_native_crop as native
import prepare_native_crop as prep
import check_native_image_motion as image_check


class NativeCropTests(unittest.TestCase):
    def test_context_shifts_preserve_physical_pixels_and_coordinates(self):
        y,x=np.mgrid[:544,:544]
        frames=np.repeat(np.stack([x,y,x+y],axis=-1)[None],2,axis=0)
        origin=np.array([365,320]);q=np.array([150.5,180.5])
        for shift in [*native.SHIFTS.values(),(16,16),(-8,-8)]:
            dx,dy=shift;moved=native.context_crop(frames,shift)
            np.testing.assert_array_equal(moved[:,180+dy,150+dx],frames[:,196,166])
            np.testing.assert_array_equal((q+shift)-shift+origin,q+origin)
        with self.assertRaises(ValueError):native.context_crop(frames,(17,0))

    def test_display_lut_uses_positive_half_up_rounding(self):
        xml='<ImageDocument><DisplaySetting><Channels><Channel><Low>0</Low><High>1</High><Gamma>1</Gamma><Color>#00FF00</Color></Channel></Channels></DisplaySetting></ImageDocument>'
        lut=prep.display_luts(xml)[0]
        np.testing.assert_array_equal(lut[[0,32768,65535]],[[0,0,0],[0,128,0],[0,255,0]])

    def test_template_correspondence_preserves_xy_and_subpixel_centers(self):
        import cv2
        rng=np.random.default_rng(8)
        first=cv2.GaussianBlur(rng.uniform(0,255,(256,256,3)).astype(np.float32),(0,0),1.5)
        moved=cv2.warpAffine(first,np.array([[1,0,13],[0,1,-7]],np.float32),(256,256),borderMode=cv2.BORDER_REFLECT_101)
        q=np.array([120.5,125.5]);t=image_check.patch(first,q,41)
        p,score,gap,valid=image_check.match(t,moved,q+np.array([10,-5]),24)
        self.assertTrue(valid);self.assertGreater(score,.99);self.assertGreater(gap,.03)
        np.testing.assert_allclose(p,q+[13,-7],atol=.05,rtol=0)


if __name__=="__main__":unittest.main(verbosity=2)
