"""Physical-coordinate, synthetic warp and objective deformation checks."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import track_full_tissue as ft
import full_tissue_mechanics as mech
import motion_features as mf


class FullTissueTests(unittest.TestCase):
    def test_all_windows_and_origin_controls_restore_same_source_pixel(self):
        y,x=np.mgrid[:800,:800];frames=np.stack([x,y],axis=-1)[None]
        for tile in range(4):
            local=np.array([200.5,250.5]);roi=local+ft.TILES[tile]
            for shift in ft.SHIFTS.values():
                crop=ft.tile_images(frames,tile,shift);target=np.floor(local+shift).astype(int)
                actual=crop[0,target[1],target[0]]
                np.testing.assert_array_equal(actual,np.floor(roi+144))
                np.testing.assert_array_equal(local+shift-np.array(shift)+ft.TILES[tile]+ft.ROI,roi+ft.ROI)

    def test_known_affine_warp_obeys_raster_center_convention(self):
        y,x=np.mgrid[:512,:512];q=np.array([210.5,240.5])
        gaussian=np.exp(-((x+.5-q[0])**2+(y+.5-q[1])**2)/(2*5**2)).astype(np.float32)
        first=np.repeat(gaussian[...,None],3,axis=2);times=np.arange(64)*.145
        images,F,d=ft.known_control(first,"affine",times)
        for k in [0,3,10,27,63]:
            mass=images[k,...,0];center=np.array([(mass*(x+.5)).sum(),(mass*(y+.5)).sum()])/mass.sum()
            expected=F[k]@(q-256)+256+d[k]
            np.testing.assert_allclose(center,expected,atol=.04,rtol=0)

    def test_global_strain_is_objective_and_recovers_affine_area(self):
        y,x=np.mgrid[0:200:8,0:240:8];q=np.c_[x.ravel(),y.ravel()].astype(float)
        theta=.37;R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        F=np.array([[1.02,.01],[0,.99]])
        points=np.stack([q,q@R.T+[17,-8],q@F.T+[12,7],q@(R@F).T+[-5,21]],axis=1)
        result=mech.global_deformation(points)
        np.testing.assert_allclose(result['E'][1],0,atol=1e-12)
        np.testing.assert_allclose(result['E'][2],.5*(F.T@F-np.eye(2)),atol=1e-12)
        np.testing.assert_allclose(result['E'][3],result['E'][2],atol=1e-12)
        np.testing.assert_allclose(result['area'][2],np.linalg.det(F)-1,atol=1e-12)

    def test_local_free_translation_fit_and_missing_geometry(self):
        y,x=np.mgrid[0:128:8,0:128:8];q=np.c_[x.ravel(),y.ravel()].astype(float)
        F=np.array([[1.02,.01],[0,.99]]);p=np.stack([q,q@F.T+[20,-15]],axis=1)
        w=np.ones(p.shape[:2]);mats=mf.operators(q,32)
        result=mf.local_deformation(p,w,mats,32,free_translation=True)
        good=result['valid'][:,1]
        self.assertGreater(good.sum(),200)
        np.testing.assert_allclose(result['F'][good,1],np.broadcast_to(F,(good.sum(),2,2)),atol=1e-10)
        np.testing.assert_allclose(result['d2'][good,1],0,atol=1e-8)
        w[:]=0;w[:5]=1
        bad=mf.local_deformation(p,w,mats,32,free_translation=True)
        self.assertFalse(bad['valid'].any())


if __name__=="__main__":unittest.main(verbosity=2)
