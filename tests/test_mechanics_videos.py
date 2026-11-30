"""Physics, sparse-residual, timing and missing-data invariants for overlays."""
import sys
from pathlib import Path
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import render_mechanics_videos as mv
import motion_features as mf


class MechanicsVideos(unittest.TestCase):
    def test_rigid_rotation_has_zero_green_strain(self):
        angle=np.deg2rad(31);f=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])[None]
        values=mv.finite_fields(f)
        for key in ["strain_magnitude","exx","eyy","exy","area","principal_max","principal_min"]:
            np.testing.assert_allclose(values[key],0,atol=1e-12)
        np.testing.assert_allclose(values["rotation"],31,atol=1e-12)

    def test_known_stretch_and_tensor_shear(self):
        f=np.array([[[1.1,0],[0,.9]],[[1,.2],[0,1]]])
        values=mv.finite_fields(f)
        np.testing.assert_allclose(values["exx"],[10.5,0],atol=1e-12)
        np.testing.assert_allclose(values["eyy"],[-9.5,2],atol=1e-12)
        np.testing.assert_allclose(values["exy"],[0,10],atol=1e-12)  # Tensor, not engineering shear.
        np.testing.assert_allclose(values["area"],[-1,0],atol=1e-12)

    def test_saved_fit_residual_matches_direct_weighted_calculation(self):
        yy,xx=np.mgrid[0:65:8,0:65:8];q=np.c_[xx.ravel(),yy.ravel()].astype(float);n=len(q)
        fs=np.array([np.eye(2),[[1.02,.01],[-.02,.98]]]);p=np.einsum('tij,nj->nti',fs,q)
        p[:,1]+=[15,-8];p[25,1]+=[.9,-.6]
        weights=np.ones((n,2));weights[5:10,1]=0
        f=np.broadcast_to(fs,(n,2,2,2));valid=np.ones((n,2),bool)
        mats=mf.operators(q,32);d2=mv.residual_at_saved_fit(p,weights,mats,f,32,valid)
        for i in [0,20,40,80]:
            distance=np.linalg.norm(q-q[i],axis=1);take=(distance>0)&(distance<=32)&(weights[:,1]>0)
            w=np.exp(-2*(distance[take]/32)**2)
            x=q[take]-np.average(q[take],weights=w,axis=0)
            y=p[take,1]-np.average(p[take,1],weights=w,axis=0)
            truth=np.average(np.sum((y-x@fs[1].T)**2,axis=1),weights=w)
            self.assertAlmostEqual(d2[i,1],truth,places=9)
        np.testing.assert_allclose(d2[:,0],0,atol=1e-12)

    def test_nearest_valid_source_fills_only_bounded_display_footprint(self):
        xy=np.array([[0.,0.],[8.,0.],[16.,0.]])
        grid=np.array([[8.,0.],[0.,0.],[40.,0.]])
        valid=np.array([True,False,True]);index,near=mv.bounded_lookup(xy,valid,grid)
        np.testing.assert_array_equal(near,[True,True,False])
        self.assertIn(index[0],[0,2]);self.assertEqual(index[1],0)
        values=np.array([2.,999.,6.])
        self.assertIn(values[index[0]],[2.,6.])  # Exact existing value, never average 4 or invalid 999.

    def test_nearest_source_limit_is_not_relaxed_for_missing_values(self):
        xy=np.array([[0.,0.]])
        _,near=mv.bounded_lookup(xy,np.ones(1,bool),np.array([[12.,0.],[12.001,0.]]))
        np.testing.assert_array_equal(near,[True,False])

    def test_empty_visible_set_is_uncolored(self):
        index,near=mv.bounded_lookup(np.array([[1.,1.]]),np.array([False]),np.array([[1.,1.]]))
        self.assertFalse(near.any())

    def test_acquired_endpoints_do_not_need_next_frame(self):
        self.assertEqual(mv.time_indices(0),(0,0,0.))
        self.assertEqual(mv.time_indices(6),(1,1,0.))
        self.assertEqual(mv.time_indices(378),(63,63,0.))
        self.assertEqual(mv.time_indices(3),(0,1,.5))
        value=np.array([[2.,np.nan]])
        self.assertEqual(mv.interpolate(value,*mv.time_indices(0))[0],2.)
        self.assertTrue(np.isnan(mv.interpolate(value,*mv.time_indices(3))[0]))

    def test_interpolated_f_preserves_area_and_strain_consistency(self):
        f=np.array([[[[1.,0],[0,1]],[[1.2,.2],[0,1]]]])
        middle=mv.interpolate(f,*mv.time_indices(3));v=mv.finite_fields(middle)
        np.testing.assert_allclose(v["area"],10.,atol=1e-12)
        np.testing.assert_allclose(v["exx"],10.5,atol=1e-12)
        np.testing.assert_allclose(v["exy"],5.5,atol=1e-12)

    def test_undefined_angles_and_missing_controls_are_not_invented(self):
        beta=np.zeros((3,4,3));beta[0,2,0]=.02;beta[1,2,:2]=.03
        ab=np.zeros((3,4,1));ab[0,2,0]=.02
        d=dict(strain_beta=beta,area_beta=ab,area_amplitude=np.array([.02,0,0]),
            extension_axis_deg=np.array([0.,np.nan,np.nan]),area_phase_relative_to_global_deg=np.array([0.,np.nan,np.nan]),
            origin_error=np.array([.1,.2,np.nan]),control_error=np.array([.15,.1,np.nan]),
            confidence_error=np.array([.1,.3,np.nan]),context_error=np.array([np.nan,.4,np.nan]),floor=np.array([.15,.4,np.nan]))
        for name in ['area_origin_error','area_control_error','area_confidence_error','area_context_error','area_floor']:
            d[name]=np.array([.01,.02,np.nan])
        t=np.linspace(0,8,65);derived=mv.descriptive_summaries({r:d for r in mv.RADII},.1*np.cos(np.pi*t),t)
        self.assertAlmostEqual(derived['axis'][0],0)
        self.assertTrue(np.isnan(derived['axis'][1:]).all())
        self.assertTrue(np.isnan(derived['area_phase'][1:]).all())
        np.testing.assert_allclose(derived['floors'][48],[.15,.4,np.nan],equal_nan=True)

    def test_overlay_uses_forty_five_percent_color(self):
        bg=np.full((512,512,3),100,np.uint8);index=np.zeros((256,256),int);near=np.ones(index.shape,bool)
        tissue=np.zeros((512,512),bool);tissue[0,0]=True
        spec=dict(title='test',limits=(0,1),cmap='magma',lut=np.tile([200,0,50],(256,1)).astype(np.uint8),
            unit='%',radius=48,note='test')
        canvas,stats=mv.panel(bg,index,near,tissue,np.array([0.]),np.array([True]),spec,.2,np.array([[.5,.5]]),np.array([True]))
        truth=cv2.addWeighted(bg[:1,:1],.55,np.array([[[200,0,50]]],np.uint8),.45,0)
        np.testing.assert_array_equal(canvas[30,0],truth[0,0])
        np.testing.assert_array_equal(canvas[30,1],bg[0,1])


if __name__=="__main__":unittest.main(verbosity=2)
