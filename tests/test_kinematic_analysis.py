"""Known-motion checks for the scientific analysis, independent of real labels."""
from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import kinematic_analysis as ka


class Kinematics(unittest.TestCase):
    def test_irregular_times_missing_frames_and_harmonic_coefficients(self):
        rng=np.random.default_rng(4)
        times=np.arange(64)*.145+rng.uniform(-.0002,.0002,64)
        x=ka.design(times)
        beta=rng.normal(size=(20,4,2))
        beta[:,0]+=1000
        beta[:,2:]*=12
        points=np.einsum("ta,nad->ntd",x,beta)
        weights=np.ones((20,64))
        weights[:,[3,6,11,20]]=0
        points[:,[3,6,11,20]]+=10000
        actual=ka.harmonic_fit(points,weights,x)
        np.testing.assert_allclose(actual["beta"],beta,atol=1e-9,rtol=0)
        self.assertLess(actual["rmse"].max(),1e-9)

    def test_robust_fit_resists_one_frame_outlier(self):
        x=ka.design(np.arange(64)*.145)
        beta=np.array([[[300,500],[1,2],[25,-5],[7,13]]],float)
        clean=np.einsum("ta,nad->ntd",x,beta)
        corrupt=clean.copy()
        corrupt[:,12]+=[150,-200]
        robust=ka.harmonic_fit(corrupt,np.ones((1,64)),x)
        ordinary=np.linalg.lstsq(x,corrupt[0],rcond=None)[0]
        self.assertLess(np.linalg.norm(robust["beta"][0]-beta[0]),np.linalg.norm(ordinary-beta[0])/10)

    def test_rigid_registration_removes_rotation_translation_not_strain(self):
        rng=np.random.default_rng(7)
        initial=rng.uniform(50,500,size=(300,2))
        points=[]
        rotations=[]
        for t in range(8):
            angle=.04*t
            rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            rotations.append(rotation)
            points.append(initial@rotation+[3*t,-2*t])
        points=np.stack(points,axis=1)
        aligned,r,_=ka.align_rigid(points,np.ones((300,8)))
        np.testing.assert_allclose(aligned,np.broadcast_to(initial[:,None],points.shape),atol=1e-10)
        np.testing.assert_allclose(r,rotations,atol=1e-12)
        stretched=points.copy()
        stretched[:,-1,0]*=1.1
        aligned,_,_=ka.align_rigid(stretched,np.ones((300,8)))
        self.assertGreater(np.linalg.norm(aligned[:,-1]-initial,axis=1).mean(),5)

    def test_affine_graph_is_rotation_and_shear_compatible(self):
        yy,xx=np.mgrid[0:10,0:12]
        xy=np.column_stack([xx.ravel(),yy.ravel()])*8.
        gradient=np.array([[.2,-.1,.03,.07],[.05,.12,-.08,.1]])
        features=xy@gradient+np.array([2,3,5,7])
        graph,info=ka.affine_affinity(xy,features)
        geometry,_=ka.affine_affinity(xy,features,geometry_only=True)
        np.testing.assert_allclose(graph.toarray(),geometry.toarray(),atol=1e-12)
        self.assertLess(info["edge_mismatch_px_percentiles"][-1],1e-5)
        self.assertLess(graph.nnz,len(xy)**2/2)

    def test_motion_boundary_changes_spectral_partition(self):
        yy,xx=np.mgrid[0:20,0:20]
        xy=np.column_stack([xx.ravel(),yy.ravel()])*8.
        truth=(xx.ravel()>=10).astype(int)
        f=np.zeros((len(xy),4))
        f[truth==1,0]=80
        graph,_=ka.affine_affinity(xy,f,neighbors=12,floor=1)
        values,vectors,residual=ka.spectral_embedding(graph,4)
        labels=ka.spectral_labels(vectors,2)
        self.assertGreater(adjusted_rand_score(truth,labels),.95)
        self.assertLess(residual,1e-5)
        self.assertLess(abs(values[0]),1e-7)

    def test_zero_motion_has_finite_geometry_affinity_without_floor(self):
        yy,xx=np.mgrid[0:8,0:8]
        xy=np.column_stack([xx.ravel(),yy.ravel()])*8.
        features=np.zeros((len(xy),4))
        graph,_=ka.affine_affinity(xy,features,floor=0)
        geometry,_=ka.affine_affinity(xy,features,geometry_only=True)
        self.assertTrue(np.isfinite(graph.data).all())
        np.testing.assert_array_equal(graph.toarray(),geometry.toarray())

    def test_density_classes_and_label_alignment(self):
        rng=np.random.default_rng(5)
        f=np.concatenate([rng.normal(-5,.08,(150,4)),rng.normal(5,.08,(150,4))])
        labels,_,_=ka.density_clusters(f,30,10)
        self.assertGreater(adjusted_rand_score(np.repeat([0,1],150),labels),.99)
        comparison,agree=ka.compare_labels(labels,np.where(labels==0,12,23))
        self.assertEqual(comparison["ari_all"],1)
        self.assertTrue(agree.all())
        comparison,agree=ka.compare_labels(np.array([-1,-1,0,0]),np.array([-1,-1,-1,-1]))
        self.assertEqual(comparison["matched_fraction_of_baseline_assigned"],0)
        self.assertFalse(agree.any())

    def test_affine_group_prediction_recovers_known_response(self):
        rng=np.random.default_rng(9)
        xy=rng.normal(size=(50,2))*100
        beta=rng.normal(size=(50,4,2))
        beta[:,2:]=(np.column_stack([np.ones(50),xy])@rng.normal(size=(3,4))).reshape(50,2,2)
        x=ka.design(np.arange(12)*.145)
        expected=np.einsum("ta,nad->ntd",x,beta)
        predicted=ka.group_predict(beta,np.zeros(50,int),xy,x,affine=True)
        np.testing.assert_allclose(predicted,expected,atol=1e-10)

    def test_raster_coordinates_visibility_and_boundaries(self):
        from present_kinematics import paint_points
        frame=np.zeros((20,30,3),np.uint8)
        xy=np.array([[.5,.5],[29.5,19.5],[12.5,9.5],[18.5,9.5],[np.nan,np.nan]])
        colors=np.array([[20,40,240]]*5,np.uint8)
        paint_points(frame,xy,np.array([True,True,True,False,False]),colors)
        for y,x in [(0,0),(19,29),(9,12)]: np.testing.assert_array_equal(frame[y,x],colors[0])
        np.testing.assert_array_equal(frame[9,18],0)
        self.assertTrue((frame>=0).all())
        frame[:]=0
        paint_points(frame,xy,np.array([False,False,True,False,False]),colors,radius=2)
        np.testing.assert_array_equal(frame[9,14],colors[0])
        np.testing.assert_array_equal(frame[9,15],[12,12,12])


if __name__=="__main__":
    with threadpool_limits(limits=4):
        unittest.main(verbosity=2)
