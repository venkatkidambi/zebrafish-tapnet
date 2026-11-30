"""Independent scientific invariants for the native cell-correspondence analysis."""
import sys
from pathlib import Path
import unittest
import cv2
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import native_cell_images as ni
import analyze_native_cells as nc
import cell_correspondence as cc


class NativeCells(unittest.TestCase):
    @staticmethod
    def segmentation():
        labels=np.zeros((800,800),np.uint16)
        labels[176:240,176:240]=1;labels[176:240,272:336]=2
        nuclei=np.zeros_like(labels);nuclei[196:220,196:220]=1;nuclei[196:220,292:316]=2
        return dict(cells=labels,nuclei=nuclei,good=np.array([False,True,True]),
            fully_in_roi=np.array([False,True,True]),nuclear_good=np.array([False,True,True]),
            reference_id=np.array([0,1,2]))

    def test_identity_status_distinguishes_unknown_from_crossing(self):
        seg=self.segmentation();distance,_=nc.mask_fields(seg)
        xy=np.array([[208.5,208.5],[304.5,208.5],[239.5,208.5],[208.5,208.5],[208.5,208.5]])
        initial=np.array([1,1,1,0,1]);valid=np.array([True,True,True,True,False])
        status,_,_=nc.retention(seg,xy,valid,initial,distance)
        np.testing.assert_array_equal(status,[4,5,3,0,1])
        seg["reference_id"]=np.array([0,0,2])
        status,_,_=nc.retention(seg,xy,valid,initial,distance)
        self.assertEqual(status[1],2)  # Expected identity missing is not a crossing.

    def test_labels_can_change_without_changing_identity(self):
        seg=self.segmentation();xy=np.array([[208.5,208.5]])
        seg["cells"]=np.where(seg["cells"]==1,2,np.where(seg["cells"]==2,1,0)).astype(np.uint16)
        seg["reference_id"]=np.array([0,2,1])
        status,_,_=nc.retention(seg,xy,np.ones(1,bool),np.array([1]),nc.mask_fields(seg)[0])
        self.assertEqual(status[0],4)

    def test_uniform_pixel_sampling_has_unit_area_enrichment(self):
        seg=self.segmentation();y,x=np.nonzero(seg["cells"])
        xy=np.c_[x+.5,y+.5];rows=nc.localization(seg,xy,np.ones(len(xy),bool),"truth",0)
        self.assertEqual(len(rows),2)
        for r in rows:
            self.assertAlmostEqual(r["membrane_enrichment"],1.)
            self.assertAlmostEqual(r["nucleus_enrichment"],1.)

    def test_harmonic_vector_difference_matches_direct_rms(self):
        times=np.linspace(0,8,129);phase=np.pi*times
        c=np.array([[1,2,3,4],[2,1,4,3],[3,2,1,4]],float)
        y=c[:,:2,None]*np.cos(phase)+c[:,2:,None]*np.sin(phase)
        coeff,_=nc.fit_coefficients(y.transpose(0,2,1),np.ones((3,len(times))),np.ones((3,len(times)),bool),times)
        np.testing.assert_allclose(coeff,c,atol=1e-10)
        effect,base=cc.pair_scores(np.array([[0,1,2]]),coeff)
        dense=np.arange(10000)*2*np.pi/10000
        wave=lambda z:z[:2,None]*np.cos(dense)+z[2:,None]*np.sin(dense)
        within=np.sqrt(np.mean(np.sum(wave(c[0]-c[1])**2,axis=0)))
        across=np.sqrt(np.mean(np.sum(wave(c[0]-c[2])**2,axis=0)))
        np.testing.assert_allclose([base[0],effect[0]],[within,across-within],atol=1e-10)

    def test_image_identity_under_known_translation(self):
        yy,xx=np.mgrid[:800,:800];cells=np.zeros((800,800),np.uint16);nuc=cells.copy()
        im=np.zeros((800,800),np.float32)
        for k,(x,y) in enumerate([(220,230),(470,320),(550,580)],1):
            rad=(xx-x)**2+(yy-y)**2;cells[rad<35**2]=k;nuc[rad<12**2]=k
            im+=(90+30*k)*np.exp(-rad/(2*(6+2*k)**2))
        rng=np.random.default_rng(12);im+=cv2.GaussianBlur(rng.normal(0,10,im.shape).astype(np.float32),(0,0),2)
        im=np.uint8(np.clip(im+20,0,255));ref=dict(cells=cells,nuclei=nuc)
        dx,dy=17,-11;mat=np.float32([[1,0,dx],[0,1,dy]])
        cur={k:cv2.warpAffine(v,mat,(800,800),flags=cv2.INTER_NEAREST) for k,v in ref.items()}
        target=cv2.warpAffine(im,mat,(800,800))
        mapping,score,fb=ni.match_images(ref,cur,im,target)
        np.testing.assert_array_equal(mapping,[0,1,2,3])
        self.assertGreater(score[1:].min(),.95);self.assertLess(fb[1:].max(),.2)

    def test_neighbors_do_not_mix_tracking_windows(self):
        xy=np.array([[180.,180.],[188.,180.],[180.,188.],[188.,188.]])
        owner=np.array([0,0,1,1]);d,j=nc.unique_owner_neighbors(xy,owner)
        for i in range(len(xy)):
            self.assertTrue(np.all(owner[j[i,np.isfinite(d[i])]]==owner[i]))


if __name__=="__main__":unittest.main(verbosity=2)
