"""Numerical, design and archive-integrity checks using the standard library."""
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import experiment as ex
import numpy as np
from analyze import read, comparison

class ExperimentTests(unittest.TestCase):
    def test_gradient(self):
        ex.test_grad()
    def test_network_and_dataset(self):
        data,test=ex.setup(0)
        self.assertEqual(data[0].shape,(160,2))
        self.assertEqual(test[0].shape,(800,2))
        np.testing.assert_allclose(data[0].mean(axis=0),0,atol=1e-14)
        np.testing.assert_allclose(data[0].std(axis=0),1,atol=1e-14)
        self.assertEqual(ex.xavier(np.random.default_rng(0)).size,33)
    def test_hessian_plane_and_selection(self):
        data,_=ex.setup(0)
        p=ex.xavier(np.random.default_rng(0))
        basis,_=ex.plane(p,data)
        self.assertEqual(basis.shape,(2,33))
        self.assertAlmostEqual(float(np.sqrt(np.mean(np.sum(basis*basis,axis=1)))),.5)
        self.assertAlmostEqual(float(basis[0]@basis[1]),0.)
        u,j=ex.start("Malla_H",0,p,data)
        self.assertEqual(j,int(np.argmin([ex.net(pt,data,False)[0] for pt in p+ex.grid@basis])))
        self.assertLessEqual(ex.net(u,data,False)[0],ex.net(p,data,False)[0])
    def test_archived_claims(self):
        archive=ROOT/"results"/"archived"
        rows=read(archive,"trayectorias")
        self.assertEqual(len(rows),15840)
        self.assertEqual(len(read(archive,"nodos")),500)
        self.assertEqual(len(read(archive,"validacion")),960)
        self.assertEqual(len(read(archive,"borde")),240)
        a=comparison(rows,"equal_updates")
        self.assertAlmostEqual(a[1]["train_loss"],.04303213245,places=8)
        self.assertAlmostEqual(a[0]["train_loss"],.05768881766,places=8)
        self.assertGreater(a[1]["test_loss"],a[0]["test_loss"])
        b=comparison(rows,"equal_forward_passes")
        self.assertTrue(all(x["forward_passes"]==300 for x in b))
        for field in ("train_ci","test_ci"):
            self.assertLess(b[1][field][0],0)
            self.assertGreater(b[1][field][1],0)

if __name__=="__main__":unittest.main()
