import itertools
import unittest
import numpy as np
from sail_jepa_ph.sail_ph_sequential import select


class Sequential(unittest.TestCase):
    def setUp(self):
        self.u = np.array(list(itertools.product([.1,.2,.3],[-.3,0.,.3])))
        self.p = np.zeros(9)
        self.w = np.zeros(9)
        self.d = np.zeros(9)
        self.w[4] = -.10
        self.d[[0,5]] = [-.12,-.07]

    def test_locked_even_if_best_elsewhere(self):
        self.assertEqual(select(self.u,self.p,self.w,self.d),(4,5))

    def test_physics_counted_once_at_both_stages(self):
        self.p[5] = .05
        self.assertEqual(select(self.u,self.p,self.w,self.d),(4,5))
        self.p[5] = .08
        self.p[3] = .01
        self.assertEqual(select(self.u,self.p,self.w,self.d),(4,4))
        self.p[1] = -.11
        self.assertEqual(select(self.u,self.p,self.w,self.d),(1,0))

    def test_matched_heads_reduce_to_joint_policy(self):
        np.testing.assert_array_equal(select(self.u,self.p,self.w,self.w), [4,4])

    def test_permutation_and_first_minimum(self):
        perm = np.array([3,5,0,1,6,2,8,7,4])
        self.assertEqual(select(self.u[perm],self.p,self.w[perm],self.d[perm]),(8,1))
        self.assertEqual(select(self.u[perm],self.p,self.w[perm],self.p),(8,0))
        self.assertEqual(select(self.u[perm],self.p,self.p,self.p),(0,0))

    def test_invalid_or_duplicate_grid_rejected(self):
        for value in (np.nan,np.inf):
            d=self.d.copy()
            d[0]=value
            with self.assertRaises(ValueError): select(self.u,self.p,self.w,d)
        u=self.u.copy()
        u[0]=u[1]
        with self.assertRaises(ValueError):select(u,self.p,self.w,self.d)
        with self.assertRaises(ValueError):select(self.u[:8],self.p[:8],self.w[:8],self.d[:8])

    def test_random_batches_against_scalar_reference(self):
        gen=np.random.default_rng(42)
        u=np.stack([gen.permutation(self.u) for _ in range(90)])
        p,w,d=gen.normal(size=(3,90,9))
        expected=[]
        for grid,c,a,b in zip(u,p,w,d,strict=True):
            i=min(range(9),key=lambda j:c[j]+a[j])
            k=min((j for j in range(9) if grid[j,0]==grid[i,0]),key=lambda j:c[j]+b[j])
            expected.append((i,k))
        np.testing.assert_array_equal(np.array(select(u,p,w,d)).T,expected)


if __name__=='__main__':unittest.main()
