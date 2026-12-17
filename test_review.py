import unittest
import pandas as pd
import numpy as np
from run import clean, OUT, mock_labels
import json

class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame([dict(id=4,**{f'p{i}':i%17 for i in range(64)})])
        self.y = pd.DataFrame([dict(id=4,label=' 2 ')])

    def test_clean(self):
        self.assertEqual(clean(self.x,self.y).label.iloc[0],2)

    def test_mock(self):
        recs = self.y.to_dict(orient='records')
        self.assertEqual(mock_labels(recs),recs)

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            clean(self.x,pd.concat([self.y,self.y]))

    def test_mismatched_key(self):
        with self.assertRaises(ValueError):
            clean(self.x,self.y.assign(id=7))

    def test_invalid_pixel(self):
        with self.assertRaises(ValueError):
            clean(self.x.assign(p4=-1),self.y)

    def test_matrix(self):
        m=json.loads((OUT/'metrics.json').read_text())
        p=pd.read_csv(OUT/'predictions.csv')
        self.assertTrue(p.id.is_unique)
        self.assertEqual(len(p),m['test'])
        self.assertEqual(m['train']+m['test'],1797)
        np.testing.assert_array_equal(pd.crosstab(p.actual,p.predicted).values,m['matrix'])
        self.assertAlmostEqual((p.actual==p.predicted).mean(),m['accuracy'])

    def test_threshold(self):
        p=pd.read_csv(OUT/'predictions.csv')
        cutoff=json.loads((OUT/'metrics.json').read_text())['review_threshold']
        counts=pd.read_csv(OUT/'routes.csv').set_index('route')
        review=p.score<cutoff
        self.assertEqual(review.sum(),counts['items'].get('Review',0))
        self.assertEqual(((p.actual!=p.predicted)&review).sum(),counts.errors.get('Review',0))

if __name__=='__main__':
    unittest.main()
