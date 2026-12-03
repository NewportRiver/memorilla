import unittest
from experiments.lite008y_r2_scoring import Fact,score_answer
class R2Scorer(unittest.TestCase):
 def test_fixtures(self):
  f=Fact('Cedarfox','orbits','cobalt')
  cases={'cobalt':(1,1),'Cobalt.':(1,1),'Cedarfox orbits cobalt.':(1,0),'Cedarfox orbits silver.':(0,0),'Larkspur orbits cobalt.':(0,0),'Cedarfox contains cobalt.':(0,0),'Cedarfox does not orbit cobalt.':(0,0),'Cobalt is a rare mineral.':(0,0),'I do not know.':(0,0),'Cedarfox orbits':(0,0)}
  for text,(fact,strict) in cases.items():
   r=score_answer(text,f); self.assertEqual(int(r['semantic_answer_correct']),fact,text); self.assertEqual(int(r['strict_format_correct']),strict,text)
if __name__=='__main__':unittest.main()
