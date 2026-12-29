"""Regression tests independent of model data and remote access."""
import unittest
import numpy as np
from pair_engine import collate,compute,score,variants


class Fake:
    def __init__(self):
        self.sizes=[]

    def run(self,names,feed):
        self.sizes.append(len(feed["input_ids"]))
        if names!=["logits"]:raise ValueError("Unexpected output")
        return [(feed["input_ids"]*feed["attention_mask"]).sum(1,keepdims=True).astype(float)]


class Tokens:
    def encode_batch(self,views,add_special_tokens=False):
        if add_special_tokens:raise ValueError("Special tokens added twice")
        return [type("Parts",(),{"ids":[i+1]*len(v)}) for i,v in enumerate(views)]


class Tests(unittest.TestCase):
    def test_tokens_and_padding(self):
        data=collate([([17,18],[19,20]),([],[15])])
        self.assertEqual(data["input_ids"].tolist(),[[101,17,18,102,19,20,102],[101,102,15,102,0,0,0]])
        self.assertEqual(data["attention_mask"].tolist()[1],[1,1,1,1,0,0,0])
        self.assertEqual(data["token_type_ids"].tolist()[1],[0,0,1,1,0,0,0])
        self.assertRaises(ValueError,collate,[([0]*97,[])])
        self.assertRaises(ValueError,collate,[([],[0]*141)])
        self.assertRaises(ValueError,collate,[([],[])]*13)

    def test_context(self):
        self.assertEqual(variants("<b>a</b>\nb &amp; c https://a.b"),["a b & c","a","b & c"])
        self.assertEqual(variants("a b c d e",["x","z"]),["a b c d e","x","z","a b","c d e"])

    def test_unsort_and_no_duplicate_pairs(self):
        session=Fake()
        docs={str(d):[d]*(1+d%3) for d in range(19)}
        panel=[list(docs)[::-1],list(docs)[1::2]]
        scores,n=compute(session,[[1],[2]],docs,panel)
        self.assertEqual((n,session.sizes),(28,[12,12,4]))
        self.assertEqual(scores,[[305+i+1+sum(docs[d]) for d in row] for i,row in enumerate(panel)])
        self.assertRaises(ValueError,compute,session,[[1]],docs,[["1","1"]])

    def test_optional_block(self):
        docs={str(d):[d//2] for d in range(66)}
        ids=sorted(docs)[:60]
        panel=dict(base=ids,field_ids=ids[:22],additional=sorted(docs)[60:],repeat=ids[0])
        a=score(Fake(),Tokens(),["x"*150,"hi",""],docs,panel)
        self.assertEqual((a["pairs"],a["qwp"],a["increment"]["n"]),(104,[150,2,0],7))
        self.assertEqual(a["increment"]["control"],a["logits"][0][0])
        panel["additional"]=[]
        b=score(Fake(),Tokens(),["x"*150,"hi",""],docs,panel)
        self.assertEqual(a["logits"],b["logits"])
        self.assertEqual(b["increment"]["n"],0)
        self.assertIsNone(b["increment"]["control"])

if __name__=="__main__":unittest.main(verbosity=2)
