"""Known-order checks and invalid-output rejection for the public test suite."""
import math,random,unittest
from integration import run_calls,read_panel,clean,SEED

class Controls(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean(" <b>A</b> &amp; B http://example.org/ "), "A & B")

    def test_all_panels(self):
        keys=set()
        for i in range(20):
            meta,rows,data=read_panel(i)
            for r in rows:
                self.assertEqual(set(r),{"qid","domain","ids","tokens"})
                k=(r["domain"],r["qid"])
                self.assertNotIn(k,keys)
                keys.add(k)
        self.assertEqual(len(keys),338)

    def test_consistency_and_reuse(self):
        rng=random.Random(SEED)
        for i in range(4):
            order=list(range(60))
            if i:rng.shuffle(order)
            seen=set()
            def values(seq):
                self.assertNotIn(tuple(seq),seen)
                seen.add(tuple(seq))
                return [0. if not i else -float(order.index(v)) for v in seq]
            output=run_calls(values)
            for name in ("sliding","raw","full"):self.assertEqual(output[name],order[:10])
            self.assertEqual(output["blitz"]["order"],order[:10])
            self.assertEqual(len(seen),len(output["trace"]))

    def test_invalid(self):
        for fn in (lambda seq:[],lambda seq:[math.inf]*len(seq)):
            with self.assertRaises(ValueError):run_calls(fn)
