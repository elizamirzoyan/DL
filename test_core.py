"""Small method checks; no GPU or dataset download required."""
import unittest
import torch
from torch.utils.data import TensorDataset, DataLoader
from ewc import EWC, compute_fisher
from replay import ReplayBuffer

class CoreTests(unittest.TestCase):
    def test_fisher_matches_per_example_reference(self):
        torch.manual_seed(10)
        model=torch.nn.Linear(2,3)
        x=torch.tensor([[.2,.7],[.9,.1],[.3,.3]])
        ds=TensorDataset(x,torch.tensor([0,1,2]))
        torch.manual_seed(4)
        with torch.no_grad():
            y=torch.multinomial(model(x).softmax(1),1).squeeze(1)
        ref={n:torch.zeros_like(p) for n,p in model.named_parameters()}
        for a,b in zip(x,y):
            model.zero_grad()
            torch.nn.functional.cross_entropy(model(a[None]),b[None]).backward()
            for n,p in model.named_parameters():ref[n]+=p.grad.square()/len(x)
        torch.manual_seed(4)
        actual=compute_fisher(model,DataLoader(ds,batch_size=3,generator=torch.Generator().manual_seed(99)),torch.device("cpu"),3)
        for n in ref:torch.testing.assert_close(actual[n],ref[n])

    def test_ewc_anchor(self):
        model=torch.nn.Linear(2,2)
        ewc=EWC()
        fish={n:torch.ones_like(p) for n,p in model.named_parameters()}
        ewc.add_task(model,fish)
        self.assertEqual(ewc.penalty(model,2).item(),0)
        with torch.no_grad(): model.bias.add_(1)
        self.assertAlmostEqual(ewc.penalty(model,2).item(),2.0)

    def test_replay_size_and_balance(self):
        buffer=ReplayBuffer(20,10,42)
        for t in range(5):
            x=torch.randn(12,1,2,2)
            y=torch.tensor([2*t]*6+[2*t+1]*6)
            buffer.add_task(TensorDataset(x,y))
            self.assertEqual(len(buffer),4*(t+1))
        self.assertTrue(all(len(y)==2 for _,y in buffer.examples.values()))
        x=torch.randn(128,1,2,2);y=torch.zeros(128,dtype=torch.long)
        a,b=buffer.mix_batch(x,y,.5)
        self.assertEqual((len(a),len(b)),(128,128))

if __name__=="__main__":
    unittest.main()
