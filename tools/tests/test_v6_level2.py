import unittest
import torch
from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.regional_losses import auxiliary_losses, auxiliary_weight, conditional_terms, information_samples

class LossTests(unittest.TestCase):
    def test_conditional_estimator_and_mask_gradients(self):
        bench=LocationFinding({})
        g=torch.Generator().manual_seed(12)
        def draw(*shape):
            return torch.randn(*shape,dtype=torch.double,generator=g)
        a=draw(2,3,2).requires_grad_()
        truth,inner,noise=draw(2,7,4),draw(2,11,4),draw(2,7)
        membership=torch.tensor([[1.,0.,0.],[0.,0.,0.]],dtype=torch.double)
        l=draw(2,3).requires_grad_()
        local,router=auxiliary_losses(bench,a,l,membership,truth,inner,noise)
        info=information_samples(*conditional_terms(bench,a,truth,inner,noise))
        torch.testing.assert_close(-local,info[0,0].mean())
        torch.testing.assert_close(router,-l.log_softmax(1)[0,0])
        (local+router).backward()
        self.assertGreater(a.grad[0,0].abs().sum().item(),0)
        self.assertEqual(a.grad[1].abs().sum().item()+a.grad[0,1:].abs().sum().item(),0)
        self.assertEqual(l.grad[1].abs().sum().item(),0)
        self.assertTrue(torch.autograd.gradcheck(lambda action: auxiliary_losses(bench,action,l.detach(),membership,truth,inner,noise)[0],a))
    def test_decay(self):
        self.assertEqual([auxiliary_weight("fade",s,36) for s in (0,12,18,24,35)],[1,1,.5,0,0])
        self.assertEqual(auxiliary_weight("off",1,36),0)
        self.assertEqual(auxiliary_weight("constant",35,36),1)
