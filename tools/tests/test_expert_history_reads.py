import unittest
import torch

from src.research.moe_sboed.v6.channel_coordination import compare_routes
from src.research.moe_sboed.v6.information_experts import grouped_credit
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.collaborative_soft import CONFIG, CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, update


class ExpertReadsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg, self.base = configuration(CONFIG.with_name('collaborative_soft_t30_expert_history_reads_8k.yaml'))
        self.small = dict(self.cfg, batch_size=8, credit_group=2, contrasts=12, auxiliary_prefix_batch=12)

    def build(self, uniform=False):
        return new(self.small, self.base, 4, uniform, 'cpu', CollaborativeSoft)

    def test_online_equals_softmax_and_is_causal(self):
        net, _ = self.build()
        enc = net.encoder
        tokens = torch.randn(4,4,3,dtype=torch.double,requires_grad=True)
        values = enc.token(tokens)
        stages = torch.arange(4)
        all_reads = enc.private_inputs(tokens, stages, net.stages[stages])
        for i in range(4):
            sums = enc.initial(1)
            rev = enc.initial(1)
            for t in range(i):
                sums = enc.append(sums,tokens[i:i+1,t])
                rev = enc.append(rev,tokens[i:i+1,i-t-1])
            stage = net.stages[i:i+1]
            online = enc.read(sums, stage)
            torch.testing.assert_close(online, enc.read(rev, stage))
            torch.testing.assert_close(online[0], all_reads[i])
            if i:
                v = values[i,:i]
                attn = (4*(enc.query(v)/4).tanh()).softmax(0)
                pooled = attn.T @ v
                expected = enc.project(torch.cat((pooled, stage.expand(4,-1)),1)).relu()
                torch.testing.assert_close(online[0],expected)
            else:
                self.assertTrue(online.isfinite().all())
        t = tokens.detach().clone()
        for i in range(4):
            t[i,i:] += 11.
        torch.testing.assert_close(enc.private_inputs(t,stages,net.stages[stages]),all_reads)
        self.assertGreater((all_reads[-1,0]-all_reads[-1,1]).abs().max().item(),0.)

    def test_private_queries_and_pathwise_gradients(self):
        net,_ = self.build()
        theta=torch.randn(6,4,dtype=torch.double)
        noise=torch.randn(6,4,1,dtype=torch.double,requires_grad=True)
        eps=torch.randn(6,4,3,dtype=torch.double)
        path=trajectory(net,theta,noise,eps,.3)
        net.auxiliary_losses(path,torch.arange(6),torch.full((6,),3),.9)[1].backward()
        query_grad=net.encoder.query.weight.grad
        self.assertGreater(query_grad[1].abs().max().item(),0.)
        self.assertEqual(torch.count_nonzero(query_grad[[0,2,3]]).item(),0)
        self.assertTrue(all(p.grad is None for p in net.encoder.token.parameters()))
        self.assertTrue(all(p.grad is None for p in net.encoder.project.parameters()))
        direct=torch.autograd.grad(path['actions'][-1].square().sum(),(noise,*net.encoder.parameters()))
        self.assertTrue(all(g.isfinite().all() and g.abs().max()>0 for g in direct))
        self.assertEqual(torch.count_nonzero(direct[0][:,-1]).item(),0)
        neg=torch.randn(6,8,4,dtype=torch.double)
        stages=[0,3,1,2,1,0]
        credit=grouped_credit(net,path,eps,.3,stages,'spce',neg)
        separate=[compare_routes(net,path,eps,.3,t,'spce',neg) for t in range(4)]
        torch.testing.assert_close(credit,torch.stack([separate[t][i] for i,t in enumerate(stages)]))

    def test_matched_initialization_and_complete_update(self):
        ref, _=configuration(CONFIG.with_name('collaborative_soft_t30_expert_tasks_8k.yaml'))
        self.assertEqual(dict(ref,expert_history_token_width=32),self.cfg)
        learned,lo=self.build(); fixed,fo=self.build(True)
        parent,_=new(ref,self.base,4,False,'cpu',CollaborativeSoft)
        for name,p in learned.named_parameters():
            torch.testing.assert_close(p,dict(fixed.named_parameters())[name],atol=0,rtol=0)
            if not name.startswith('encoder.'):
                torch.testing.assert_close(p,dict(parent.named_parameters())[name],atol=0,rtol=0)
        for net,opts in ((learned,lo),(fixed,fo)):
            old=net.encoder.query.weight.detach().clone()
            row=update(net,self.small,opts,1,'spce','cpu',4)
            self.assertEqual('router' in row['raw_gradient_norm'], not net.uniform)
            self.assertTrue(((net.encoder.query.weight-old).abs().sum(1)>0).all())
            self.assertEqual(net.calls['auxiliary_prefixes'],12)
            self.assertTrue(all(p.isfinite().all() for p in net.parameters()))
        _,rec=fixed.step(fixed.initial(3),[],0)
        self.assertTrue(torch.all(rec['g']==0.25))
