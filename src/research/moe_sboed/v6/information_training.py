"""Full-horizon design paths, independent prefix fitting and gate score gradients."""
import math
import torch
from torch.utils.checkpoint import checkpoint


def trajectory(net, truth, noise, route_noise=None, sigma=0., *, override=None, force_uniform=False, design_noise=None):
    batch, horizon = noise.shape[:2]
    state = net.initial(batch)
    actions, ys, tokens, records, states = [], [], [], [], []
    for t in range(horizon):
        eps = None if route_noise is None else route_noise[:,t]
        hook = override[1] if override is not None and t == override[0] else None
        kwargs = {} if design_noise is None else {"design_noise": design_noise[:, t]}
        x, info = net.step(state,actions,t,eps,sigma,hook,force_uniform,**kwargs)
        y = net.model.mean(truth,x)+net.model.sigma*noise[:,t]
        token = net.model.token(x,y)
        state = net.observe(state,token)
        actions.append(x)
        ys.append(y)
        tokens.append(token)
        states.append(state[1])
        records.append(info)
    return dict(actions=actions,observations=ys,truth=truth,tokens=torch.stack(tokens,1),
                belief_states=torch.stack(states,1),records=records)


def prefix_scores(net, path, mode, negatives=None):
    truth = path['truth']
    if mode == 'variational_ba':
        return net.belief.log_density(path['belief_states'],truth[:,None])-net.model.log_prior(truth)[:,None]
    if mode != 'spce' or negatives is None:
        raise ValueError('sPCE requires the episode contrast set')
    particles = torch.cat((truth[:,None],negatives),1)
    def term(x,y):
        return net.model.benchmark.log_likelihood(y[:,None],net.model.mean(particles,x[:,None]))
    scores = []
    total = 0.
    for x,y in zip(path['actions'],path['observations']):
        total = total + (checkpoint(term,x,y,use_reentrant=False) if torch.is_grad_enabled() else term(x,y))
        scores.append(total[:,0]-total.logsumexp(-1)+math.log(particles.shape[1]))
    return torch.stack(scores,1)


def increments(scores):
    return scores.diff(dim=1,prepend=torch.zeros_like(scores[:,:1]))


def router_loss(net, records, scores, sigma, peer_group=None):
    states = torch.stack([r['inputs'].detach() for r in records],1)
    fixed = torch.stack([r['v'].detach() for r in records],1)
    returns = scores[:,-1:]-torch.cat((torch.zeros_like(scores[:,:1]),scores[:,:-1]),1)
    if len(returns)<2 or sigma<=0:
        raise ValueError('Router LOO baseline requires independent peers and positive sigma')
    grouped = returns.reshape(-1,peer_group or len(returns),returns.shape[1])
    baseline = ((grouped.sum(1,keepdim=True)-grouped)/(grouped.shape[1]-1)).reshape_as(returns)
    logp = -.5*((fixed-net.router(states))/sigma).square().sum(-1)
    return -((returns-baseline).detach()*logp).sum(1).mean()


def posterior_loss(net, path):
    encoded,_ = net.belief.encoder(path['tokens'].detach())
    return -net.belief.log_density(encoded,path['truth'].detach()[:,None]).mean()


def expert_credit(records, terminal):
    derivatives = torch.autograd.grad(terminal.sum(),[r['slots'] for r in records],retain_graph=True)
    d = torch.stack([(u*r['features']).sum(-1) for u,r in zip(derivatives,records)],1)
    gates = torch.stack([r['g'] for r in records],1)
    return (d-(d*gates).sum(-1,keepdim=True)).detach()


def gradients(net,truth,noise,route_noise,sigma,mode,negatives,scale=1.,diagnose=False,peer_group=None,timing=None):
    # Only parameter leaves are frozen. The history-to-posterior and
    # feature-to-gate paths stay in the graph through the full simulation.
    net.belief.requires_grad_(False)
    net.router.requires_grad_(False)
    if timing is not None: timing[0].record()
    path = trajectory(net,truth,noise,route_noise,sigma)
    scores = prefix_scores(net,path,mode,negatives)
    credit = expert_credit(path['records'],scores[:,-1]) if diagnose else None
    detached = scores.detach()
    (-scores[:,-1].mean()*scale).backward()
    if timing is not None: timing[1].record()
    net.belief.requires_grad_(True)
    fit = posterior_loss(net,path)
    (fit*scale).backward()
    if timing is not None: timing[2].record()
    rl = fit.new_zeros(())
    if not net.uniform:
        net.router.requires_grad_(True)
        rl = router_loss(net,path['records'],detached,sigma,peer_group)
        (rl*scale).backward()
    if timing is not None: timing[3].record()
    return detached[:,-1].mean().item(),fit.item(),rl.item(),credit
