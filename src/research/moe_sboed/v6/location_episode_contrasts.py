"""Terminal location sPCE with independent prior draws per episode.

Adapted from location_contrast_kernel.py for [batch, K, 4] prior arrays.
Only training and development use these kernels. Final scoring stays frozen.
"""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _background():
    # Bit-exact binary64 model constants. A scalar literal may be lowered
    # through float32 before promotion in a mixed Triton expression.
    return tl.full((1,), 0x3fb999999999999a, tl.int64).to(tl.float64, bitcast=True)


@triton.jit
def _distance_floor():
    return tl.full((1,), 0x3f1a36e2eb1c432d, tl.int64).to(tl.float64, bitcast=True)


@triton.jit
def _scores(X, Y, PRIOR, END, K: tl.constexpr, T: tl.constexpr,
            S: tl.constexpr, BLOCK: tl.constexpr):
    case = tl.program_id(0)
    PRIOR = PRIOR + case*K*4
    k = tl.program_id(1)*BLOCK + tl.arange(0, BLOCK)
    a = tl.load(PRIOR+k*4, mask=k<K, other=0.)
    b = tl.load(PRIOR+k*4+1, mask=k<K, other=0.)
    c = tl.load(PRIOR+k*4+2, mask=k<K, other=0.)
    d = tl.load(PRIOR+k*4+3, mask=k<K, other=0.)
    total = tl.full((BLOCK,), 0., tl.float64)
    for t in range(T):
        x = tl.load(X+2*(case*T+t))
        y = tl.load(X+2*(case*T+t)+1)
        obs = tl.load(Y+case*T+t)
        r1 = 1./((x-a)*(x-a)+(y-b)*(y-b)+_distance_floor())
        r2 = 1./((x-c)*(x-c)+(y-d)*(y-d)+_distance_floor())
        delta = obs-tl.log(_background()+(r1+r2))
        total -= (.5/(S*S))*delta*delta
    tl.store(END+case*K+k, total, mask=k<K)


@triton.jit
def _derivatives(X, Y, PRIOR, DE, PART, K: tl.constexpr, T: tl.constexpr,
                 S: tl.constexpr, BLOCK: tl.constexpr, NTILES: tl.constexpr):
    case = tl.program_id(0)
    PRIOR = PRIOR + case*K*4
    tile = tl.program_id(1)
    t = tl.program_id(2)
    k = tile*BLOCK+tl.arange(0,BLOCK)
    x = tl.load(X+2*(case*T+t))
    y = tl.load(X+2*(case*T+t)+1)
    dx1 = x-tl.load(PRIOR+4*k, mask=k<K, other=0.)
    dy1 = y-tl.load(PRIOR+4*k+1, mask=k<K, other=0.)
    dx2 = x-tl.load(PRIOR+4*k+2, mask=k<K, other=0.)
    dy2 = y-tl.load(PRIOR+4*k+3, mask=k<K, other=0.)
    r1 = 1./(dx1*dx1+dy1*dy1+_distance_floor())
    r2 = 1./(dx2*dx2+dy2*dy2+_distance_floor())
    signal = _background()+(r1+r2)
    delta = tl.load(Y+case*T+t)-tl.log(signal)
    weight = tl.load(DE+case*K+k, mask=k<K, other=0.)
    w = delta*weight/(S*S)
    coeff = -2.*w/signal
    start = PART+((case*T+t)*NTILES+tile)*3
    tl.store(start, tl.sum(coeff*(r1*r1*dx1+r2*r2*dx2), axis=0))
    tl.store(start+1, tl.sum(coeff*(r1*r1*dy1+r2*r2*dy2), axis=0))
    tl.store(start+2, tl.sum(-w, axis=0))


class EpisodeLikelihood(torch.autograd.Function):
    @staticmethod
    def forward(ctx, actions, observations, contrasts, sigma):
        x, y, bank = [a.contiguous() for a in (actions, observations, contrasts)]
        b, t, _ = x.shape
        k = bank.size(1)
        assert k > 0 and bank.shape == (b,k,4) and y.shape == (b,t)
        assert all(v.is_cuda and v.dtype == torch.float64 for v in (x,y,bank))
        assert sigma == .5 and not bank.requires_grad
        out = x.new_empty((b,k))
        _scores[(b,triton.cdiv(k,256))](x,y,bank,out,k,t,sigma,256,enable_fp_fusion=False)
        ctx.save_for_backward(x,y,bank)
        ctx.sigma = sigma
        return out

    @staticmethod
    def backward(ctx, de):
        x,y,bank = ctx.saved_tensors
        b,t = x.shape[:2]
        k = bank.size(1)
        tiles = triton.cdiv(k,256)
        part = x.new_empty((b,t,tiles,3))
        _derivatives[(b,tiles,t)](x,y,bank,de.contiguous(),part,k,t,
                                 ctx.sigma,256,tiles,enable_fp_fusion=False)
        d = part.sum(2)
        return d[:,:,:2],d[:,:,2],None,None


def terminal_score(net, path, neg):
    x = torch.stack(path['actions'], 1)
    y = torch.stack(path['observations'], 1).squeeze(-1)
    mu = net.model.mean(path['truth'][:,None], x).squeeze(-1)
    positive = -.5 * ((y-mu)/net.model.sigma).square().sum(1)
    ll = EpisodeLikelihood.apply(x, y, neg, net.model.sigma)
    # The Gaussian normalizer cancels. Include the true draw exactly once.
    log_odds = ll.logsumexp(1) - positive
    return math.log(neg.size(1)+1) - torch.logaddexp(torch.zeros_like(log_odds), log_odds)
