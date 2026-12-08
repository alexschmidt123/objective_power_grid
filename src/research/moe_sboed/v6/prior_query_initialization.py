"""Once-per-run query initialization for a static scalar additive Gaussian likelihood."""
import math
import numpy as np
import torch


def principal(matrix):
    values, vectors = torch.linalg.eigh(matrix)
    # The prior can be isotropic. Any vector in its leading eigenspace is optimal.
    tolerance = 1e-12 * values.abs().amax().clamp_min(1)
    leading = vectors[:, values >= values[-1]-tolerance]
    direction = leading @ leading.sum(0)
    if direction.norm() < 1e-10:
        direction = leading[:,0]
    return direction / direction.norm()


def relative_probes(ref, design_dim):
    # Interior cell centers of a fixed Sobol rule plus the previous prior probes.
    # Keep all offsets interior so that the bounded command has a finite inverse.
    points = torch.quasirandom.SobolEngine(design_dim,scramble=False).draw(16).to(ref)
    points = 2*((16*points).floor()+.5)/16-1
    axis = ref.new_zeros(design_dim)
    axis[0] = .25
    transverse = axis.roll(1)
    mixed = torch.ones_like(axis)*(.25/math.sqrt(design_dim))
    original = torch.stack((axis*0,axis,-axis,transverse,-transverse,mixed))
    return torch.cat((original, points, -points)).unique(dim=0)


def gaussian_belief_updates(pred, weights, noise):
    # For each possible generating node, integrate observation noise by
    # Gauss-Hermite. Normalization constants cancel in each likelihood ratio.
    z, mass = np.polynomial.hermite.hermgauss(9)
    z = pred.new_tensor(z)*math.sqrt(2)
    mass = pred.new_tensor(mass)/math.sqrt(math.pi)
    y = pred[:,:,None] + math.sqrt(noise)*z
    ll = -.5*(y[:,:,:,None]-pred[:,None,None,:]).square()/noise
    logw = weights.log()
    posterior = (ll+logw).log_softmax(-1)
    branch_mass = (weights[:,None]*mass).flatten()
    kl = (posterior.exp()*(posterior-logw)).sum(-1)
    immediate = kl.flatten(1) @ branch_mass
    return immediate, posterior.exp().flatten(1,2), ll, branch_mass


def two_step_queries(pred, weights, noise):
    immediate, posterior, ll, mass = gaussian_belief_updates(pred,weights,noise)
    # Each follow-up uses the same static likelihood table with different updated
    # mixture weights. Do not freeze the follow-up before integrating over y.
    quadrature = mass.reshape(len(weights),-1).sum(0)
    conditional = []
    for kernel in ll:
        probability = posterior @ kernel.exp().flatten(0,1).T
        log_mixture = probability.clamp_min(torch.finfo(pred.dtype).tiny).log()
        log_mixture = log_mixture.reshape(*posterior.shape[:-1],len(weights),-1)
        own_ll = kernel.diagonal(dim1=0,dim2=2).T
        utility = ((own_ll-log_mixture) @ quadrature * posterior).sum(-1)
        conditional.append(utility)
    conditional = torch.stack(conditional,-1)
    value = immediate + conditional.max(-1).values @ mass
    first = value.argsort(descending=True,stable=True)[:2]
    pairs = torch.combinations(torch.arange(len(pred),device=pred.device),r=2)
    # Keep two follow-up commands that jointly cover both first probes' branches.
    utilities = conditional[first]
    scores = (torch.maximum(utilities[:,:,pairs[:,0]],utilities[:,:,pairs[:,1]]) *
              mass[None,:,None]).sum(1).mean(0)
    return first, pairs[scores.argmax()], immediate, value, ll.numel()


@torch.no_grad()
def initialize_queries(model, belief, rank):
    nodes, logw = belief.prior_nodes, belief.prior_logw
    positive = logw.isfinite()
    nodes, weights = nodes[positive].double(), logw[positive].double().softmax(0)
    mean = weights @ nodes
    centered = nodes-mean
    covariance = centered.T @ (weights[:,None]*centered)
    geometry = principal(covariance)
    candidates = relative_probes(nodes,model.design_dim)
    actual = candidates
    if hasattr(model,'query_anchor'):
        actual = candidates + (1-candidates.abs())*model.query_anchor(mean[None])
    physical = model.query_design(actual[None],[])[0]
    pred = model.predictions(nodes[None],physical[None],[])[0]
    noise = float(model.noise_variance([]))
    first, follow, immediate, value, likelihood_count = two_step_queries(pred,weights,noise)

    # First probe maximizes quadrature information. The other two improve joint
    # discrimination according to the Gaussian predictive-entropy upper bound.
    best = immediate.argmax()
    centered_pred = pred-(pred@weights)[:,None]
    gram = torch.eye(len(pred),dtype=nodes.dtype,device=nodes.device)
    gram = gram + (centered_pred*weights) @ centered_pred.T/noise
    idx = torch.arange(len(pred),device=nodes.device)
    pairs = torch.combinations(idx[idx!=best],r=2)
    triples = torch.cat((best.expand(len(pairs),1),pairs),1)
    blocks = gram[triples[:,:,None],triples[:,None,:]]
    log_volume = torch.linalg.slogdet(blocks).logabsdet
    discrimination = triples[log_volume.argmax()]
    # Express the predictive tilt in the standardized coordinates used by E2.
    std = covariance.diagonal().clamp_min(1e-12).sqrt()
    tilt = ((weights*centered_pred[best]) @ centered)/std
    tilt = tilt/tilt.norm() if tilt.norm()>1e-10 else geometry

    d = nodes.size(-1)
    axes = None
    local_cov = covariance
    if rank < d:
        # Dense directions capture joint variation; retain only rank score factors.
        rows = torch.arange(d,device=nodes.device,dtype=nodes.dtype)[:,None]+.5
        cols = torch.arange(rank,device=nodes.device,dtype=nodes.dtype)
        seeds = torch.cos(math.pi*rows*cols/d)
        axes = torch.linalg.qr(covariance@seeds+1e-10*seeds).Q.T
        local_cov = axes @ covariance @ axes.T
    factors = model.score_factors(nodes.expand(len(pred),-1,-1),physical,
                                  None if axes is None else axes.expand(len(pred),-1,-1),[])
    fisher = factors.transpose(1,2) @ (weights[:,None]*factors)
    eig, vec = torch.linalg.eigh(local_cov)
    root = (vec*eig.clamp_min(0).sqrt()) @ vec.T
    precision_gain = root @ fisher @ root
    identity = torch.eye(rank,device=nodes.device,dtype=nodes.dtype)
    d_opt = .5*torch.linalg.slogdet(identity+precision_gain).logabsdet
    fisher_probe = d_opt.argmax()
    if axes is None:
        query = root @ principal(precision_gain[fisher_probe])
        query = query/query.norm() if query.norm()>1e-10 else geometry
    else:
        query = axes.flatten()
    settings = (.5*geometry,torch.cat((.5*tilt,candidates[discrimination].flatten())),
                torch.cat((.5*query,candidates[fisher_probe])),
                candidates[torch.cat((first,follow))].flatten())
    receipt = dict(candidate_count=len(pred),prior_nodes=len(nodes),
                   discrimination_ids=discrimination.tolist(),fisher_id=int(fisher_probe),
                   first_ids=first.tolist(),followup_ids=follow.tolist(),
                   best_immediate_nats=float(immediate[best]),
                   selected_joint_logdet_nats=float(.5*log_volume.max()),
                   best_fisher_proxy_nats=float(d_opt.max()),
                   best_two_step_nats=float(value[first[0]]),
                   physical_query_candidates=physical.tolist())
    counts = dict(initial_prediction_queries=pred.numel(),initial_fisher_node_queries=pred.numel(),
                  initial_gaussian_likelihood_terms=likelihood_count,
                  initial_followup_mixture_densities=(likelihood_count//len(weights))**2)
    return settings, receipt, counts
