# A lot of code in this file is copied from `overcomplete.losses`.
# For distributional losses, some code is copied from LeJEPA

"""
Module containing loss functions for the Sparse Autoencoder (SAE) model.

In the Overcomplete library, the loss functions are defined as standalone functions.
They all share the same signature:
    - x: torch.Tensor
        Input tensor.
    - x_hat: torch.Tensor
        Reconstructed tensor.
    - pre_codes: torch.Tensor
        Encoded tensor before activation function.
    - codes: torch.Tensor
        Encoded tensor.
    - dictionary: torch.Tensor
        Dictionary tensor.

Additional arguments can be passed as keyword arguments.
"""

from functools import partial

import torch
from overcomplete.metrics import hoyer, kappa_4, lp, l1, dead_codes

# disable W0613 (unused-argument) to keep the same signature for all loss functions
# pylint: disable=W0613


def _mse_with_penalty(x, x_hat, pre_codes, codes, dictionary, penalty=1.0, penalty_fn=None, **kwargs):
    """
    Compute the Mean Squared Error (MSE) loss with a given penalty function.

    Loss = ||x - x_hat||^2 + penalty * penalty_fn(z)

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    x_hat : torch.Tensor
        Reconstructed tensor.
    pre_codes : torch.Tensor
        Encoded tensor before activation function.
    codes : torch.Tensor
        Encoded tensor.
    dictionary : torch.Tensor
        Dictionary tensor.
    penalty : float
        Penalty coefficient.
    penalty_fn : callable
        Penalty function.

    Returns
    -------
    torch.Tensor
        Loss value.
    """
    if isinstance(x, (list, tuple)):
        x = x[0]
    if isinstance(x_hat, (list, tuple)):
        x_hat = x_hat[0]
    if isinstance(codes, (list, tuple)):
        codes = codes[0]
    mse = (x - x_hat).square().mean()

    if penalty_fn is None:
        reg = 0.0
    else:
        reg = torch.mean(penalty_fn(codes)) * penalty

    return mse + reg


# l1 should be dependent on the codes dimension, hoyer and kappa are not
mse_l1 = partial(_mse_with_penalty, penalty_fn=l1)
mse_hoyer = partial(_mse_with_penalty, penalty_fn=hoyer)
mse_kappa_4 = partial(_mse_with_penalty, penalty_fn=kappa_4)


def mse_elastic(x, x_hat, pre_codes, codes, dictionary, alpha=0.5):
    """
    Compute the Mean Squared Error (MSE) loss with L1 penalty on the codes.

    Loss = ||x - x_hat||^2 + (1 - alpha) * ||z||_1 + alpha * ||D||^2

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    x_hat : torch.Tensor
        Reconstructed tensor.
    pre_codes : torch.Tensor
        Encoded tensor before activation function.
    codes : torch.Tensor
        Encoded tensor.
    dictionary : torch.Tensor
        Dictionary tensor.
    alpha : float, optional
        Alpha coefficient in the Elastic-net loss, control the ratio of l1 vs l2.
        alpha=0 means l1 only, alpha=1 means l2 only.

    Returns
    -------
    torch.Tensor
        Loss value.
    """
    assert 0.0 <= alpha <= 1.0

    mse = (x - x_hat).square().mean()

    l1_loss = codes.abs().mean()
    l2_loss = dictionary.square().mean()

    loss = mse + (1.0 - alpha) * l1_loss + alpha * l2_loss

    return loss


def top_k_auxiliary_loss(x, x_hat, pre_codes, codes, dictionary, penalty=0.1):
    """
    The Top-K Auxiliary loss (AuxK).

    The loss is defined in the original Top-K SAE paper:
        "Scaling and evaluating sparse autoencoders"
        by Gao et al. (2024).

    Similar to Ghost-grads, it consist in trying to "revive" the dead codes
    by trying the predict the residual using the 50% of the top non choosen codes.

    Loss = ||x - x_hat||^2 + penalty * ||x - (x_hat D * top_half(z_pre - z)||^2

    @tfel the order actually matter here! residual is x - x_hat and
    should be in this specific order.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    x_hat : torch.Tensor
        Reconstructed tensor.
    pre_codes : torch.Tensor
        Encoded tensor before activation function.
    codes : torch.Tensor
        Encoded tensor.
    dictionary : torch.Tensor
        Dictionary tensor.
    penalty : float, optional
        Penalty coefficient.
    """
    # select the 50% of non choosen codes and predict the residual
    # using those non choosen codes
    # the code choosen are the non-zero element of codes

    residual = x - x_hat
    mse = residual.square().mean()

    pre_codes = torch.relu(pre_codes)
    pre_codes = pre_codes - codes  # removing the choosen codes

    auxiliary_topk = torch.topk(pre_codes, k=pre_codes.shape[1] // 2, dim=1)
    pre_codes = torch.zeros_like(codes).scatter(-1, auxiliary_topk.indices,
                                                auxiliary_topk.values)

    residual_hat = pre_codes @ dictionary
    auxilary_mse = (residual - residual_hat).square().mean()

    loss = mse + penalty * auxilary_mse

    return loss


def reanimation_regularizer(x, x_hat, pre_codes, codes, dictionary, penalty=0.1):
    """
    Additional term to the loss function that tries to revive dead codes.

    The idea is to increase the value of the `pre_codes` to allow the dead_codes
    to fire again by pushing the `pre_codes` towards the positive orthant.

        reg = -1/(sum_i dead_mask_i) * sum_i(pre_codes_i * dead_mask_i).

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    x_hat : torch.Tensor
        Reconstructed tensor.
    pre_codes : torch.Tensor
        Encoded tensor before activation function.
    codes : torch.Tensor
        Encoded tensor.
    dictionary : torch.Tensor
        Dictionary tensor.
    penalty : float, optional
        Penalty coefficient.
    """
    # codes that havent fired in this batch
    dead_mask = dead_codes(codes)

    # push the `pre_codes` towards the positive orthant
    reg = -(pre_codes * dead_mask).sum() / (dead_mask.sum() + 1e-6)
    reg = reg * penalty

    return reg

def tr_loss(x, x_hat, pre_codes, codes, dictionary, f_E1=None, f_E2=None, f_D1=None, f_D2=None, labels=None, *args, **kwargs):
    # translation loss : D2 o E1 (x1) = x2 and D1 o E2 (x2) = x1
    # Note on scale : there can be massive scale differences between x1 and x2, so we first normalize the targets and predictions
    #                 This problem disappears once the norm of the atoms have converged to accomodate for similar activation energy
    #                 as per IsoE and contrastive losses. But before that happens, massive scale differences dominate the loss.
    #                 The correct way to deal with that is to use STANDARDIZE = True in the training script.
    if isinstance(codes, tuple):
        codes_1, codes_2 = codes
        x_1, x_2 = x
        label1, label2 = labels if labels is not None else (None, None)
        n = codes_1.shape[0]
    elif isinstance(codes, torch.Tensor):
        assert codes.shape[0] % 2 == 0, "batch size must be even"
        n = codes.shape[0] // 2
        codes_1 = codes[:n] # shape: (n, d)
        codes_2 = codes[n:] # shape: (n, d)
        x_1, x_2 = x[:n], x[n:]
        label1, label2 = labels[:n], labels[n:] if labels is not None else (None, None)
    else:
        raise ValueError("codes must be either a tuple of two tensors or a single tensor")
    
    # select indices based on label1 and label2. Only compute matched alignment losses where labels agree that pairs are matched.
    idxs = (label1 & label2).nonzero(as_tuple=True)[0] if label1 is not None and label2 is not None else torch.arange(n, device=codes.device)
    x_1, x_2 = x_1[idxs], x_2[idxs]
    codes_1, codes_2 = codes_1[idxs], codes_2[idxs]
    
    # compute loss on remaining indices
    x_1_hat = f_D1(codes_2)
    x_1, x_1_hat = x_1 / (torch.norm(x_1, dim=1, keepdim=True) + 1e-8), x_1_hat / (torch.norm(x_1_hat, dim=1, keepdim=True) + 1e-8)
    l1 = (x_1 - x_1_hat).square().mean() / (x_1.square().mean() + 1e-8)
    
    x_2_hat = f_D2(codes_1)
    x_2, x_2_hat = x_2 / (torch.norm(x_2, dim=1, keepdim=True) + 1e-8), x_2_hat / (torch.norm(x_2_hat, dim=1, keepdim=True) + 1e-8)
    l2 = (x_2 - x_2_hat).square().mean() / (x_2.square().mean() + 1e-8)
    
    return l1 + l2

def cont_loss(x, x_hat, pre_codes, codes, dictionary, labels=None, *args, **kwargs):
    # contrastive loss : E1 (x1) = E2 (x2)
    # Note on scale : in the codes we don't want scale differences, so we don't normalize the codes.
    #                 This implies that dictionary atoms can have non unit norm ! Otherwise to reconstruct something small,
    #                 the activation energy needs to be small and can't match the activation energy of something large.
    # Note : MSE is dominated by large values, where the normalization here helps to enforce the same penalty on low frequency
    #        components. It is however quite sensitive to noise on low energy components. Same for the IsoE loss below.
    if isinstance(codes, tuple):
        codes_1, codes_2 = codes
        x_1, x_2 = x
        label1, label2 = labels if labels is not None else (None, None)
        n = codes_1.shape[0]
    elif isinstance(codes, torch.Tensor):
        assert codes.shape[0] % 2 == 0, "batch size must be even"
        n = codes.shape[0] // 2
        codes_1 = codes[:n] # shape: (n, d)
        codes_2 = codes[n:] # shape: (n, d)
        x_1, x_2 = x[:n], x[n:]
        label1, label2 = labels[:n], labels[n:] if labels is not None else (None, None)
    else:
        raise ValueError("codes must be either a tuple of two tensors or a single tensor")
    
    # select indices based on label1 and label2. Only compute matched alignment losses where labels agree that pairs are matched.
    idxs = (label1 & label2).nonzero(as_tuple=True)[0] if label1 is not None and label2 is not None else torch.arange(n, device=codes.device)
    codes_1, codes_2 = codes_1[idxs], codes_2[idxs]
    
    # l = (codes_1 - codes_2).square().mean() # Some components dominate the loss (the high frequency ones) whereas
    #                                         # we would like all components to receive similar signal. To do so,
    #                                         # we normalize by the energy of each component.
    # This behaves weird. I don't understand why.
    # I'm pretty sure I messed up my normalisation, I should normalise the codes first then compute the mse. But that doesn't work, I want the magnitudes to match... Fuck.
    # shape analysis: ((n, d) - (n, d))^2, (n, d)^2 -> mean over n -> (d,), then broadcasted division (n, d) / (d,) -> mean over n,d -> scalar
    # l = (((codes_1 - codes_2).square()) / (codes_1.square().mean(dim=0) + codes_2.square().mean(dim=0) + 1e-5)).mean() 
    
    diff = codes_1 - codes_2 # shape: (n, d)
    norms1 = codes_1.norm(dim=1)**2 # shape: (n,)
    norms2 = codes_2.norm(dim=1)**2 # shape: (n,)
    err = diff.norm(dim=1)**2 # shape: (n,)
    l = err / (norms1 + norms2 + 1e-8)
    
    return l.mean()

def _empirical_cf(x, t):
    # code copied from LeJEPA
    x_expanded = x.unsqueeze(1)  # (n, 1, *)
    t_expanded = t.unsqueeze(0)  # (1, m)
    extra_dims = x.ndim - 1
    for _ in range(extra_dims):
        t_expanded = t_expanded.unsqueeze(-1)

    # Compute e^(itX_j) for all i,j
    # Real part: cos(tX), Imaginary part: sin(tX)
    real_part = torch.cos(t_expanded * x_expanded)  # (n, m, *)
    imag_part = torch.sin(t_expanded * x_expanded)  # (n, m, *)

    # Average over samples
    # TODO: handle DDP here for gather_all
    empirical_real = torch.mean(real_part, dim=0)  # (m, *)
    empirical_imag = torch.mean(imag_part, dim=0)  # (m, *)
    
    return torch.complex(empirical_real.float(), empirical_imag.float())

def _weight_function(t):
    # code copied from LeJEPA
        """
        Weight function for integration

        Parameters:
        -----------
        t : torch.Tensor
            Points where to evaluate weight

        Returns:
        --------
        torch.Tensor
            Weight values
        """
        weight_type = "gaussian"  # or "uniform"
        if weight_type == "gaussian":
            return torch.exp(-(t**2) / 2)
        elif weight_type == "uniform":
            return torch.ones_like(t)
        else:
            raise ValueError(f"Unknown weight type: {weight_type}")

def _dist_loss(x_proj, x_hat_proj):
    # x_proj : shape (n, num_slices)
    # x_hat_proj : shape (n, num_slices)
    t = torch.linspace(-3, 3, 10, device=x_proj.device) # shape: (10,)
    
    # compute empirical characteristic functions of the projections :
    cf_x = _empirical_cf(x_proj, t) # shape: (len(t), num_slices)
    cf_x_hat = _empirical_cf(x_hat_proj, t) # shape: (len(t), num_slices)
    # compute the distance between the characteristic functions :
    diff = cf_x - cf_x_hat
    squared_diff = torch.real(diff * torch.conj(diff)) # shape: (len(t), num_slices)
    weight = _weight_function(t).unsqueeze(1) # shape: (len(t), 1)
    integrand = squared_diff * weight # shape: (len(t), num_slices)
    integral = torch.trapz(integrand, t, dim=0) # shape: (num_slices,)
    
    # aggregate over slices :
    return integral.mean() # average over slices

def tr_dist_loss(x, x_hat, pre_codes, codes, dictionary, f_E1=None, f_E2=None, f_D1=None, f_D2=None, *args, **kwargs):
    # distribution version of the translation loss. See paper.
    if isinstance(codes, tuple):
        codes_1, codes_2 = codes
        x_1, x_2 = x
        n = codes_1.shape[0]
    elif isinstance(codes, torch.Tensor):
        assert codes.shape[0] % 2 == 0, "batch size must be even"
        n = codes.shape[0] // 2
        codes_1 = codes[:n] # shape: (n, d)
        codes_2 = codes[n:] # shape: (n, d)
        x_1, x_2 = x[:n], x[n:]
    else:
        raise ValueError("codes must be either a tuple of two tensors or a single tensor")
    
    num_slices=200
    
    # case x2 -> x1 :
    x_1_hat = f_D1(codes_2)
    x_1, x_1_hat = x_1 / (torch.norm(x_1, dim=1, keepdim=True) + 1e-8), x_1_hat / (torch.norm(x_1_hat, dim=1, keepdim=True) + 1e-8)
    
    d = x_1.shape[1]
    slices = torch.randn(num_slices, d, device=x_1.device) # shape: (num_slices, d)
    slices = slices / (torch.norm(slices, dim=1, keepdim=True) + 1e-8) # slices are random unit vectors. shape: (num_slices, d)
    # project both x_1 and x_1_hat on the slices :
    x_1_proj = x_1 @ slices.T # shape: (n, num_slices)
    x_1_hat_proj = x_1_hat @ slices.T # shape: (n, num_slices)
    l1 = _dist_loss(x_1_proj, x_1_hat_proj)
    
    # case x1 -> x2 :
    x_2_hat = f_D2(codes_1)
    x_2, x_2_hat = x_2 / (torch.norm(x_2, dim=1, keepdim=True) + 1e-8), x_2_hat / (torch.norm(x_2_hat, dim=1, keepdim=True) + 1e-8)
    
    d = x_2.shape[1]
    slices = torch.randn(num_slices, d, device=x_2.device) # shape: (num_slices, d)
    slices = slices / (torch.norm(slices, dim=1, keepdim=True) + 1e-8) # slices are random unit vectors. shape: (num_slices, d)
    # project both x_2 and x_2_hat on the slices :
    x_2_proj = x_2 @ slices.T # shape: (n, num_slices)
    x_2_hat_proj = x_2_hat @ slices.T # shape: (n, num_slices)
    l2 = _dist_loss(x_2_proj, x_2_hat_proj)
    
    return l1 + l2

def cont_dist_loss(x, x_hat, pre_codes, codes, dictionary, *args, **kwargs):
    # distribution version of the contrastive loss. See paper.
    if isinstance(codes, tuple):
        codes_1, codes_2 = codes
        x_1, x_2 = x
        n = codes_1.shape[0]
    elif isinstance(codes, torch.Tensor):
        assert codes.shape[0] % 2 == 0, "batch size must be even"
        n = codes.shape[0] // 2
        codes_1 = codes[:n] # shape: (n, d)
        codes_2 = codes[n:] # shape: (n, d)
        x_1, x_2 = x[:n], x[n:]
    else:
        raise ValueError("codes must be either a tuple of two tensors or a single tensor")
    
    l = _dist_loss(codes_1, codes_2)
    
    return l

def cy_loss(x, x_hat, pre_codes, codes, dictionary, f_E1=None, f_E2=None, f_D1=None, f_D2=None, *args, **kwargs):
    # This is the full cycle loss : D2 o E1 o D1 o E2 = Id
    # Note on scale : in latent space there can be massive scale differences between the two modalities or two layers,
    #                 so we normalize the target and prediction in latent space.
    #                 This problem disappears once the norm of the atoms have converged to accomodate for similar activation energy
    #                 as per IsoE and contrastive losses. But before that happens, massive scale differences dominate the loss.
    # Note : reconstruction loss is the demi cycle loss : D1 o E1 = Id
    if isinstance(codes, tuple):
        codes_1, codes_2 = codes
        x_1, x_2 = x
        n = codes_1.shape[0]
    elif isinstance(codes, torch.Tensor):
        assert codes.shape[0] % 2 == 0, "batch size must be even"
        n = codes.shape[0] // 2
        codes_1 = codes[:n] # shape: (n, d)
        codes_2 = codes[n:] # shape: (n, d)
        x_1, x_2 = x[:n], x[n:]
    else:
        raise ValueError("codes must be either a tuple of two tensors or a single tensor")
    
    x_1_hat = f_D1(f_E2(f_D2(codes_1))[0])
    err1 = (x_1 - x_1_hat).square().mean()
    var1 = (x_1 - x_1.mean(dim=0, keepdim=True)).square().mean()
    l1 = err1 / var1.clamp_min(1e-8)
    
    x_2_hat = f_D2(f_E1(f_D1(codes_2))[0])
    err2 = (x_2 - x_2_hat).square().mean()
    var2 = (x_2 - x_2.mean(dim=0, keepdim=True)).square().mean()
    l2 = err2 / var2.clamp_min(1e-8)
    
    return l1 + l2
