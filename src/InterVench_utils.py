import math

import torch
import torch.nn.functional as F
from tqdm import tqdm

# ------------------------------------------------------------------------------------------
# SAE Bench Utils
# ------------------------------------------------------------------------------------------

# ----------
# Misc
# ----------

def get_batches(crosscoder, loader_src, loader_trg, loaders):
    if not crosscoder:
        for (x_src, y_src), (x_trg, y_trg) in zip(loader_src, loader_trg):
            yield (x_src, y_src), (x_trg, y_trg)
    else:
        for batch in zip(*loaders):
            yield batch

def compute_z(crosscoder, batch, device, E_i, saes, j):
    if not crosscoder:
        (x_src, y_src), (x_trg, y_trg) = batch
        x_src = x_src.to(device)
        x_trg = x_trg.to(device)
        y_trg = y_trg.to(device)
        _, z = E_i(x_src)
        return x_trg, y_trg, z
    else:
        xs, ys, zs = [], [], []
        for (x, y), model in zip(batch, saes):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            _, z = model.encode(x)
            xs.append(x)
            ys.append(y)
            zs.append(z)
        z = sum(zs)
        return xs[j], ys[j], z

# ----------
# Reconstruction
# ----------

@torch.enable_grad()
def loss_multiclass(E, D, loader_src, loader_trg, device, epochs=1, lr=1e-3, verbose=False, warmup_steps=2000, crosscoder=False, saes=None, loaders=None, j=None):
    # loaders expected to yield (image_features, labels) with shapes (B, D) and (B,) where labels are in [0, num_classes-1].
    
    in_dim = loader_trg.dataset.x.shape[1]
    num_classes = loader_trg.dataset.y.max().item() + 1
        
    model = torch.nn.Linear(in_dim, num_classes).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    
    if crosscoder:
        loaders = [torch.utils.data.DataLoader(loader.dataset, batch_size=2048, shuffle=False) for loader in loaders]
    else:
        dataset_src = loader_src.dataset
        loader_src = torch.utils.data.DataLoader(
            dataset_src, batch_size=2048,
            shuffle=False
        )

        dataset_trg = loader_trg.dataset
        loader_trg = torch.utils.data.DataLoader(
            dataset_trg, batch_size=2048,
            shuffle=False
        )

    # Scheduler: warmup + cosine decay
    total_steps = len(loader_trg) * epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        decay_ratio = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(decay_ratio * math.pi))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    model.train()
    losses = []

    for epoch in range(epochs):
        pbar = tqdm(get_batches(crosscoder, loader_src, loader_trg, loaders), disable=not verbose)
        epoch_loss = 0.0
        n = 0
        for batch in pbar:
            with torch.no_grad():
                _, y_trg, z = compute_z(crosscoder, batch, device, E, saes, j)
                x_trg_hat = D(z)
            
            logits = model(x_trg_hat)
            loss = criterion(logits, y_trg)
            losses.append(loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item() * y_trg.size(0)
            n += y_trg.size(0)
            pbar.set_description(f"Epoch {epoch+1} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")
        if verbose:
            print(f"Epoch {epoch+1} completed. Average Loss: {epoch_loss/n:.4f}")

    return epoch_loss / n

def _siglip_loss(image_features, text_features, logit_scale=4.7650, logit_bias=-12.9324):
    """
    image_features: [B, D]
    text_features:  [B, D]
    logit_scale: scalar or parameter
    logit_bias: scalar or parameter
    """

    # normalize embeddings
    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)

    # similarity matrix
    logits = math.exp(logit_scale) * image_features @ text_features.T + logit_bias

    # positives on the diagonal
    eye = torch.eye(logits.size(0), device=logits.device)
    m1_diag1 = -torch.ones_like(logits) + 2 * eye
    loglik = torch.nn.functional.logsigmoid(m1_diag1 * logits)
    nll = -torch.sum(loglik, dim=-1)
    loss = nll.mean()

    return loss

def loss_siglip_for_vision(E, D, loader_src, loader_trg, device, fit_scale_and_bias=False, crosscoder=False, saes=None, loaders=None, j=None):
    # loaders expected to yield (image_features, text_features) with shapes (B, D) and (B, D).
    if fit_scale_and_bias:
        # TODO
        raise NotImplementedError("Fitting scale and bias is not implemented yet.")
    total_loss = 0.0
    total_samples = 0
    for batch in get_batches(crosscoder, loader_src, loader_trg, loaders):
        _, y_trg, z_src = compute_z(crosscoder, batch, device, E, saes, j)
        x_trg_hat = D(z_src)

        loss = _siglip_loss(x_trg_hat, y_trg)
        total_loss += loss.item() * y_trg.size(0)
        total_samples += y_trg.size(0)

    return total_loss / total_samples

def _contrastive_loss(logits):
    return torch.nn.functional.cross_entropy(logits, torch.arange(len(logits), device=logits.device))

def _clip_loss(similarity):
    """
    image_features: [B, D]
    text_features:  [B, D]
    logit_scale: scalar or parameter
    """
    caption_loss = _contrastive_loss(similarity)
    image_loss = _contrastive_loss(similarity.t())
    return (caption_loss + image_loss) / 2.0

def loss_CLIP_for_multimodal(
        E_1, E_2, D_1, D_2,
        loader1, loader2,
        device, mode='latent', fit_scale=False,
        lr=1e-3, epochs=1, verbose=False
    ):
    # loaders expected to yield (image_features, text_features) with shapes (B, D) and (B, D).
    assert mode in ['latent', 'concept'], "mode should be either 'latent' or 'concept'"
    
    if fit_scale:
        logit_scale = torch.nn.Parameter(torch.tensor(4.6052, device=device))
        optimizer = torch.optim.Adam([logit_scale], lr=lr)
        for epoch in range(epochs):
            total_loss = 0.0
            total_samples = 0
            for (x1, _), (x2, _) in zip(loader1, loader2):
                with torch.no_grad():
                    x1 = x1.to(device)
                    x2 = x2.to(device)

                    _, z_1 = E_1(x1)
                    if mode == 'latent':
                        x_1 = D_2(z_1)
                        x_2 = x2
                    else:
                        x_1 = z_1
                        x_2 = E_2(x2)[1]

                    # normalize embeddings
                    x_1 = F.normalize(x_1, dim=-1)
                    x_2 = F.normalize(x_2, dim=-1)
                    similarity = x_1 @ x_2.T
                    
                similarity = torch.exp(logit_scale) * similarity
                loss = _clip_loss(similarity)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x2.size(0)
                total_samples += x2.size(0)

            if verbose:
                print(f"Epoch {epoch+1} completed. Average Loss: {total_loss/total_samples:.4f} | Logit Scale: {logit_scale.item():.4f}")
    else:
        logit_scale = torch.tensor(4.6052, device=device)
        
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for (x1, _), (x2, _) in zip(loader1, loader2):
            x1 = x1.to(device)
            x2 = x2.to(device)

            _, z_1 = E_1(x1)
            if mode == 'latent':
                x_1 = D_2(z_1)
                x_2 = x2
            else:
                x_1 = z_1
                x_2 = E_2(x2)[1]

            # normalize embeddings
            x_1 = F.normalize(x_1, dim=-1)
            x_2 = F.normalize(x_2, dim=-1)
            similarity = torch.exp(logit_scale) * x_1 @ x_2.T
            loss = _clip_loss(similarity)
            total_loss += loss.item() * x2.size(0)
            total_samples += x2.size(0)

    return total_loss / total_samples

# ----------
# Detection
# ----------

# probe utils :

# probe training :

def _get_setting(loader, device, E=None):
    x = loader.dataset.x
    y = loader.dataset.y
    
    # figure out if we are in a multiclass or multilabel setting
    N, d_model = x.shape
    if E is not None:
        with torch.no_grad():
            _, z = E(loader.dataset[0][0].unsqueeze(0).to(device))
        d_model = z.shape[1]
    if y.dim() == 1:
        multiclass=True
        num_classes = y.max().item() + 1
    else:
        multiclass=False
        num_classes = y.shape[1]
    
    # compute reweighting for imbalanced classes if needed
    if multiclass:
        class_counts = torch.bincount(y, minlength=num_classes)
        class_weights = N / class_counts.clamp_min(1)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        class_counts = y.sum(dim=0) # shape: (num_classes,)
        class_weights = (N - class_counts) / class_counts.clamp_min(1)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=class_weights.to(device))
    
    return d_model, num_classes, criterion, class_weights, multiclass

def _get_probe_features(crosscoder, batch, device, E=None, saes=None, i=None):
    if crosscoder:
        images_features, labels = batch[i][0].to(device), batch[i][1].to(device)
        if E is not None:
            with torch.no_grad():
                _, _, images_features = compute_z(crosscoder, batch, device, E, saes, i) # shape: (batch_size, nb_concepts)
    else:
        images_features = batch[0].to(device)
        labels = batch[1].to(device)
        if E is not None:
            with torch.no_grad():
                _, images_features = E(images_features)
    return images_features, labels

@torch.enable_grad()
def train_classifier(train_loader, device, epochs=1, lr=1e-3, verbose=False, custom_model=None, overwrite_bs=True, E=None, crosscoder=False, saes=None, loaders=None, i=None):
    d_model, num_classes, criterion, _, multiclass = _get_setting(train_loader, device, E)
    
    if isinstance(lr, tuple):
        lr = lr[0] if multiclass else lr[1]

    # initialize model
    if custom_model is not None:
        model = custom_model.to(device)
    else:
        model = torch.nn.Linear(d_model, num_classes).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # rewrite batch size if needed.
    dataset = train_loader.dataset
    train_loader = torch.utils.data.DataLoader(
        dataset, batch_size=2048 if overwrite_bs else train_loader.batch_size,
        shuffle=True
    )
    if crosscoder:
        loaders = [torch.utils.data.DataLoader(loader.dataset, batch_size=2048 if overwrite_bs else loader.batch_size, shuffle=False) for loader in loaders]

    # Scheduler: warmup + cosine decay
    total_steps = len(train_loader) * epochs
    warmup_steps = total_steps * 2 // 5
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        decay_ratio = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(decay_ratio * math.pi))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    for epoch in range(epochs):
        pbar = tqdm((zip(*loaders) if crosscoder else train_loader), disable=not verbose)
        epoch_loss = 0.0
        n = 0
        for batch in pbar:
            images_features, labels = _get_probe_features(crosscoder, batch, device, E, saes, i)

            logits = model(images_features)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item() * labels.size(0)
            n += labels.size(0)
            pbar.set_description(f"Epoch {epoch+1} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")
        if verbose:
            print(f"Epoch {epoch+1} completed. Average Loss: {epoch_loss/n:.4f}")

    return model

@torch.enable_grad()
def train_bias_from_weights(classifiers, train_loader, verbose=False, E=None):
    # train the bias to go with the weights provided by "classifiers"
    device = classifiers.device
    
    d_model, num_classes, criterion, _, _ = _get_setting(train_loader, device, E)
    
    lr = 1e-2
    bias = torch.zeros(num_classes, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([bias], lr=lr)

    for _ in tqdm(range(5), disable=not verbose):
        k = 0
        for images_features, labels in train_loader:
            images_features = images_features.to(device)
            labels = labels.to(device)
            batch_size = labels.shape[0]
            
            with torch.no_grad():
                if E is not None:
                    _, images_features = E(images_features)
                batch_logits = images_features @ classifiers.T  # shape: (batch_size, num_classes)
            batch_logits = batch_logits + bias.unsqueeze(0)
            
            loss = criterion(batch_logits, labels)
                
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
    linear_layer = torch.nn.Linear(d_model, num_classes)
    linear_layer.weight.data = classifiers
    linear_layer.bias.data = bias
    return linear_layer.to(classifiers.device)

# probe evaluation :

@torch.no_grad()
def evaluate_classifier(test_loader, model, return_loss=False, return_expanded=False, return_baseline=False, E=None, crosscoder=False, saes=None, loaders=None, i=None):
    model.eval()
    device = next(model.parameters()).device
    
    _, num_classes, criterion, class_weights, multiclass = _get_setting(test_loader, device, E)
    if multiclass:
        return _evaluate_multiclass_classifier(test_loader, model, return_loss, num_classes, criterion, return_expanded, return_baseline=return_baseline, E=E, crosscoder=crosscoder, saes=saes, loaders=loaders, i=i)
    else:
        return _evaluate_multilabel_classifier(test_loader, model, return_loss, criterion, return_expanded, return_baseline=return_baseline, E=E, crosscoder=crosscoder, saes=saes, loaders=loaders, i=i)

@torch.no_grad()
def _evaluate_multiclass_classifier(test_loader, model, return_loss, num_classes, criterion, return_expanded=False, return_baseline=False, E=None, crosscoder=False, saes=None, loaders=None, i=None):
    model.eval()
    device = next(model.parameters()).device

    class_correct = torch.zeros(num_classes, device=device)
    baseline_class_correct = torch.zeros(num_classes, device=device)
    class_total = torch.zeros(num_classes, device=device)

    total = 0
    total_loss = 0
    baseline_loss = 0
    
    for batch in (zip(*loaders) if crosscoder else test_loader):
        images_features, labels = _get_probe_features(crosscoder, batch, device, E, saes, i)
        logits = model(images_features)

        total += labels.size(0)
        if return_loss:
            total_loss += criterion(logits, labels).item() * labels.size(0)
            if return_baseline:
                baseline_loss += criterion(torch.zeros_like(logits), labels).item() * labels.size(0)

        # accuracy for logits :
        topk = logits.topk(k=1, dim=1).indices
        correct_mask = (topk == labels.unsqueeze(1)).any(dim=1)

        class_total += torch.bincount(labels, minlength=num_classes)
        
        # accuracy for baseline logits :
        if return_baseline:
            baseline_logits = torch.zeros_like(logits)
            baseline_topk = baseline_logits.topk(k=1, dim=1).indices
            baseline_correct_mask = (baseline_topk == labels.unsqueeze(1)).any(dim=1)
            baseline_class_correct += torch.bincount(labels[baseline_correct_mask], minlength=num_classes)
        
        class_correct += torch.bincount(labels[correct_mask], minlength=num_classes)

    balanced_acc = (class_correct / class_total.clamp_min(1))
    baseline_balanced_acc = (baseline_class_correct / class_total.clamp_min(1))
    if not return_expanded:
        balanced_acc = balanced_acc.mean().item()
        baseline_balanced_acc = baseline_balanced_acc.mean().item()
        
    return balanced_acc, total_loss / total, baseline_balanced_acc, baseline_loss / total

@torch.no_grad()
def _evaluate_multilabel_classifier(test_loader, model, return_loss, criterion, return_expanded=False, return_baseline=False, E=None, crosscoder=False, saes=None, loaders=None, i=None):
    # For each class, extract all of its positive samples and a random subset of negative samples of the same size.
    # Evaluate the classifier on this balanced subset and compute accuracy.
    model.eval()
    device = next(model.parameters()).device
    
    total_loss = 0.0
    baseline_loss = 0.0
    total = 0

    if return_loss:
        for batch in (zip(*loaders) if crosscoder else test_loader):
            images_features, labels = _get_probe_features(crosscoder, batch, device, E, saes, i)
            logits = model(images_features)
            total_loss += criterion(logits, labels).item()
            if return_baseline:
                baseline_loss += criterion(torch.zeros_like(logits), labels).item()
            
            total += labels.numel()

    balanced_accuracies = torch.zeros(model.out_features, device=device)
    baseline_balanced_accuracies = torch.zeros(model.out_features, device=device)
    dataset = test_loader.dataset
    for c in range(model.out_features):
        perm = dataset.perm
        if perm is not None:
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(len(perm))
        pos_indices = (dataset.y[:, c] > 0.5).nonzero(as_tuple=True)[0]
        neg_indices = (dataset.y[:, c] < 0.5).nonzero(as_tuple=True)[0]
        neg_sampled_indices = neg_indices[torch.randperm(len(neg_indices))[:len(pos_indices)]]

        selected_indices = torch.cat([pos_indices, neg_sampled_indices], dim=0)
        if perm is not None:
             selected_indices = inv_perm[selected_indices]

        correct = 0
        total_c = 0

        # --- iterate like in loss ---
        if crosscoder:
            # build subset loaders aligned with `loaders`
            subset_loaders = [
                torch.utils.data.Subset(loader.dataset, selected_indices)
                for loader in loaders
            ]
            iterator = zip(*[
                torch.utils.data.DataLoader(subset, batch_size=test_loader.batch_size)
                for subset in subset_loaders
            ])
        else:
            subset = torch.utils.data.Subset(dataset, selected_indices)
            iterator = torch.utils.data.DataLoader(subset, batch_size=test_loader.batch_size)

        for batch in iterator:
            images_features, selected_labels = _get_probe_features(
                crosscoder, batch, device, E, saes, i
            )

            logits = model(images_features)
            preds = (logits[:, c] > 0).float()
            true_labels = (selected_labels[:, c] > 0.5).float()

            correct += (preds == true_labels).sum().item()
            total_c += true_labels.numel()

            if return_baseline:
                baseline_preds = torch.zeros_like(preds)
                baseline_balanced_accuracies[c] += (baseline_preds == true_labels).sum().item()
        
        balanced_accuracies[c] = correct / max(total_c, 1)
        baseline_balanced_accuracies[c] /= max(total_c, 1)
    
    if not return_expanded:
        balanced_accuracies = balanced_accuracies.mean().item()
        baseline_balanced_accuracies = baseline_balanced_accuracies.mean().item()

    return balanced_accuracies, total_loss / (max(total, 1)), baseline_balanced_accuracies, baseline_loss / (max(total, 1))

# probe reconstruction :

@torch.no_grad()
def MP_reconstruction(D, W, epsilon=2e-1, target_sparsity=None):
    # D : dictionary of shape (nb_concepts, d_model)
    # W : weight matrix of shape (num_classes, d_model)
    device = D.device
    W = W.to(device)
    n_atoms = D.shape[0]
    n_samples = W.shape[0]
    Z = torch.zeros((n_atoms, n_samples), device=device)

    # Pre-normalize dictionary atoms for stability
    Dn = D / (torch.linalg.norm(D, axis=1, keepdims=True) + 1e-12) # shape: (n_atoms, d_model)
    converged = torch.zeros(n_samples, dtype=torch.bool, device=device) # shape: (n_samples,)
    
    residual = W.clone().to(device)  # shape: (n_samples, d_model)
    for _ in range(n_atoms if target_sparsity is None else target_sparsity):
        corr = residual @ Dn.T  # shape: (n_samples, n_atoms)
        k = torch.argmax(torch.abs(corr), dim=1)  # shape: (n_samples,)
        alpha = corr[torch.arange(n_samples), k]  # shape: (n_samples,)
        residual[~converged] -= alpha[~converged].unsqueeze(1) * Dn[k[~converged], :]  # shape: (n_samples, d_model)
        Z[k[~converged.cpu()].cpu(), torch.arange(n_samples)[~converged.cpu()].cpu()] += alpha[~converged.cpu()]  # shape: (n_atoms, n_samples)
        # when cosine error is below epsilon, mark as converged
        Dz = D.T @ Z[:, ~converged]  # shape: (d_model, num_non_converged)
        norms = torch.linalg.norm(Dz, axis=0, keepdims=True) + 1e-12  # shape: (1, num_non_converged)
        cosim_errors = 1 - torch.sum(W[~converged.cpu()].T * Dz / norms, axis=0)  # shape: (num_non_converged,)
        if target_sparsity is None:
            converged[~converged] = cosim_errors <= epsilon
            if converged.all():
                break
    Dz = D.T @ Z  # shape: (d_model, n_samples)
    norms = torch.linalg.norm(Dz, axis=0, keepdims=True) + 1e-12  # shape: (1, n_samples)
    Z = Z / norms  # scale for cosine distance
    return Z

# sparse probes :

def _find_S(nb_concepts, num_classes, device, train_loader, D, top_k, mask=None, E=None, crosscoder=False, saes=None, loaders=None, i=None):
    means_p = torch.zeros((nb_concepts, num_classes), device=device)
    means_n = torch.zeros((nb_concepts, num_classes), device=device)
    class_counts = torch.zeros(num_classes, device=device)
    total_counts = 0
    
    for batch in (zip(*loaders) if crosscoder else train_loader):
        images_features, labels = _get_probe_features(crosscoder, batch, device, E, saes, i)
        batch_logits = (images_features @ D.T) if E is None else images_features  # shape: (batch_size, nb_concepts)
        total_counts += batch_logits.shape[0]
            
        if labels.dim() == 1: # multiclass case
            masks = F.one_hot(labels, num_classes=num_classes).float()  # shape: (batch_size, num_classes)
        else: # multilabel case
            masks = labels.float()
        means_p += (masks.T @ batch_logits).T  # shape: (num_classes, nb_concepts)
        means_n += ((1-masks).T @ batch_logits).T # shape: (num_classes, nb_concepts)
        class_counts += masks.sum(dim=0)  # shape: (num_classes,)
            
    means_p /= class_counts.unsqueeze(0).clamp_min(1)
    means_n /= (total_counts - class_counts).unsqueeze(0).clamp_min(1)
    means = (means_p + means_n) / 2 # shape: (nb_concepts, num_classes)
    
    # proxy 1 : maximize distance between means # RESULT : 0.9127 acc in 10s vs 0.5367 in 7min13
    diffs = means_p - means_n  # shape: (nb_concepts, num_classes)
    if mask is not None: # mask shape : (nb_concepts,)
        diffs = diffs * mask.unsqueeze(1)  # shape: (nb_concepts, num_classes)
    S = torch.argsort(torch.abs(diffs), dim=0, descending=True)[:top_k, :]  # shape: (top_k, num_classes)
    # Select dictionary atoms based on D : from shape (nb_concepts, d_model) to shape (top_k, num_classes, d_model)
    D_S = D[S, :]  # shape: (top_k, num_classes, d_model)
    
    return D_S, S

class SparseProbe(torch.nn.Module):
    def __init__(self, D_S, S, mask=None, E=None):
        super().__init__()
        top_k, num_classes, d_model = D_S.shape
        self.D_S = D_S.detach()  # shape: (top_k, num_classes, d_model)
        self.S = S.detach()  # shape: (top_k, num_classes)
        self.W = torch.nn.Parameter(torch.zeros((num_classes, top_k), device=D_S.device))  # shape: (num_classes, top_k)
        self.b = torch.nn.Parameter(torch.zeros(num_classes, device=D_S.device))  # shape: (num_classes,)
        self.out_features = num_classes
        self.mask = mask.detach() if mask is not None else None  # shape: (top_k, num_classes)
        self.E = E
                
    def forward(self, x):
        # x shape: (batch_size, d_model)
        # D_S shape: (top_k, num_classes, d_model)
        # W shape: (num_classes, top_k)
        # b shape: (num_classes,)
        
        W_Z = self.W * self.mask.T if self.mask is not None else self.W  # shape: (num_classes, top_k)
        
        if self.E is None: # W parameterises a probe in latent space -> project it from concept space to latent space with D_S then apply it to the input x in latent space
            W = torch.einsum('c k, k c d -> c d', W_Z, self.D_S)  # shape: (num_classes, d_model)
            logits = torch.einsum('b d, c d -> b c', x, W) + self.b  # shape: (batch_size, num_classes)
        else: # W parameterises a probe in concept space -> apply it directly to x which is already in concept space through E.
            W = W_Z  # shape: (num_classes, top_k)
            x = x[:, self.S]  # shape: (batch_size, top_k, num_classes)
            logits = torch.einsum('b k c, c k -> b c', x, W) + self.b  # shape: (batch_size, num_classes)
        return logits

def _train_sparse_probe(D_S, S, device, train_loader, mask=None, overwrite_bs=True, E=None, crosscoder=False, saes=None, loaders=None, i=None):
    classifier = SparseProbe(D_S, S, mask=mask, E=E).to(device)
    return train_classifier(train_loader, device=device, epochs=5, lr=(5e-3, 1e-2), verbose=False, custom_model=classifier, overwrite_bs=overwrite_bs, E=E, crosscoder=crosscoder, saes=saes, loaders=loaders, i=i)

def _find_sparse_probe(train_loader, num_classes, SAE, top_k=5, overwrite_bs=True, E=None, crosscoder=False, saes=None, loaders=None, i=None):
    # WARNING 2 : this uses the proxy that directions maximizing difference in means are to be selected.
    #             This is not ideal especially since the probe happens is parameterized in concept space but probes in latent space
    #             (hence the pre processing with D^T), which means two highly correlated concepts might be redundant for the probe sparsity yet
    #             with both be selected by this proxy. A Matching Pursuit approach might be more indicated here where concepts are
    #             iteratively selected based on their ability to improve upon the current residual.
    device = SAE.device
    D = SAE.get_dictionary().detach().to(device) # shape: (nb_concepts, d_model)
    nb_concepts, d_model = D.shape
    
    D_S, S = _find_S(nb_concepts, num_classes, device, train_loader, D, top_k, mask=None, E=E, crosscoder=crosscoder, saes=saes, loaders=loaders, i=i)
    return _train_sparse_probe(D_S, S, device, train_loader, mask=None, overwrite_bs=overwrite_bs, E=E, crosscoder=crosscoder, saes=saes, loaders=loaders, i=i)
