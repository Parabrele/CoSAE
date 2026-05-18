import torch
from tqdm import tqdm

from overcomplete.metrics import r2_score

from src.InterVench_utils import (
    get_batches, compute_z,
    train_classifier, evaluate_classifier, MP_reconstruction, train_bias_from_weights,
    _get_setting, _find_sparse_probe, _train_sparse_probe, _find_S
)

# ------------------------------------------------------------------------------------------
# Concept Alignment
# ------------------------------------------------------------------------------------------

# ----------
# Reconstruction
# ----------

@torch.no_grad()
def get_translation_R2_matrix(saes, loaders, N_max=100_000, crosscoder=False):
    # Measure variance explained by the translation
    I = len(saes)
    device = saes[0].device
    R2_matrix = torch.zeros(I, I)
    for i in tqdm(range(I)):
        for j in tqdm(range(I)):
            loader_src = loaders[i]
            loader_trg = loaders[j]
            E_i = saes[i].encode
            D_j = saes[j].decode
            r2 = 0.0
            N = 0
            
            for batch in get_batches(crosscoder, loader_src, loader_trg, loaders):
                x_trg, _, z = compute_z(crosscoder, batch, device, E_i, saes, j)
                x_trg_hat = D_j(z)
                r2 += r2_score(x_trg, x_trg_hat) * z.shape[0] # accumulate the sum of r2 scores weighted by batch size
                N += z.shape[0]
                if N >= N_max:
                    break
            R2_matrix[i, j] = r2 / N
    return R2_matrix

@torch.no_grad()
def get_translation_Faith_matrix(saes, loaders_and_losses, crosscoder=False):
    # measure loss recovered by translation
    I = len(saes)
    losses = torch.zeros(I, I)
    for i in tqdm(range(I)):
        for j in tqdm(range(I)):
            loader_src, loader_trg = loaders_and_losses[i][j][0]
            l = loaders_and_losses[i][j][1]
            loaders = [loaders_and_losses[k][j][0][0] for k in range(I)] if crosscoder else None
        
            E_i, D_j = saes[i].encode, saes[j].decode
            identity_E, identity_D, zero_E = lambda x: (None, x), lambda x: x, lambda x: (None, torch.zeros_like(E_i(x)[1]))
            l_hat = l(E_i, D_j, loader_src, loader_trg, device=saes[i].device, crosscoder=crosscoder, saes=saes, loaders=loaders, j=j) # loss of the translated embeddings
            l_star = l(identity_E, identity_D, loader_trg, loader_trg, device=saes[i].device, crosscoder=False, saes=saes, loaders=loaders, j=j) # loss of the original embeddings
            l_0 = l(zero_E, D_j, loader_src, loader_trg, device=saes[i].device, crosscoder=False, saes=saes, loaders=loaders, j=j) # baseline loss by zero ablating in concept space
            
            losses[i, j] = (l_hat - l_0) / (l_star - l_0)
    return losses

# ----------
# Detection
# ----------

# method 1 : use latent classifier weight as a proxy to select concepts of interest

@torch.no_grad()
def get_probing_recovered_translation_score(saes, train_loaders, test_loaders, mode="latent", crosscoder=False):
    if (mode=="concept") and crosscoder:
        raise NotImplementedError("Not implemented yet for this case.")
    assert mode in ["latent", "concept"], "mode should be either 'latent' or 'concept'"
    I = len(saes)
    scores = torch.zeros(I, I)
    for i in tqdm(range(I)):
        for j in tqdm(range(I)):
            train_loader_src = train_loaders[i]
            train_loader_trg = train_loaders[j]
            test_loaders_trg = test_loaders[j]
            E_i, E_j = saes[i].encode, saes[j].encode
            D_i = saes[i].get_dictionary()
            D_j = saes[j].get_dictionary()
            
            GT_classifier_i = train_classifier(train_loader_src, device=saes[0].device, epochs=5, lr=(5e-4, 1e-2), verbose=False)
            GT_classifier_j = train_classifier(train_loader_trg, device=saes[0].device, epochs=5, lr=(5e-4, 1e-2), verbose=False)
            
            _, GT_loss, _, zero_loss = evaluate_classifier(test_loaders_trg, GT_classifier_j, return_loss=True, return_baseline=True)

            Z = MP_reconstruction(D_i, GT_classifier_i.weight.detach().cpu(), target_sparsity=5) # encode with source dictionary # shape: (nb_concepts, num_classes)
            if mode == "latent":
                W = Z.T @ D_j # decode with target dictionary # shape: (num_classes, d_model)
                recovered_classifier = train_bias_from_weights(W.detach(), train_loader_trg, verbose=False)
                _, recovered_loss, _, _ = evaluate_classifier(test_loaders_trg, recovered_classifier, return_loss=True)
            else: # mode == "concept"
                W = Z.T # keep in concept space
                recovered_classifier = train_bias_from_weights(W.detach(), train_loader_trg, verbose=False, E=E_j)
                _, recovered_loss, _, _ = evaluate_classifier(test_loaders_trg, recovered_classifier, return_loss=True, E=E_j)
            
            # compute scores :
            scores[i, j] = (recovered_loss - zero_loss) / (GT_loss - zero_loss)
        
    return scores

# method 2 : use differences in mean as a proxy to select concepts of interest.

@torch.no_grad()
def get_sparse_probing_translation_score(saes, train_loaders, test_loaders, mode="latent", crosscoder=False):
    assert mode in ["latent", "concept"], "mode should be either 'latent' or 'concept'"
    I = len(saes)
    scores = torch.zeros(I, I)
    for i in tqdm(range(I)):
        for j in tqdm(range(I)):
            train_loader_src = train_loaders[i]
            test_loaders_trg = test_loaders[j]
            E_i, E_j = (saes[i].encode, saes[j].encode) if mode=="concept" else (None, None)
            D_j = saes[j].get_dictionary()

            _, num_classes, _, _, _ = _get_setting(train_loader_src, saes[i].device, E=E_i)
            sparse_classifier = _find_sparse_probe(train_loader_src, num_classes=num_classes, SAE=saes[i], top_k=5, E=E_i, crosscoder=crosscoder, saes=saes, loaders=train_loaders, i=i)
            # Now sparse_classifier contains :
            # - D_S : the feature vectors of the dictionary corresponding to the chosen concepts.
            # - W : the sparse weight of the probes, weighting the importance of each concept in D_S.
            # - b : the bias term of the probe.
            # - S : the memory of the set of atoms selected.
            # To translate the probe, we only need to switch D_S as extracted from Dict_i to extracted from Dict_j
            sparse_classifier.D_S = D_j[sparse_classifier.S, :]
            sparse_classifier.E = E_j
            sparse_acc, _, _, _ = evaluate_classifier(test_loaders_trg, sparse_classifier, E=E_j, crosscoder=crosscoder, saes=saes, loaders=test_loaders, i=j)
            
            # compute scores :
            scores[i, j] = sparse_acc
        
    return scores

# ----------
# Disentanglement
# ----------

def _mask_find(nb_concepts, unique_S_forget, device):
    mask_find = torch.ones(nb_concepts, dtype=torch.bool, device=device)
    mask_find[unique_S_forget] = False
    return mask_find

def _mask_train(S, concepts_to_remove):
    mask_train = torch.ones_like(S, dtype=torch.bool)
    for c in concepts_to_remove:
        mask_train = mask_train & (S != c)
    return mask_train

def get_unlearning_translation(saes, retain_loaders, forget_loaders, utility_loaders, mode="latent", crosscoder=False):
    # metric choices :
    # - score = u - f : losing 1 point of utility is worth gaining 1 point of forget.
    #     - very interpretable
    #     - don't penalise mediocre tradeoffs with both ok-ish utility and forget scores.
    # - scores = u (1 - f) : 
    #     - high perfs requires both high utility and high forget, so it penalises mediocre tradeoffs more.
    # - scores = - ||(1-u, f)||^p_p :
    #     - distance to pareto optimal point (u=1, f=0),
    #     - clean visualization in the (u, f) plane
    #     - less interpretable scaling than the other two.
    assert mode in ["latent", "concept"], "mode should be either 'latent' or 'concept'"
    I = len(saes)
    scores = torch.zeros(I, I)
    for i in tqdm(range(I)):
        for j in tqdm(range(I)):
            # retain_src = retain_loaders[i]
            forget_src = forget_loaders[i]
            utility_src = utility_loaders[i]
            
            forget_trg = forget_loaders[j]
            utility_trg = utility_loaders[j]
            
            sae_i = saes[i]
            sae_j = saes[j]
            E_i, E_j = (sae_i.encode, sae_j.encode) if mode == "concept" else (None, None)
            D_i = sae_i.get_dictionary()
            D_j = sae_j.get_dictionary()
            
            nb_concepts, d_model = D_i.shape
            
            _, num_classes_forget, _, _, _ = _get_setting(forget_src, sae_i.device, E=E_i)
            _, num_classes_utility, _, _, _ = _get_setting(utility_src, sae_i.device, E=E_i)
            
            # -----
            # get accuracy pre forgetting
            # -----
            D_S_utility, S_utility = _find_S(nb_concepts, num_classes_utility, device=sae_i.device, train_loader=utility_src, D=D_i, top_k=5, E=E_i, crosscoder=crosscoder, saes=saes, loaders=utility_loaders, i=i)#, mask=mask_find)
            utility_classifier = _train_sparse_probe(D_S_utility, S_utility, sae_i.device, utility_src, E=E_i, crosscoder=crosscoder, saes=saes, loaders=utility_loaders, i=i)
            utility_classifier.D_S = D_j[S_utility, :]
            utility_classifier.E = E_j
            acc_utility_pre, _, _, _ = evaluate_classifier(utility_trg, utility_classifier, E=E_j, crosscoder=crosscoder, saes=saes, loaders=utility_loaders, i=j)
            
            D_S_forget, S_forget = _find_S(nb_concepts, num_classes_forget, device=sae_i.device, train_loader=forget_src, D=D_i, top_k=5, E=E_i, crosscoder=crosscoder, saes=saes, loaders=forget_loaders, i=i)
            forget_classifier = _train_sparse_probe(D_S_forget, S_forget, sae_i.device, forget_src, E=E_i, crosscoder=crosscoder, saes=saes, loaders=forget_loaders, i=i)
            forget_classifier.D_S = D_j[S_forget, :]
            forget_classifier.E = E_j
            acc_forget_pre, _, _, _ = evaluate_classifier(forget_trg, forget_classifier, E=E_j, crosscoder=crosscoder, saes=saes, loaders=forget_loaders, i=j)
            
            # -----
            # get accuracy post forgetting
            # -----
            
            # get set of task specific concepts in source SAE :
            # we will just blindly remove the concepts that are most predictive of the forget set for now.

            # create sparse probe on utility and forget sets without any of the concepts in S_forget
            unique_S_forget = torch.unique(S_forget) # shape: (num_concepts_to_remove,)
            # mask_find = _mask_find(nb_concepts, unique_S_forget, device=sae_i.device)
            
            mask_train_utility = _mask_train(S_utility, unique_S_forget)
            utility_classifier = _train_sparse_probe(D_S_utility, S_utility, sae_i.device, utility_src, mask=mask_train_utility, E=E_i, crosscoder=crosscoder, saes=saes, loaders=utility_loaders, i=i)
            utility_classifier.D_S = D_j[S_utility, :]
            utility_classifier.E = E_j
            acc_utility_post, _, acc_utility_0, _ = evaluate_classifier(utility_trg, utility_classifier, return_baseline=True, E=E_j, crosscoder=crosscoder, saes=saes, loaders=utility_loaders, i=j)
            
            mask_train_forget = _mask_train(S_forget, unique_S_forget)
            forget_classifier = _train_sparse_probe(D_S_forget, S_forget, sae_i.device, forget_src, mask=mask_train_forget, E=E_i, crosscoder=crosscoder, saes=saes, loaders=forget_loaders, i=i)
            forget_classifier.D_S = D_j[S_forget, :]
            forget_classifier.E = E_j
            acc_forget_post, _, acc_forget_0, _ = evaluate_classifier(forget_trg, forget_classifier, return_baseline=True, E=E_j, crosscoder=crosscoder, saes=saes, loaders=forget_loaders, i=j)
            
            print(f"SAE {i} -> SAE {j} | Utility acc pre: {acc_utility_pre:.4f}, post: {acc_utility_post:.4f}, zero: {acc_utility_0:.4f} | Forget acc pre: {acc_forget_pre:.4f}, post: {acc_forget_post:.4f}, zero: {acc_forget_0:.4f}")
            # delta_utility = acc_utility_post - acc_utility_pre
            # delta_utility_0 = acc_utility_0 - acc_utility_pre
            # delta_forget = acc_forget_post - acc_forget_pre
            # delta_forget_0 = acc_forget_0 - acc_forget_pre
            recovered_utility = (acc_utility_post - acc_utility_0) / (acc_utility_pre - acc_utility_0)
            recovered_forget = (acc_forget_post - acc_forget_0) / (acc_forget_pre - acc_forget_0)
            scores[i, j] = recovered_utility * (1 - recovered_forget)
    return scores

class SelectLabel(torch.utils.data.Dataset):
    def __init__(self, dataset, label_idx):
        self.dataset = dataset
        self.label_idx = label_idx  # 1 -> label1, 2 -> label2
        
        self.x = dataset.x
        self.perm = dataset.perm
        self.y = dataset.y1 if label_idx == 1 else dataset.y2

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, l1, l2 = self.dataset[i]
        label = (l1, l2)[self.label_idx - 1]
        return x, label

def _wrap_loader(loader, overwrite_bs=None):
    ds = loader.dataset
    bs = loader.batch_size if overwrite_bs is None else overwrite_bs

    loader_l1 = torch.utils.data.DataLoader(
        SelectLabel(ds, 1),
        batch_size=bs,
        shuffle=loader.shuffle if hasattr(loader, "shuffle") else False,
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=loader.pin_memory,
        drop_last=loader.drop_last,
    )
    loader_l2 = torch.utils.data.DataLoader(
        SelectLabel(ds, 2),
        batch_size=bs,
        shuffle=loader.shuffle if hasattr(loader, "shuffle") else False,
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=loader.pin_memory,
        drop_last=loader.drop_last,
    )
    return loader_l1, loader_l2

def get_scr_translation(saes, unbalanced_train_loaders, balanced_train_loaders, test_loaders, mode="latent", crosscoder=False):
    # Measure disentanglement through separating spurious features
    
    # saes : list of SAEs trained on various latents
    # train_loaders : list of loaders returning latents and label1 and label2
    # test_loaders : list of loaders returning latents and label1 and label2
    
    # train and test accuracy : label 1 (e.g. land birds vs waterbirds)
    # train label 2 : spuriously correlated to label 1 (e.g. background color)
    # test label 2 : balanced, correlation removed.
    # Measure generalisation of probes to test set.
    # Control : standard linear probe (either through method 1 or through method 2) -> get S.
    # I hereby arbitrarilly decide to use method 2. It's much better and faster than method 1.
    # SCR : - automatically identify concepts in S that are predictors of label 2
    #       - zero them out -> get S'
    #       - retrain probe on S'
    # score : (acc_decorr - acc_corr) / (acc_oracle - acc_corr)
    #         - acc_decorr : accuracy of the probe retrained on S'
    #         - acc_corr : accuracy of original probe trained on S
    #         - acc_oracle : accuracy of a probe trained on the test set.
    assert mode in ["latent", "concept"], "mode should be either 'latent' or 'concept'"
    I = len(saes)
    scores = torch.zeros(I, I)
    for i in tqdm(range(I)):
        for j in tqdm(range(I)):
            # deal with loaders :
            unbalanced_train_loader_src = unbalanced_train_loaders[i]
            u_src_label1, u_src_label2 = _wrap_loader(unbalanced_train_loader_src, overwrite_bs=16)
            balanced_train_loader_src = balanced_train_loaders[i]
            b_src_label1, b_src_label2 = _wrap_loader(balanced_train_loader_src, overwrite_bs=16)
            test_loaders_src = test_loaders[i]
            test_src_label1, test_src_label2 = _wrap_loader(test_loaders_src, overwrite_bs=16)
            unbalanced_train_loader_trg = unbalanced_train_loaders[j]
            balanced_train_loader_trg = balanced_train_loaders[j]
            b_trg_label1, b_trg_label2 = _wrap_loader(balanced_train_loader_trg, overwrite_bs=16)
            test_loaders_trg = test_loaders[j]
            test_trg_label1, test_trg_label2 = _wrap_loader(test_loaders_trg, overwrite_bs=16)
            
            u_label1, u_label2, b_label1, b_label2, test_label1, test_label2 = [], [], [], [], [], []
            if crosscoder:
                for k in range(I):
                    u1, u2 = _wrap_loader(unbalanced_train_loaders[k], overwrite_bs=16)
                    b1, b2 = _wrap_loader(balanced_train_loaders[k], overwrite_bs=16)
                    t1, t2 = _wrap_loader(test_loaders[k], overwrite_bs=16)
                    
                    u_label1.append(u1), u_label2.append(u2)
                    b_label1.append(b1), b_label2.append(b2)
                    test_label1.append(t1), test_label2.append(t2)
            
            # other settings :
            E_i, E_j = (saes[i].encode, saes[j].encode) if mode == "concept" else (None, None)
            D_i = saes[i].get_dictionary()
            D_j = saes[j].get_dictionary()
            
            nb_concepts, d_model = D_i.shape
            _, num_classes, _, _, _ = _get_setting(b_src_label1, saes[i].device, E=E_i)
            
            # -----
            # get oracle probe :
            # -----
            sparse_oracle = _find_sparse_probe(b_trg_label1, num_classes=num_classes, SAE=saes[j], overwrite_bs=False, E=E_j, crosscoder=crosscoder, saes=saes, loaders=b_label1, i=j)
            acc_oracle, _, _, _ = evaluate_classifier(test_trg_label1, sparse_oracle, E=E_j, crosscoder=crosscoder, saes=saes, loaders=test_label1, i=j)
            
            # -----
            # get biased sparse probe :
            # -----
            sparse_classifier = _find_sparse_probe(u_src_label1, num_classes=num_classes, SAE=saes[i], overwrite_bs=False, E=E_i, crosscoder=crosscoder, saes=saes, loaders=u_label1, i=i)
            S_corr = sparse_classifier.S # shape: (top_k, num_classes)
            sparse_classifier.D_S = D_j[S_corr, :] # shape: (top_k, num_classes, d_model)
            sparse_classifier.E = E_j
            acc_corr, _, _, _ = evaluate_classifier(test_trg_label1, sparse_classifier, E=E_j, crosscoder=crosscoder, saes=saes, loaders=test_label1, i=j)
            
            # -----
            # get decorrelated sparse probe :
            # -----
            # identify concepts in S that are predictors of label 2
            # Recall that each element of S corresponds to the index of a concept.
            # Get the unique concept indices in S :
            unique_concepts = torch.unique(S_corr) # shape: (num_unique_concepts,)
            # compute accuracy of probes trained on each concept separately to predict label 1 and label 2.
            acc_label1 = torch.zeros(unique_concepts.shape[0], device=S_corr.device) # shape: (num_unique_concepts,)
            acc_label2 = torch.zeros(unique_concepts.shape[0], device=S_corr.device) # shape: (num_unique_concepts,)
            
            for k, concept_idx in enumerate(unique_concepts):
                S_idx = torch.tensor([[concept_idx]], device=S_corr.device).expand(-1, S_corr.shape[1]) # shape: (1, num_classes)
                D_S_idx = D_j[S_idx, :] # shape: (1, num_classes, d_model)
                idx_probe_label1 = _train_sparse_probe(D_S_idx, S_idx, saes[i].device, u_src_label1, overwrite_bs=False, E=E_i, crosscoder=crosscoder, saes=saes, loaders=u_label1, i=i) # probe trained on label 1 with only the concept of interest
                acc_label1[k] = evaluate_classifier(test_src_label1, idx_probe_label1, E=E_i, crosscoder=crosscoder, saes=saes, loaders=test_label1, i=i)[0]
                idx_probe_label2 = _train_sparse_probe(D_S_idx, S_idx, saes[i].device, u_src_label2, overwrite_bs=False, E=E_i, crosscoder=crosscoder, saes=saes, loaders=u_label2, i=i) # probe trained on label 2 with only the concept of interest
                acc_label2[k] = evaluate_classifier(test_src_label2, idx_probe_label2, E=E_i, crosscoder=crosscoder, saes=saes, loaders=test_label2, i=i)[0]
            # discard concepts that are more predictive of label 2 than label 1
            delta = acc_label2 - acc_label1 # shape: (num_unique_concepts,)
            concepts_to_zero = unique_concepts[delta > 0] # shape: (num_concepts_to_zero,)

            # create the binary mask with the same shape as S where concepts to zero are marked with 0 and the rest with 1
            mask_find = _mask_find(nb_concepts, concepts_to_zero, device=saes[i].device)
            
            # retrain probe on S' (with the same D_S but with the mask applied to W)
            D_S_decorr, S_decorr = _find_S(nb_concepts, num_classes, device=saes[i].device, train_loader=u_src_label1, D=D_i, top_k=5, E=E_i, crosscoder=crosscoder, saes=saes, loaders=u_label1, i=i)#, mask=mask_find)
            mask_train = _mask_train(S_decorr, concepts_to_zero)
            sparse_masked = _train_sparse_probe(
                D_S=D_S_decorr, S=S_decorr, device=saes[i].device, train_loader=u_src_label1, overwrite_bs=False, mask=mask_train, E=E_i, crosscoder=crosscoder, saes=saes, loaders=u_label1, i=i
            )
            sparse_masked.D_S = D_j[S_decorr, :]
            sparse_masked.E = E_j
            acc_decorr = evaluate_classifier(test_trg_label1, sparse_masked, E=E_j, crosscoder=crosscoder, saes=saes, loaders=test_label1, i=j)[0]
            
            # compute score :
            print(f"SAE {i} -> SAE {j} | Oracle acc: {acc_oracle:.4f} | Corr acc: {acc_corr:.4f}, decorr: {acc_decorr:.4f}")
            scores[i, j] = (acc_decorr - acc_corr) / (acc_oracle - acc_corr)
            
    return scores

def get_tpp_translation(saes, train_loaders, test_loaders, mode="latent", crosscoder=False):
    # Measure disentanglement through class-specific control
    # when perturbing class c, score is (acc_perturbed_all - acc_original_all) - (acc_perturbed_c - acc_original_c)
    assert mode in ["latent", "concept"], "mode should be either 'latent' or 'concept'"
    I = len(saes)
    scores = torch.zeros(I, I)
    for i in tqdm(range(I)):
        for j in tqdm(range(I)):
            train_src = train_loaders[i]
            test_src = test_loaders[i]
            train_trg = train_loaders[j]
            test_trg = test_loaders[j]
            
            sae_i = saes[i]
            sae_j = saes[j]
            
            E_i, E_j = (sae_i.encode, sae_j.encode) if mode == "concept" else (None, None)
            D_i = sae_i.get_dictionary()
            D_j = sae_j.get_dictionary()
            
            nb_concepts, d_model = D_i.shape
            _, num_classes, _, _, _ = _get_setting(train_src, sae_i.device, E=E_i)
            
            # get original probe and accuracy
            original_probe = _find_sparse_probe(train_trg, num_classes=num_classes, SAE=sae_j, top_k=5, E=E_j, crosscoder=crosscoder, saes=saes, loaders=train_loaders, i=j)
            S_original = original_probe.S # shape: (top_k, num_classes)
            acc_original, _, acc_0, _ = evaluate_classifier(test_trg, original_probe, return_expanded=True, return_baseline=True, E=E_j, crosscoder=crosscoder, saes=saes, loaders=test_loaders, i=j)
            
            # chose randomly some amount of classes to be perturbed.
            alpha = 0.02 # that's about 20 classes in ImageNet
            c_perturbed = torch.randperm(num_classes)[:int(alpha*num_classes)] # shape: (num_perturbed_classes,)
            S_c = S_original[:, c_perturbed] # shape: (top_k, num_perturbed_classes)
            S_c = torch.unique(S_c) # shape: (num_concepts_to_perturb,)
            mask_find = _mask_find(nb_concepts, S_c, device=sae_i.device)
            D_S_perturbed, S_perturbed = _find_S(nb_concepts, num_classes, device=sae_i.device, train_loader=train_src, D=D_i, top_k=5, E=E_i, crosscoder=crosscoder, saes=saes, loaders=train_loaders, i=i)#, mask=mask_find)
            mask_train = _mask_train(S_perturbed, S_c)
            perturbed_probe = _train_sparse_probe(D_S_perturbed, S_perturbed, sae_i.device, train_src, mask=mask_train, E=E_i, crosscoder=crosscoder, saes=saes, loaders=train_loaders, i=i)
            perturbed_probe.D_S = D_j[S_perturbed, :]
            perturbed_probe.E = E_j
            acc_perturbed, _, _, _ = evaluate_classifier(test_trg, perturbed_probe, return_expanded=True, E=E_j, crosscoder=crosscoder, saes=saes, loaders=test_loaders, i=j)
            all_but_c = [k for k in range(num_classes) if k not in c_perturbed]

            recovered_utility = (acc_perturbed[all_but_c].mean() - acc_0[all_but_c].mean()) / (acc_original[all_but_c].mean() - acc_0[all_but_c].mean())
            recovered_forget = (acc_perturbed[c_perturbed].mean() - acc_0[c_perturbed].mean()) / (acc_original[c_perturbed].mean() - acc_0[c_perturbed].mean())
            
            scores[i, j] = recovered_utility * (1 - recovered_forget)
            # Note : the code above is empirically the same as below, but runs much faster since it does not require retraining for each selected class.
            # # get perturbed probe and accuracy
            # for c in c_perturbed:
            #     S_c = S_original[:, c] # shape: (top_k,)
            #     mask_find = _mask_find(nb_concepts, S_c, device=sae_i.device)
            #     D_S_perturbed, S_perturbed = _find_S(nb_concepts, num_classes, device=sae_i.device, train_loader=train_src, D=D_i, top_k=5)#, mask=mask_find)
            #     mask_train = _mask_train(S_perturbed, S_c)
            #     perturbed_probe = _train_sparse_probe(D_S_perturbed, S_perturbed, sae_i.device, train_src, mask=mask_train)
            #     perturbed_probe.D_S = D_j[S_perturbed, :]
            #     acc_perturbed = evaluate_classifier(test_trg, perturbed_probe, return_loss=False, return_expanded=True)
            #     all_but_c = [k for k in range(num_classes) if k != c]
            #     print(f"Class {c} - Acc original : {acc_original[c].item():.4f}, Acc perturbed : {acc_perturbed[c].item():.4f}, Acc original all but c : {acc_original[all_but_c].mean():.4f}, Acc perturbed all but c : {acc_perturbed[all_but_c].mean():.4f}")
            #     scores[i, j] += (acc_perturbed[all_but_c].cpu() - acc_original[all_but_c].cpu()).mean() - (acc_perturbed[c].cpu() - acc_original[c].cpu()).item()
            # scores[i, j] /= len(c_perturbed)

    return scores
