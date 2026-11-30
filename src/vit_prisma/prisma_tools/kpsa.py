"""
Kernelized Parameter Sensitivity Atlas (KPSA) for the MLP neurons of a HookedViT.

KPSA (Wiest, Ariq and Chowdhury, https://arxiv.org/abs/2610.12737) estimates which MLP
neurons a scalar output of the model (for example the logit margin of a class) is most
sensitive to on a new image, without a backward pass for that image. The sensitivity of
neuron j in block l is the squared gradient norm of its parameters (row j of W_in, b_in[j]
and column j of W_out), normalized over all neurons into a profile.

The atlas measures exact profiles on a set of source images once. A new image is embedded in
a query space (the model's own CLS representation by default, or any encoder such as a DINO
model), and the atlas returns the kernel-weighted average of the source profiles. The landmark
version stores one matrix of shape (n_layers * d_mlp, n_prototypes), so its query cost does not
grow with the number of sources; the exact version keeps every source profile.

Example:

    from vit_prisma.prisma_tools.kpsa import KPSA

    atlas = KPSA(model).fit(source_loader)        # one backward pass per source image
    profile = atlas.sensitivity(images)           # [batch, n_layers, d_mlp], forward only
    scores, layers, neurons = atlas.top_neurons(images, k=37)
"""

from typing import Callable, Iterable, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int

Metric = Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor]
QueryFn = Callable[[torch.Tensor], torch.Tensor]


def logit_margin(
    logits: Float[torch.Tensor, "batch n_classes"], labels: Optional[Int[torch.Tensor, "batch"]] = None
) -> Float[torch.Tensor, "batch"]:
    """
    Logit of the target class minus the largest other logit, the functional used in the KPSA paper.

    Args:
        logits (torch.Tensor): Class logits of shape (batch, n_classes).
        labels (Optional[torch.Tensor]): Target classes of shape (batch,). If None, the predicted class is used.

    Returns:
        torch.Tensor: Margins of shape (batch,).
    """
    if labels is None:
        labels = logits.argmax(-1)
    target = logits.gather(1, labels[:, None])[:, 0]
    others = logits.scatter(1, labels[:, None], float("-inf"))
    return target - others.max(-1).values


def _mlps(model) -> list:
    if getattr(model.cfg, "attn_only", False):
        raise ValueError("KPSA needs MLP blocks, but the model is attention-only.")
    mlps = [block.mlp for block in model.blocks]
    for mlp in mlps:
        if not (hasattr(mlp, "W_in") and hasattr(mlp, "W_out") and hasattr(mlp, "hook_pre")):
            raise NotImplementedError(f"KPSA supports the standard (non-gated) MLP, not {type(mlp).__name__}.")
    return mlps


def mlp_neuron_sensitivity(
    model,
    images: Float[torch.Tensor, "batch channels height width"],
    metric: Optional[Metric] = None,
    labels: Optional[Int[torch.Tensor, "batch"]] = None,
) -> Float[torch.Tensor, "batch n_layers d_mlp"]:
    """
    Exact per-image squared gradient norm of every MLP neuron's parameters.

    For one image with scalar output F, the gradient energy of neuron j is
        ||dF/dW_in[:, j]||^2 + (dF/db_in[j])^2 + ||dF/dW_out[j, :]||^2
          = d_j^T (X X^T + 1) d_j + a_j^T (Y Y^T) a_j,
    where X holds the MLP inputs of all tokens, d_j the gradient at the pre-activation, a_j the
    post-activation and Y the gradient at the MLP output. The Gram form gives all images of a batch
    from a single backward pass. This is the backpropagation reference that KPSA estimates.

    Args:
        model (HookedViT): The model, in eval mode.
        images (torch.Tensor): Images of shape (batch, channels, height, width).
        metric (Optional[Callable]): Maps (model output, labels) to one scalar per image. Defaults to
            `logit_margin`.
        labels (Optional[torch.Tensor]): Passed to `metric`; the predicted class is used if None.

    Returns:
        torch.Tensor: Gradient energies of shape (batch, n_layers, d_mlp).
    """
    metric = metric or logit_margin
    mlps = _mlps(model)
    store = [dict() for _ in mlps]
    handles = []
    for layer, mlp in enumerate(mlps):

        def save_io(module, args, output, s=store[layer]):
            s["x"] = args[0].detach()
            s["y"] = output

        handles.append(mlp.register_forward_hook(save_io))

    def save(key):
        def hook(tensor, hook):
            store[hook.layer()][key] = tensor

        return hook

    fwd_hooks = [(f"blocks.{l}.mlp.hook_pre", save("pre")) for l in range(len(mlps))]
    fwd_hooks += [(f"blocks.{l}.mlp.hook_post", save("post")) for l in range(len(mlps))]
    try:
        with torch.enable_grad(), model.hooks(fwd_hooks=fwd_hooks):
            inputs = images.detach().requires_grad_(True)
            outputs = model(inputs)
            total = metric(outputs, labels).sum()
            grads = torch.autograd.grad(total, [s["pre"] for s in store] + [s["y"] for s in store])
    finally:
        for handle in handles:
            handle.remove()
    n = len(mlps)
    energies = []
    for layer, s in enumerate(store):
        x = s["x"].float()
        a = s["post"].detach().float()
        d = grads[layer].float()
        y = grads[n + layer].float()
        gram_x = x @ x.transpose(1, 2) + 1.0  # + 1 for the bias b_in
        gram_y = y @ y.transpose(1, 2)
        energies.append((d * (gram_x @ d)).sum(1) + (a * (gram_y @ a)).sum(1))
    return torch.stack(energies, 1)


def own_representation(model) -> QueryFn:
    """
    Query function that embeds images by the model's own final representation (the output of
    ln_final at the CLS token, or its mean over tokens for global average pooling), L2-normalized.

    Args:
        model (HookedViT): The model.

    Returns:
        Callable: Maps images (batch, channels, height, width) to embeddings (batch, d_model).
    """

    def query_fn(images: torch.Tensor) -> torch.Tensor:
        cache = {}

        def save(tensor, hook):
            cache["x"] = tensor

        with torch.no_grad(), model.hooks(fwd_hooks=[("hook_ln_final", save)]):
            model(images)
        x = cache["x"]
        x = x[:, 0] if model.cfg.classification_type == "cls" else x.mean(1)
        return F.normalize(x.float(), dim=-1)

    return query_fn


def _kmeans(x: torch.Tensor, k: int, iters: int = 30, seed: int = 0) -> torch.Tensor:
    """Lloyd's k-means with k-means++ seeding."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    centers = [x[int(torch.randint(len(x), (1,), generator=g))]]
    d2 = (x - centers[0]).square().sum(1)
    for _ in range(1, k):
        idx = int(torch.multinomial((d2 / d2.sum().clamp_min(1e-12)).cpu(), 1, generator=g))
        centers.append(x[idx])
        d2 = torch.minimum(d2, (x - x[idx]).square().sum(1))
    c = torch.stack(centers)
    for _ in range(iters):
        assign = torch.cdist(x, c).argmin(1)
        sums = torch.zeros_like(c).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k).to(x.dtype)[:, None]
        c = torch.where(counts > 0, sums / counts.clamp_min(1), c)
    return c


def topk_energy_capture(
    scores: Float[torch.Tensor, "batch ..."], exact: Float[torch.Tensor, "batch ..."], k: int
) -> Float[torch.Tensor, "batch"]:
    """
    Share of the exact top-k gradient energy held by the k neurons ranked highest by `scores`.

    Args:
        scores (torch.Tensor): Estimated sensitivities, e.g. from `KPSA.sensitivity`.
        exact (torch.Tensor): Exact energies or profiles from `mlp_neuron_sensitivity`, same shape.
        k (int): Number of neurons.

    Returns:
        torch.Tensor: Values in [0, 1] of shape (batch,); 1 means the estimate picks the exact top k.
    """
    scores, exact = scores.flatten(1), exact.flatten(1).float()
    chosen = exact.gather(1, scores.topk(k, dim=1).indices).sum(1)
    return chosen / exact.topk(k, dim=1).values.sum(1)


class KPSA:
    """
    Kernelized Parameter Sensitivity Atlas over the MLP neurons of a HookedViT.

    Args:
        model (HookedViT): The model whose neurons are ranked, in eval mode.
        query_fn (Optional[Callable]): Maps images to query embeddings (batch, dim). Defaults to
            `own_representation(model)`. The paper's vision experiments use a separate self-supervised
            encoder (DINOv2-S), e.g. `lambda x: F.normalize(dino(x), dim=-1)`.
        metric (Optional[Callable]): Scalar output per image, (model output, labels) -> (batch,).
            Defaults to `logit_margin`.
        kernel (str): "landmark" (default) stores one (n_layers * d_mlp, n_prototypes) matrix;
            "exact" keeps every source profile and weights all sources by an RBF kernel.
        n_prototypes (int): Number of k-means landmarks for the landmark kernel.
        bandwidth (float): RBF bandwidth as a fraction of the root median squared distance between
            source embeddings. The paper selects 0.1 for vision on held-out queries.
        seed (int): Seed for the k-means initialization.
    """

    def __init__(
        self,
        model,
        query_fn: Optional[QueryFn] = None,
        metric: Optional[Metric] = None,
        kernel: str = "landmark",
        n_prototypes: int = 256,
        bandwidth: float = 0.1,
        seed: int = 0,
    ):
        if kernel not in ("landmark", "exact"):
            raise ValueError(f"kernel must be 'landmark' or 'exact', not {kernel!r}")
        _mlps(model)
        self.model = model
        self.query_fn = query_fn or own_representation(model)
        self.metric = metric or logit_margin
        self.kernel = kernel
        self.n_prototypes = n_prototypes
        self.bandwidth = bandwidth
        self.seed = seed
        self.shape = (model.cfg.n_layers, model.cfg.d_mlp)
        self.prototypes: Optional[torch.Tensor] = None
        self.bandwidth_sq: Optional[float] = None
        self.atlas: Optional[torch.Tensor] = None
        self.source_embeddings: Optional[torch.Tensor] = None
        self.source_profiles: Optional[torch.Tensor] = None
        self.mean_profile: Optional[torch.Tensor] = None

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _batches(
        self, data: Union[torch.Tensor, Iterable], batch_size: int, labels: Optional[torch.Tensor]
    ) -> Iterable[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        if isinstance(data, torch.Tensor):
            for i in range(0, len(data), batch_size):
                yield data[i : i + batch_size], None if labels is None else labels[i : i + batch_size]
            return
        for batch in data:
            if isinstance(batch, (tuple, list)):
                yield batch[0], batch[1] if len(batch) > 1 and isinstance(batch[1], torch.Tensor) else None
            else:
                yield batch, None

    def _responses(self, z: torch.Tensor) -> torch.Tensor:
        """L2-normalized RBF responses of embeddings to the landmarks."""
        log_r = -torch.cdist(z, self.prototypes).square() / (2 * self.bandwidth_sq)
        return F.normalize(torch.exp(log_r - log_r.max(1, keepdim=True).values), dim=1)

    def fit(
        self,
        data: Union[torch.Tensor, Iterable],
        labels: Optional[Int[torch.Tensor, "n"]] = None,
        batch_size: int = 32,
        use_labels: bool = False,
    ) -> "KPSA":
        """
        Build the atlas from source images.

        Args:
            data: A tensor of images (n, channels, height, width), or an iterable of batches (a DataLoader)
                that yields image tensors or (images, labels, ...) tuples.
            labels (Optional[torch.Tensor]): Labels for a tensor `data`.
            batch_size (int): Batch size for a tensor `data`.
            use_labels (bool): If True, the metric uses the source labels (e.g. the true-class margin);
                otherwise the predicted class, as at query time.

        Returns:
            KPSA: self.
        """
        self.model.eval()
        profiles, embeddings = [], []
        for images, y in self._batches(data, batch_size, labels):
            images = images.to(self.device)
            y = y.to(self.device) if (use_labels and y is not None) else None
            energy = mlp_neuron_sensitivity(self.model, images, self.metric, y).flatten(1)
            profiles.append((energy / energy.sum(1, keepdim=True).clamp_min(1e-30)).cpu())
            with torch.no_grad():
                embeddings.append(self.query_fn(images).float())
        profiles = torch.cat(profiles)
        z = torch.cat(embeddings)
        n = len(z)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        sub = z[torch.randperm(n, generator=g)[:4000].to(z.device)]
        d2 = torch.pdist(sub).square()
        self.bandwidth_sq = float(self.bandwidth**2 * d2[d2 > 0].median())
        self.mean_profile = profiles.mean(0).to(self.device)
        if self.kernel == "exact":
            self.source_embeddings = z
            self.source_profiles = profiles.to(self.device)
            return self
        self.prototypes = _kmeans(z, min(self.n_prototypes, n), seed=self.seed)
        self.atlas = torch.zeros(profiles.shape[1], len(self.prototypes), device=self.device)
        for i in range(0, n, 1024):
            self.atlas.addmm_(profiles[i : i + 1024].to(self.device).T, self._responses(z[i : i + 1024]))
        self.atlas /= n
        return self

    @torch.no_grad()
    def sensitivity(
        self, images: Float[torch.Tensor, "batch channels height width"]
    ) -> Float[torch.Tensor, "batch n_layers d_mlp"]:
        """
        Estimated sensitivity profile of every MLP neuron for new images, without a backward pass.

        Args:
            images (torch.Tensor): Images of shape (batch, channels, height, width).

        Returns:
            torch.Tensor: Profiles of shape (batch, n_layers, d_mlp) that sum to 1 per image.
        """
        if self.mean_profile is None:
            raise RuntimeError("Call fit() before querying the atlas.")
        z = self.query_fn(images.to(self.device)).float()
        if self.kernel == "exact":
            weights = (-torch.cdist(z, self.source_embeddings).square() / (2 * self.bandwidth_sq)).softmax(1)
            scores = weights @ self.source_profiles
        else:
            scores = self._responses(z) @ self.atlas.T
        scores = scores / scores.sum(1, keepdim=True).clamp_min(1e-30)
        return scores.view(len(z), *self.shape)

    def top_neurons(
        self, images: Float[torch.Tensor, "batch channels height width"], k: int = 37
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The k neurons with the highest estimated sensitivity per image.

        Args:
            images (torch.Tensor): Images of shape (batch, channels, height, width).
            k (int): Number of neurons (37 is 0.1% of the 36,864 MLP neurons of a ViT-B).

        Returns:
            Tuple of tensors of shape (batch, k): scores, layer indices and neuron indices.
        """
        top = self.sensitivity(images).flatten(1).topk(k, dim=1)
        return top.values, top.indices // self.shape[1], top.indices % self.shape[1]

    def state_dict(self) -> dict:
        """Atlas tensors and settings; the model and query function are not included."""
        keys = ("kernel", "n_prototypes", "bandwidth", "seed", "shape", "bandwidth_sq")
        tensors = ("prototypes", "atlas", "source_embeddings", "source_profiles", "mean_profile")
        out = {key: getattr(self, key) for key in keys}
        out.update({key: None if getattr(self, key) is None else getattr(self, key).cpu() for key in tensors})
        return out

    def load_state_dict(self, state: dict) -> "KPSA":
        """Restore an atlas saved with `torch.save(atlas.state_dict(), path)`."""
        if tuple(state["shape"]) != tuple(self.shape):
            raise ValueError(f"Atlas for MLP shape {tuple(state['shape'])}, model has {self.shape}.")
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                value = value.to(self.device)
            setattr(self, key, tuple(value) if key == "shape" else value)
        return self
