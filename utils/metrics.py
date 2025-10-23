import torch

def compute_pck(pred_kpts, gt_kpts, threshold=0.05):
    d = torch.norm(pred_kpts[:, :, :2] - gt_kpts[:, :, :2], dim=2)
    norm = torch.norm(gt_kpts[:, :, :2].max(dim=1).values - gt_kpts[:, :, :2].min(dim=1).values, dim=1).unsqueeze(1)
    return (d / norm < threshold).float().mean().item()

def compute_oks(gt_kpts, pred_kpts, sigmas=None, areas=None):
    EPSILON = torch.finfo(torch.float32).eps
    dist_sq = (gt_kpts[:, None, :, 0] - pred_kpts[..., 0]) ** 2 + (gt_kpts[:, None, :, 1] - pred_kpts[..., 1]) ** 2
    vis_mask = gt_kpts[..., 2].int() > 0
    if sigmas is None:
        sigmas = torch.tensor([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89])
    denom = 2 * (2 * sigmas) ** 2 * (areas[:, None, None] + EPSILON)
    exp_term = dist_sq / denom
    oks = (torch.exp(-exp_term) * vis_mask[:, None, :]).sum(-1) / (vis_mask[:, None, :].sum(-1) + EPSILON)
    return oks.mean()
