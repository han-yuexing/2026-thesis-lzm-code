'''
PSC (Prototype Similarity Contrastive) 损失
'''
import torch
from torch.nn import functional as F


memobank1_p = torch.randn(4, 128, device='cuda')


def get_PSC_loss1(f_map1, pseudo_label11, pseudo_label12, f_map2, pseudo_label21, pseudo_label22, high_conf_threshold=0.9):
    global memobank1_p
    pseudo_label11 = F.interpolate(pseudo_label11, (32, 32), mode='bilinear', align_corners=True)
    pseudo_label12 = F.interpolate(pseudo_label12, (32, 32), mode='bilinear', align_corners=True)
    pseudo_label21 = F.interpolate(pseudo_label21, (32, 32), mode='bilinear', align_corners=True)
    pseudo_label22 = F.interpolate(pseudo_label22, (32, 32), mode='bilinear', align_corners=True)

    n, c, _, _ = f_map1.size()

    pseudo_label11_arg = pseudo_label11.argmax(dim=1)
    pseudo_label12_arg = pseudo_label12.argmax(dim=1)

    mask_bg = (pseudo_label11_arg == 0) & (pseudo_label12_arg == 0).squeeze(1)
    mask_bg = mask_bg & (pseudo_label11.max(dim=1).values > high_conf_threshold) & (pseudo_label12.max(dim=1).values > high_conf_threshold)
    mask_class1 = (pseudo_label11_arg == 1) & (pseudo_label12_arg == 1).squeeze(1)
    mask_class1 = mask_class1 & (pseudo_label11.max(dim=1).values > high_conf_threshold) & (pseudo_label12.max(dim=1).values > high_conf_threshold)
    mask_class2 = (pseudo_label11_arg == 2) & (pseudo_label12_arg == 2).squeeze(1)
    mask_class2 = mask_class2 & (pseudo_label11.max(dim=1).values > high_conf_threshold) & (pseudo_label12.max(dim=1).values > high_conf_threshold)
    mask_class3 = (pseudo_label11_arg == 3) & (pseudo_label12_arg == 3).squeeze(1)
    mask_class3 = mask_class3 & (pseudo_label11.max(dim=1).values > high_conf_threshold) & (pseudo_label12.max(dim=1).values > high_conf_threshold)

    f_map1 = F.normalize(f_map1, dim=-1)
    f_map2 = F.normalize(f_map2, dim=-1)

    pseudomix_2 = (pseudo_label21 + pseudo_label22) / 2

    context_bg = f_map1 * mask_bg.float().detach().unsqueeze(1)
    context_bg_pool = F.normalize(
        (context_bg.reshape(n, c, -1).sum(2) /
         (mask_bg.float().reshape(n, -1).sum(1).unsqueeze(-1) + 1e-5)).unsqueeze(0),
        eps=1e-5, dim=2
    ).squeeze()

    context_cls1 = f_map1 * mask_class1.float().detach().unsqueeze(1)
    context_cls_pool1 = F.normalize(
        (context_cls1.reshape(n, c, -1).sum(2) /
         (mask_class1.float().reshape(n, -1).sum(1).unsqueeze(-1) + 1e-5)).unsqueeze(0),
        eps=1e-5, dim=2
    ).squeeze()

    context_cls2 = f_map1 * mask_class2.float().detach().unsqueeze(1)
    context_cls_pool2 = F.normalize(
        (context_cls2.reshape(n, c, -1).sum(2) /
         (mask_class2.float().reshape(n, -1).sum(1).unsqueeze(-1) + 1e-5)).unsqueeze(0),
        eps=1e-5, dim=2
    ).squeeze()

    context_cls3 = f_map1 * mask_class3.float().detach().unsqueeze(1)
    context_cls_pool3 = F.normalize(
        (context_cls3.reshape(n, c, -1).sum(2) /
         (mask_class3.float().reshape(n, -1).sum(1).unsqueeze(-1) + 1e-5)).unsqueeze(0),
        eps=1e-5, dim=2
    ).squeeze()

    # 计算两个模型预测结果的相似性（即类别是否相同）
    pseudo_label2 = pseudomix_2.argmax(dim=1)
    pseudo_label2 = pseudo_label2.reshape(-1).long()

    mask1 = pseudo_label21.max(dim=1).values > 0
    mask2 = pseudo_label22.max(dim=1).values > 0
    similarity_mask = ((pseudo_label21.argmax(dim=1) == pseudo_label22.argmax(dim=1)) & mask1 & mask2).reshape(-1)
    if not similarity_mask.any():
        similarity_mask[0] = True

    n_f, c_f, h_f, w_f = f_map2.shape
    f_map2 = f_map2.permute(0, 2, 3, 1).reshape(n_f * h_f * w_f, c_f)
    f_map2 = F.normalize(f_map2, dim=-1)
    pseudo_label2 = pseudomix_2.argmax(dim=1)
    pseudo_label2 = pseudo_label2.reshape(-1).long()

    f_map2 = f_map2[similarity_mask]
    pseudo_label2 = pseudo_label2[similarity_mask]
    positives1 = memobank1_p[pseudo_label2].clone()
    negitives1 = memobank1_p.clone()

    A1 = torch.exp(torch.sum(f_map2 * positives1, dim=-1) / 0.1)
    A2 = torch.sum(torch.exp(torch.matmul(f_map2, negitives1.transpose(0, 1)) / 0.1), dim=-1)
    loss_memo_nce1 = torch.mean(-1 * torch.log(A1 / A2))

    l1 = 0.1
    with torch.no_grad():
        memobank1_p[0] = l1 * context_bg_pool.mean(0) + (1. - l1) * memobank1_p[0]
        memobank1_p[1] = l1 * context_cls_pool1.mean(0) + (1. - l1) * memobank1_p[1]
        memobank1_p[2] = l1 * context_cls_pool2.mean(0) + (1. - l1) * memobank1_p[2]
        memobank1_p[3] = l1 * context_cls_pool3.mean(0) + (1. - l1) * memobank1_p[3]

    return loss_memo_nce1
