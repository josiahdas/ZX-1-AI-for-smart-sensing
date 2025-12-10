import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from collections import abc
# from pointnet2_ops import pointnet2_utils   # REMOVED for Windows inference

# -----------------------------
# Pure-PyTorch FPS replacements
# -----------------------------
@torch.no_grad()
def _torch_fps_indices(xyz, n_samples):
    """
    xyz: [B, N, 3] float tensor on any device
    returns: [B, n_samples] long indices
    """
    B, N, _ = xyz.shape
    n_samples = min(n_samples, N)
    device = xyz.device

    # initialize arrays
    centroids = torch.zeros(B, n_samples, dtype=torch.long, device=device)
    # distances to selected set
    dist = torch.full((B, N), float("inf"), device=device)
    # pick a random initial point per batch
    farthest = torch.randint(0, N, (B,), device=device)

    batch_arange = torch.arange(B, device=device)
    for i in range(n_samples):
        centroids[:, i] = farthest
        centroid_xyz = xyz[batch_arange, farthest].unsqueeze(1)  # [B,1,3]
        d = torch.sum((xyz - centroid_xyz) ** 2, dim=-1)         # [B,N]
        dist = torch.minimum(dist, d)
        farthest = torch.max(dist, dim=1).indices
    return centroids

@torch.no_grad()
def fps(data, number):
    """
    data: [B, N, 3] -> returns [B, number, 3]
    Pure-PyTorch farthest point sampling + gather
    """
    B, N, C = data.shape
    idx = _torch_fps_indices(data, number)  # [B, M]
    idx_exp = idx.unsqueeze(-1).expand(-1, -1, C)  # [B,M,3]
    out = torch.gather(data, 1, idx_exp).contiguous()
    return out

def jitter_points(pc, std=0.01, clip=0.05):
    bsize = pc.size(0)
    for i in range(bsize):
        jittered_data = pc.new(pc.size(1), 3).normal_(mean=0.0, std=std).clamp_(-clip, clip)
        pc[i, :, 0:3] += jittered_data
    return pc

def random_sample(data, number):
    '''
        data B N 3
        number int
    '''
    assert data.size(1) >= number
    assert len(data.shape) == 3
    B, N, C = data.shape
    # sample without replacement per batch
    idx = torch.stack([torch.randperm(N, device=data.device)[:number] for _ in range(B)], dim=0)
    data = torch.gather(data, 1, idx.unsqueeze(-1).expand(-1, -1, C))
    return data

def worker_init_fn(worker_id):
    np.random.seed(np.random.get_state()[1][0] + worker_id)

def build_lambda_sche(opti, config, last_epoch=-1):
    if config.get('decay_step') is not None:
        warming_up_t = getattr(config, 'warmingup_e', 0)
        lr_lbmd = lambda e: max(config.lr_decay ** ((e - warming_up_t) / config.decay_step), config.lowest_decay) if e >= warming_up_t else max(e / max(warming_up_t, 1), 0.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opti, lr_lbmd, last_epoch=last_epoch)
    else:
        raise NotImplementedError()
    return scheduler

def build_lambda_bnsche(model, config, last_epoch=-1):
    if config.get('decay_step') is not None:
        bnm_lmbd = lambda e: max(config.bn_momentum * config.bn_decay ** (e / config.decay_step), config.lowest_decay)
        bnm_scheduler = BNMomentumScheduler(model, bnm_lmbd, last_epoch=last_epoch)
    else:
        raise NotImplementedError()
    return bnm_scheduler

def set_random_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def is_seq_of(seq, expected_type, seq_type=None):
    if seq_type is None:
        exp_seq_type = abc.Sequence
    else:
        assert isinstance(seq_type, type)
        exp_seq_type = seq_type
    if not isinstance(seq, exp_seq_type):
        return False
    for item in seq:
        if not isinstance(item, expected_type):
            return False
    return True

def set_bn_momentum_default(bn_momentum):
    def fn(m):
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.momentum = bn_momentum
    return fn

class BNMomentumScheduler(object):
    def __init__(self, model, bn_lambda, last_epoch=-1, setter=set_bn_momentum_default):
        if not isinstance(model, nn.Module):
            raise RuntimeError("Class '{}' is not a PyTorch nn Module".format(type(model).__name__))
        self.model = model
        self.setter = setter
        self.lmbd = bn_lambda
        self.step(last_epoch + 1)
        self.last_epoch = last_epoch

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch
        self.model.apply(self.setter(self.lmbd(epoch)))

    def get_momentum(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        return self.lmbd(epoch)

def seprate_point_cloud(xyz, num_points, crop, fixed_points=None, padding_zeros=False):
    '''
    separate point cloud: generate incomplete point cloud with a set number.
    xyz: [B, N, 3]
    '''
    _, n, c = xyz.shape
    assert n == num_points
    assert c == 3
    if crop == num_points:
        return xyz, None

    INPUT, CROP = [], []
    device = xyz.device

    for points in xyz:
        if isinstance(crop, list):
            num_crop = random.randint(crop[0], crop[1])
        else:
            num_crop = crop

        points = points.unsqueeze(0)  # [1, N, 3]

        if fixed_points is None:
            center = F.normalize(torch.randn(1, 1, 3, device=device), p=2, dim=-1)
        else:
            if isinstance(fixed_points, list):
                fixed_point = random.sample(fixed_points, 1)[0]
            else:
                fixed_point = fixed_points
            center = fixed_point.reshape(1, 1, 3).to(device)

        distance_matrix = torch.norm(center.unsqueeze(2) - points.unsqueeze(1), p=2, dim=-1)  # [1,1,N]
        idx = torch.argsort(distance_matrix, dim=-1, descending=False)[0, 0]  # [N]

        if padding_zeros:
            input_data = points.clone()
            input_data[0, idx[:num_crop]] = 0
        else:
            input_data = points.clone()[0, idx[num_crop:]].unsqueeze(0)  # [1, N - num_crop, 3]

        crop_data = points.clone()[0, idx[:num_crop]].unsqueeze(0)       # [1, num_crop, 3]

        if isinstance(crop, list):
            INPUT.append(fps(input_data, 2048))
            CROP.append(fps(crop_data, 2048))
        else:
            INPUT.append(input_data)
            CROP.append(crop_data)

    input_data = torch.cat(INPUT, dim=0)  # [B, *, 3]
    crop_data  = torch.cat(CROP,  dim=0)  # [B, *, 3]
    return input_data.contiguous(), crop_data.contiguous()

def get_ptcloud_img(ptcloud):
    fig = plt.figure(figsize=(8, 8))
    x, z, y = ptcloud.transpose(1, 0)
    try:
        ax = fig.gca(projection=Axes3D.name, adjustable='box')
    except:
        ax = fig.add_subplot(projection=Axes3D.name, adjustable='box')
    ax.axis('off')
    ax.view_init(30, 45)
    maxv, minv = np.max(ptcloud), np.min(ptcloud)
    ax.set_xbound(minv, maxv)
    ax.set_ybound(minv, maxv)
    ax.set_zbound(minv, maxv)
    ax.scatter(x, y, z, zdir='z', c=x, cmap='jet')

    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    return img

def visualize_KITTI(path, data_list, titles=['input','pred'], cmap=['bwr','autumn'], zdir='y',
                    xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1)):
    fig = plt.figure(figsize=(6*len(data_list), 6))
    cmax = data_list[-1][:,0].max()
    for i in range(len(data_list)):
        data = data_list[i][:-2048] if i == 1 else data_list[i]
        color = data[:,0] / cmax
        ax = fig.add_subplot(1, len(data_list), i + 1, projection='3d')
        ax.view_init(30, -120)
        ax.scatter(data[:, 0], data[:, 1], data[:, 2], zdir=zdir, c=color, vmin=-1, vmax=1,
                   cmap=cmap[0], s=4, linewidth=0.05, edgecolors='black')
        ax.set_title(titles[i])
        ax.set_axis_off()
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.2, hspace=0)
    if not os.path.exists(path):
        os.makedirs(path)
    pic_path = path + '.png'
    fig.savefig(pic_path)
    np.save(os.path.join(path, 'input.npy'), data_list[0].numpy())
    np.save(os.path.join(path, 'pred.npy'),  data_list[1].numpy())
    plt.close(fig)

def random_dropping(pc, e):
    up_num = max(64, 768 // (e // 50 + 1))
    random_num = torch.randint(1, up_num, (1, 1), device=pc.device)[0, 0]
    pc = fps(pc, int(random_num.item()))
    padding = torch.zeros(pc.size(0), 2048 - pc.size(1), 3, device=pc.device)
    pc = torch.cat([pc, padding], dim=1)
    return pc

def random_scale(partial, gt, scale_range=[0.8, 1.2]):
    device = partial.device
    scale = torch.rand(1, device=device) * (scale_range[1] - scale_range[0]) + scale_range[0]
    return partial * scale, gt * scale

from torch.optim.lr_scheduler import _LRScheduler
from torch.optim.lr_scheduler import ReduceLROnPlateau

class GradualWarmupScheduler(_LRScheduler):
    """ Gradually warm-up(increasing) learning rate in optimizer. """
    def __init__(self, optimizer, multiplier, total_epoch, after_scheduler=None):
        self.multiplier = multiplier
        if self.multiplier < 1.:
            raise ValueError('multiplier should be >= 1.')
        self.total_epoch = total_epoch
        self.after_scheduler = after_scheduler
        self.finished = False
        super(GradualWarmupScheduler, self).__init__(optimizer)

    def get_lr(self):
        if self.last_epoch > self.total_epoch:
            if self.after_scheduler:
                if not self.finished:
                    self.after_scheduler.base_lrs = [base_lr * self.multiplier for base_lr in self.base_lrs]
                    self.finished = True
                return self.after_scheduler.get_last_lr()
            return [base_lr * self.multiplier for base_lr in self.base_lrs]

        if self.multiplier == 1.0:
            return [base_lr * (float(self.last_epoch) / self.total_epoch) for base_lr in self.base_lrs]
        else:
            return [base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for base_lr in self.base_lrs]

    def step_ReduceLROnPlateau(self, metrics, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch if epoch != 0 else 1
        if self.last_epoch <= self.total_epoch:
            warmup_lr = [base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for base_lr in self.base_lrs]
            for param_group, lr in zip(self.optimizer.param_groups, warmup_lr):
                param_group['lr'] = lr
        else:
            if epoch is None:
                self.after_scheduler.step(metrics, None)
            else:
                self.after_scheduler.step(metrics, epoch - self.total_epoch)

    def step(self, epoch=None, metrics=None):
        if type(self.after_scheduler) != ReduceLROnPlateau:
            if self.finished and self.after_scheduler:
                if epoch is None:
                    self.after_scheduler.step(None)
                else:
                    self.after_scheduler.step(epoch - self.total_epoch)
                self._last_lr = self.after_scheduler.get_last_lr()
            else:
                return super(GradualWarmupScheduler, self).step(epoch)
        else:
            self.step_ReduceLROnPlateau(metrics, epoch)
