# -*- coding: utf-8 -*-
"""
Created on Tue Feb  3 19:52:06 2026

@author: 29404
"""

import torch
import math
import sys
import numpy as np
from tqdm import tqdm
from typing import Tuple

from .datautils import rescale_features

from torch.optim.lr_scheduler import _LRScheduler

class WarmupCosLR(_LRScheduler):
    def __init__(self, optimizer, warmup_epoch, total_epoch, eta_min=1e-5, last_epoch=-1):
        self.warmup_epoch = warmup_epoch
        self.total_epoch = total_epoch
        self.eta_min = eta_min
        super(WarmupCosLR, self).__init__(optimizer, last_epoch)
        
    def get_lr(self):
        if self.last_epoch < self.warmup_epoch:
            # Linear warmup
            return [base_lr * (self.last_epoch + 1) / self.warmup_epoch for base_lr in self.base_lrs]
        else:
            # Cosine annealing from epoch=warm_up_epochs to total_epochs
            progress = (self.last_epoch - self.warmup_epoch) / (self.total_epoch - self.warmup_epoch)
            return [self.eta_min + (base_lr - self.eta_min)*(1 + math.cos(math.pi * progress)) / 2 for base_lr in self.base_lrs]

def train_epoch(model, optimizer, loss_func, loader, cfg, epoch, use_mse, DEVICE):
    """Train model for a single epoch.

    Parameters
    ----------
    model : nn.Module
        The PyTorch model to train
    optimizer : torch.optim.Optimizer
        Optimizer used for weight updating
    loss_func : nn.Module
        The loss function, implemented as a PyTorch Module
    loader : DataLoader
        PyTorch DataLoader containing the training data in batches.
    cfg : Dict
        Dictionary containing the run config
    epoch : int
        Current Number of epoch
    use_mse : bool
        If True, loss_func is nn.MSELoss(), else NSELoss() which expects addtional std of discharge
        vector

    """
    model.train()

    # process bar handle
    pbar = tqdm(loader, file=sys.stdout)
    pbar.set_description(f'# Epoch {epoch}')
    
    total_loss = 0.0
    num_batches = 0

    # Iterate in batches over training set
    for data in pbar:
        # delete old gradients
        optimizer.zero_grad()
        
        # forward pass through LSTM
        if len(data) == 3:
            x, y, q_stds = data
            x, y, q_stds = x.to(DEVICE), y.to(DEVICE), q_stds.to(DEVICE)
            
            if cfg["model_name"] == 'mclstm':
                xm = x[..., 0:1]
                xa = x[..., 1:]
                # get model predictions
                m_out, c, _ = model(xm, xa)  # [batch size, seq length, hidden size]
                output = m_out[:, :, 1:].sum(dim=-1, keepdim=True)  # trash cell excluded [batch size, seq length, 1]
                predictions = output[:, -1, :]
                
            elif cfg["model_name"] == 'mcrlstm':
                xm = x[..., 0:1]
                xa = x[..., 1:]
                # get model predictions
                m_out, c, o, mr, o_prime, mr_flow, o_flow = model(xm, xa)  # [batch size, seq length, hidden size]
                output = m_out[:, :, 1:].sum(dim=-1, keepdim=True)  # trash cell excluded [batch size, seq length, 1]
                predictions = output[:, -1, :]
                
            elif cfg["model_name"] in ['lstm', 'lstm2']:
                predictions = model(x)[0]
            
            elif cfg["model_name"] in ['dlstm', 'dlstm2', 'bilstm', \
                                       'moe_trans', 'transformers', 'transformer']:
                predictions = model(x)
        
        elif len(data) == 4:
            x_d, x_s, y, q_stds = data
            x_d, x_s, y = x_d.to(DEVICE), x_s.to(DEVICE), y.to(DEVICE)
            
            if cfg["model_name"] in ['moe_lstm', 'moe_lstm2', \
                                     'moe_dlstm', 'moe_dlstm2']:
                predictions = model(x_d, x_s)
            

        # MSELoss
        if use_mse:
            loss = loss_func(predictions, y)
        # NSELoss needs std of each basin for each sample
        else:
            q_stds = q_stds.to(DEVICE)
            loss = loss_func(predictions, y, q_stds)
        if cfg["model_name"] in ['moe_lstm', 'moe_lstm2', \
                                 'moe_dlstm', 'moe_dlstm2', 'moe_trans']:
            aux_loss = model.get_auxiliary_loss()
            loss = loss + cfg['aux_loss_weight'] * aux_loss

        # calculate gradients
        loss.backward()

        if cfg["clip_norm"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_value"])

        # perform parameter update
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix_str(f"Loss: {loss.item():5f}")
    
    avg_loss = total_loss / num_batches
    
    return avg_loss


def evaluate_basin(model_name, model, loader, DEVICE, return_routing_info=False):
    """Evaluate model on a single basin

    Parameters
    ----------
    model_name : str
        Name of the model
    model : nn.Module
        The PyTorch model to train
    loader : DataLoader
        PyTorch DataLoader containing the basin data in batches.
    DEVICE : torch.device
        Device to run evaluation on
    return_routing_info : bool
        Whether to return expert routing information (for MOE models)

    Returns
    -------
    preds : np.ndarray
        Array containing the (rescaled) network prediction for the entire data period
    obs : np.ndarray
        Array containing the observed discharge for the entire data period
    trash_cell : np.ndarray (optional)
        Trash cell values for MCLSTM models
    cell_state : np.ndarray (optional)
        Cell state values for MCLSTM models
    MR_flow : np.ndarray (optional)
        MR flow values for MCRLSTM models
    out_flow : np.ndarray (optional)
        Out flow values for MCRLSTM models
    routing_info : list (optional)
        List of routing information dictionaries for each batch (only if return_routing_info=True for MOE models)
    """
    model.eval()

    preds, obs = None, None
    trash_cell, cell_state, MR_flow, out_flow = None, None, None, None
    routing_info_list = []  # 用于收集专家路由信息

    with torch.no_grad():
        for data in loader:
            if len(data) == 2:
                x, y = data
                x, y = x.to(DEVICE), y.to(DEVICE)
                # lstm
                if model_name in ['lstm', 'lstm2']:
                    p = model(x)[0]
                # mclstm
                elif model_name == 'mclstm':
                    xm = x[..., 0:1]
                    xa = x[..., 1:]
                    m_out, c, o = model(xm, xa)
                    output = m_out[:, :, 1:].sum(dim=-1, keepdim=True)  # trash cell excluded [batch size, seq length, 1]
                    p = output[:, -1, :]
                    tc = m_out[:, -1, 0]  # [batch size, 1, last hidden node]
                    cs = c[:, -1, :].sum(dim=-1, keepdim=True)
                    if trash_cell is None:
                        trash_cell = tc.detach().cpu()
                        cell_state = cs.detach().cpu()
                    else:
                        trash_cell = torch.cat((trash_cell, tc.detach().cpu()), 0)
                        cell_state = torch.cat((cell_state, cs.detach().cpu()), 0)
                # mcrlstm
                elif model_name == 'mcrlstm':
                    xm = x[..., 0:1]
                    xa = x[..., 1:]
                    m_out, c, o, mr, o_prime, mr_flow, o_flow = model(xm, xa)
                    output = m_out[:, :, 1:].sum(dim=-1, keepdim=True)  # trash cell excluded [batch size, seq length, 1]
                    p = output[:, -1, :]
                    tc = m_out[:, -1, 0]  # [batch size, 1, last hidden node]
                    cs = c[:, -1, :].sum(dim=-1, keepdim=True)
                    mrf = mr_flow[:, -1, :].sum(dim=-1, keepdim=True)
                    outf = o_flow[:, -1, :].sum(dim=-1, keepdim=True)
                    if MR_flow is None:
                        trash_cell = tc.detach().cpu()
                        cell_state = cs.detach().cpu()
                        MR_flow = mrf.detach().cpu()
                        out_flow = outf.detach().cpu()
                    else:
                        trash_cell = torch.cat((trash_cell, tc.detach().cpu()), 0)
                        cell_state = torch.cat((cell_state, cs.detach().cpu()), 0)
                        MR_flow = torch.cat((MR_flow, mrf.detach().cpu()), 0)
                        out_flow = torch.cat((out_flow, outf.detach().cpu()), 0)
                # transformer
                elif model_name in ['dlstm', 'dlstm2', 'bilstm',
                                    'moe_trans', 'transformers', 'transformer']:
                    p = model(x)
                
            elif len(data) == 3:
                x_d, x_s, y = data
                x_d, x_s, y = x_d.to(DEVICE), x_s.to(DEVICE), y.to(DEVICE)
                
                if model_name in ['moe_lstm', 'moe_lstm2']:
                    p = model(x_d, x_s)
                
                if model_name in ['moe_dlstm', 'moe_dlstm2']:
                    # 对于 MOE 模型，传递 save_routing_info 参数
                    if return_routing_info:
                        p = model(x_d, x_s, save_routing_info=True)
                        # 收集路由信息
                        if hasattr(model, 'moe') and hasattr(model.moe, 'routing_info') and model.moe.routing_info is not None:
                            routing_info_list.append({
                                'top_k_indices': model.moe.routing_info['top_k_indices'].copy(),
                                'top_k_gates': model.moe.routing_info['top_k_gates'].copy(),
                                'batch_size': model.moe.routing_info['batch_size'],
                                'seq_len': model.moe.routing_info['seq_len']
                            })
                    else:
                        p = model(x_d, x_s, save_routing_info=False)
            
            if preds is None:
                preds = p.detach().cpu()
                obs = y.detach().cpu()
            else:
                preds = torch.cat((preds, p.detach().cpu()), 0)
                obs = torch.cat((obs, y.detach().cpu()), 0)
        
        # 数据后处理
        if model_name in ['moe_lstm', 'moe_dlstm',
                          'dlstm', 'bilstm', 'lstm', 'transformer']:
            preds = rescale_features(preds.numpy(), variable='output')
        else:
            preds = preds.numpy()
        obs = obs.numpy()
        # set discharges < 0 to zero
        preds[preds < 0] = 0
        
        # 根据模型类型返回不同的值
        if model_name == 'mclstm':
            trash_cell = trash_cell.numpy()
            cell_state = cell_state.numpy()
            return preds, obs, trash_cell, cell_state
        
        if model_name == 'mcrlstm':
            trash_cell = trash_cell.numpy()
            cell_state = cell_state.numpy()
            MR_flow = MR_flow.numpy()
            out_flow = out_flow.numpy()
            return preds, obs, trash_cell, cell_state, MR_flow, out_flow
        
        # 对于 MOE 模型，如果需要返回路由信息
        if return_routing_info and len(routing_info_list) > 0:
            return preds, obs, routing_info_list
        
        # 默认返回
        return preds, obs


def val_epoch(model, loss_func, loader, cfg, epoch, use_mse, DEVICE):
    model.eval()
    
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for data in loader:
            if len(data) == 3:
                x, y, q_stds = data
                x, y, q_stds = x.to(DEVICE), y.to(DEVICE), q_stds.to(DEVICE)
                
                if cfg["model_name"] == 'mclstm':
                    xm = x[..., 0:1]
                    xa = x[..., 1:]
                    # get model predictions
                    m_out, c, _ = model(xm, xa)  # [batch size, seq length, hidden size]
                    output = m_out[:, :, 1:].sum(dim=-1, keepdim=True)  # trash cell excluded [batch size, seq length, 1]
                    predictions = output[:, -1, :]
                    
                elif cfg["model_name"] == 'mcrlstm':
                    xm = x[..., 0:1]
                    xa = x[..., 1:]
                    # get model predictions
                    m_out, c, o, mr, o_prime, mr_flow, o_flow = model(xm, xa)  # [batch size, seq length, hidden size]
                    output = m_out[:, :, 1:].sum(dim=-1, keepdim=True)  # trash cell excluded [batch size, seq length, 1]
                    predictions = output[:, -1, :]
                    
                elif cfg["model_name"] in ['lstm', 'lstm2']:
                    predictions = model(x)[0]
                
                elif cfg["model_name"] in ['dlstm', 'dlstm2', 'bilstm', \
                                           'moe_trans', 'transformers', 'transformer']:
                    predictions = model(x)
            
            elif len(data) == 4:
                x_d, x_s, y, q_stds = data
                x_d, x_s, y = x_d.to(DEVICE), x_s.to(DEVICE), y.to(DEVICE)
                
                if cfg["model_name"] in ['moe_lstm', 'moe_lstm2',\
                                         'moe_dlstm', 'moe_dlstm2']:
                    predictions = model(x_d, x_s)
            
            # MSELoss
            if use_mse:
                loss = loss_func(predictions, y)

            # NSELoss needs std of each basin for each sample
            else:
                q_stds = q_stds.to(DEVICE)
                loss = loss_func(predictions, y, q_stds)
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    
    return avg_loss