# -*- coding: utf-8 -*-
"""
Created on Thu Feb 12 15:30:31 2026

@author: 29404
"""

# -*- coding: utf-8 -*-
"""
优化版MOE模型 - 高效稀疏门控混合专家系统
改进包括：向量化计算、负载均衡优化、门控机制增强、内存效率提升
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OptimizedSparseMoELayer(nn.Module):
    """优化的稀疏门控混合专家层"""
    def __init__(self, 
                 num_experts: int, 
                 input_size: int, 
                 hidden_size: int, 
                 output_size: int, 
                 k: int = 4,
                 capacity_factor: float = 1.25,
                 drop_tokens: bool = True,
                 use_residual: bool = False,
                 residual_dropout: float = 0.1):
        super(OptimizedSparseMoELayer, self).__init__()
        self.num_experts = num_experts
        self.k = k
        self.input_size = input_size
        self.output_size = output_size
        self.capacity_factor = capacity_factor
        self.drop_tokens = drop_tokens
        self.use_residual = use_residual
        
        # 专家网络
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.GELU(),  # GELU激活函数，比ReLU更平滑
                nn.Dropout(0.1),  # 专家内部Dropout
                nn.Linear(hidden_size, output_size)
            ) for _ in range(num_experts)
        ])

        # 优化的门控网络
        self.gate = nn.Linear(input_size, num_experts, bias=False)
        
        # 噪声门控（用于探索）
        self.noise_gate = nn.Linear(input_size, num_experts, bias=False)
        
        # 专家容量计算
        self.capacity = max(int(capacity_factor * input_size // num_experts), 1)
        
        # 辅助损失权重
        self.w_importance = 0.01
        self.w_balance = 0.01
        self.importance_loss = 0
        self.balance_loss = 0
        
        # 残差连接
        if use_residual:
            self.residual_proj = nn.Linear(input_size, output_size)
            self.residual_dropout = nn.Dropout(residual_dropout)

    def forward(self, x: torch.Tensor, save_routing_info: bool = False) -> torch.Tensor:
        """
        优化的前向传播，支持向量化计算
        x: [batch_size, seq_len, input_size]
        """
        
        batch_size, seq_len = x.shape[0], x.shape[1]
        x_flat = x.view(-1, self.input_size)  # [B*T, D]
        flat_size = x_flat.size(0)

        # 计算门控分数
        gate_logits = self.gate(x_flat)  # [B*T, E]
        
        # 添加噪声进行探索
        noise_logits = self.noise_gate(x_flat)
        noise = torch.randn_like(noise_logits) * F.softplus(noise_logits)
        noisy_logits = gate_logits + noise
        
        # Top-K选择
        top_k_logits, top_k_indices = torch.topk(noisy_logits, self.k, dim=1)  # [B*T, k], [B*T, k]
        top_k_gates = F.softmax(top_k_logits, dim=1)  # [B*T, k]
        
        # 保存路由信息（用于统计）
        if save_routing_info:
            self.routing_info = {
                'top_k_indices': top_k_indices.detach().cpu().numpy(),  # [B*T, k]
                'top_k_gates': top_k_gates.detach().cpu().numpy(),      # [B*T, k]
                'batch_size': batch_size,
                'seq_len': seq_len
            }
        else:
            self.routing_info = None

        # 重新计算原始门控分数用于负载均衡
        original_top_k_logits = torch.gather(gate_logits, 1, top_k_indices)
        
        # 计算专家使用情况
        expert_usage = torch.zeros(self.num_experts, device=x.device)
        for i in range(self.k):
            expert_idx = top_k_indices[:, i]
            expert_usage.scatter_add_(0, expert_idx, torch.ones_like(expert_idx, dtype=torch.float))

        # 向量化处理所有专家
        outputs = []
        for expert_idx in range(self.num_experts):
            # 获取分配给此专家的样本
            expert_mask = (top_k_indices == expert_idx).any(dim=1)  # [B*T]
            expert_samples = x_flat[expert_mask]  # [N_e, D]
            
            if expert_samples.size(0) > 0:
                # 计算此专家的门控权重
                expert_gates = torch.where(
                    top_k_indices[expert_mask] == expert_idx,
                    top_k_gates[expert_mask],
                    torch.zeros_like(top_k_gates[expert_mask])
                ).sum(dim=1, keepdim=True)  # [N_e, 1]
                
                # 通过专家网络
                expert_output = self.experts[expert_idx](expert_samples)  # [N_e, output_size]
                
                # 加权输出
                weighted_output = expert_output * expert_gates  # [N_e, output_size]
                
                # 创建全零张量并填充结果
                full_output = torch.zeros(flat_size, self.output_size, device=x.device)
                full_output[expert_mask] = weighted_output
                outputs.append(full_output)
            else:
                # 如果没有样本分配给此专家，创建零张量
                full_output = torch.zeros(flat_size, self.output_size, device=x.device)
                outputs.append(full_output)

        # 累加所有专家的输出
        output_flat = torch.stack(outputs, dim=0).sum(dim=0)  # [B*T, output_size]

        # 计算辅助损失
        self._compute_auxiliary_losses(original_top_k_logits, expert_usage)

        output = output_flat.view(batch_size, seq_len, self.output_size)
        
        # 残差连接（如果启用）
        if self.use_residual:
            residual = self.residual_proj(x)
            output = output + self.residual_dropout(residual)
        
        return output

    def _compute_auxiliary_losses(self, top_k_logits: torch.Tensor, expert_usage: torch.Tensor):
        """计算辅助损失"""
        # 重要性损失：鼓励专家均匀使用门控权重
        importance = top_k_logits.sum(dim=0)  # [num_experts]
        importance_mean = importance.mean()
        importance_variance = ((importance - importance_mean) ** 2).mean()
        self.importance_loss = self.w_importance * importance_variance

        # 平衡损失：鼓励专家均匀使用
        usage_mean = expert_usage.mean()
        usage_variance = ((expert_usage - usage_mean) ** 2).mean()
        self.balance_loss = self.w_balance * usage_variance


class EMOE_DLSTM(nn.Module):
    """增强版MOE-DLSTM模型"""
    def __init__(self,
                 static_feature_size: int = 27,
                 hist_weather_size: int = 5,
                 lstm_hidden: int = 64,
                 moe_hidden: int = 16,
                 num_experts: int = 6,  # 增加专家数量
                 k: int = 4,
                 dropout_rate: float = 0.3):
        super(EMOE_DLSTM, self).__init__()
        
        self.lstm_hidden = lstm_hidden
        self.dropout_rate = dropout_rate

        # 第一层LSTM：处理历史气象序列
        self.lstm1 = nn.LSTM(
            hist_weather_size, 
            lstm_hidden, 
            num_layers=2,  # 增加层数
            dropout=dropout_rate if dropout_rate > 0 else 0,
            batch_first=True
        )

        # 静态特征投影（带归一化）
        self.static_proj = nn.Sequential(
            nn.Linear(static_feature_size, lstm_hidden),
            nn.LayerNorm(lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        # 增强的MOE层
        moe_input_dim = 2 * lstm_hidden
        self.moe = OptimizedSparseMoELayer(
            num_experts=num_experts,
            input_size=moe_input_dim,
            hidden_size=moe_hidden,
            output_size=lstm_hidden,
            k=k,
            capacity_factor=1.25,
            drop_tokens=True,
            use_residual=True,
            residual_dropout=dropout_rate
        )

        # 第二层LSTM：处理MOE输出
        self.lstm2 = nn.LSTM(
            lstm_hidden, 
            lstm_hidden, 
            num_layers=2,
            dropout=dropout_rate if dropout_rate > 0 else 0,
            batch_first=True
        )

        # 位置感知输出层
        self.position_attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden, 
            num_heads=4, 
            dropout=dropout_rate,
            batch_first=True
        )
        
        # 最终输出层
        self.output_layer = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(lstm_hidden // 2, 1)
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化模型权重"""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

    def forward(self, x_hist: torch.Tensor, x_static: torch.Tensor, save_routing_info: bool = False) -> torch.Tensor:
        """
        x_hist: [batch_size, seq_len, hist_weather_size]
        x_static: [batch_size, static_feature_size]
        """
        batch_size, seq_len_actual, _ = x_hist.shape

        # 第一层LSTM
        lstm1_out, _ = self.lstm1(x_hist)  # [B, T, H]

        # 静态特征投影并扩展到时间维度
        x_static = x_static.squeeze(1)
        static_emb = self.static_proj(x_static)  # [B, H]
        static_emb_exp = static_emb.unsqueeze(1).expand(-1, seq_len_actual, -1)  # [B, T, H]

        # 拼接LSTM1输出与静态特征
        combined = torch.cat([lstm1_out, static_emb_exp], dim=-1)  # [B, T, 2H]

        # MOE层处理
        moe_out = self.moe(combined, save_routing_info=save_routing_info)  # [B, T, H]

        # 第二层LSTM
        lstm2_out, _ = self.lstm2(moe_out)  # [B, T, H]

        # # 位置注意力机制
        # attended_out, _ = self.position_attention(lstm2_out, lstm2_out, lstm2_out)  # [B, T, H]
        
        # # 残差连接
        # attended_out = attended_out + lstm2_out

        # # 取最后一个时间步用于预测
        # final_hidden = attended_out[:, -1, :]  # [B, H]
        final_hidden = lstm2_out[:, -1, :]  # [B, H]

        # 输出预测
        prediction = self.output_layer(final_hidden)  # [B, 1]

        return prediction

    def get_auxiliary_loss(self) -> torch.Tensor:
        """获取MOE的辅助损失（用于训练）"""
        return self.moe.importance_loss + self.moe.balance_loss


def create_optimized_model(**kwargs) -> EMOE_DLSTM:
    """创建优化后的MOE模型实例"""
    config = {
        'static_feature_size': 27,
        'hist_weather_size': 5,
        'lstm_hidden': 32,
        'moe_hidden': 16,
        'num_experts': 8,  # 增加专家数量
        'k': 4,
        'dropout_rate': 0.1
    }
    config.update(kwargs)
    
    return EMOE_DLSTM(**config)


# 测试代码
if __name__ == "__main__":
    # 创建模型实例
    model = create_optimized_model(
        static_feature_size=27,
        hist_weather_size=5,
        lstm_hidden=32,
        moe_hidden=16,
        num_experts=8,
        k=4
    )
    
    # 创建测试数据
    batch_size, seq_len = 4, 10
    x_hist = torch.randn(batch_size, seq_len, 5)  # 历史天气数据
    x_static = torch.randn(batch_size, 1, 27)     # 静态特征数据
    
    # 前向传播
    output = model(x_hist, x_static)
    aux_loss = model.get_auxiliary_loss()
    
    print(f"模型输出形状: {output.shape}")
    print(f"辅助损失值: {aux_loss.item():.6f}")
    print("模型创建成功！")
