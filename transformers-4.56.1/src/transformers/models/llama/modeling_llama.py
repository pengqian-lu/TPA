# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Callable, Optional, Union

import torch
from torch import nn

from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...generation import GenerationMixin
from ...integrations import use_kernel_forward_from_hub
from ...masking_utils import create_causal_mask
from ...modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import check_model_inputs
from .configuration_llama import LlamaConfig
from typing import Dict, List, Optional, Tuple


logger = logging.get_logger(__name__)


@use_kernel_forward_from_hub("RMSNorm")
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class LlamaRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: LlamaConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_bk(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    # ...
    
    # ==================== 全面体检代码 ====================
    print("--- Verifying RoPE Inputs ---")
    print(f"q shape: {q.shape}, dtype: {q.dtype}")
    print(f"q max: {q.max().item()}, min: {q.min().item()}, mean: {q.mean().item()}")
    print(f"q has_inf: {torch.isinf(q).any().item()}, has_nan: {torch.isnan(q).any().item()}")
    
    print(f"\ncos shape: {cos.shape}, dtype: {cos.dtype}")
    print(f"cos max: {cos.max().item()}, min: {cos.min().item()}, mean: {cos.mean().item()}")
    print(f"cos has_inf: {torch.isinf(cos).any().item()}, has_nan: {torch.isnan(cos).any().item()}")

    print(f"\nsin shape: {sin.shape}, dtype: {sin.dtype}")
    print(f"sin max: {sin.max().item()}, min: {sin.min().item()}, mean: {sin.mean().item()}")
    print(f"sin has_inf: {torch.isinf(sin).any().item()}, has_nan: {torch.isnan(sin).any().item()}")
    print("---------------------------------")
    # ========================================================

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    
    # 在这里，我们可以单独检查每一项
    term1 = q * cos
    term2 = rotate_half(q) * sin
    print(f"Term1 (q*cos) max: {term1.max().item()}")
    print(f"Term2 (rotate*sin) max: {term2.max().item()}")

    q_embed = term1 + term2
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    # @profile
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # ▼▼▼ 归因代码: 接收一个标志位 ▼▼▼
        run_attribution: bool = False,
        # ▲▲▲ 归因代码
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]: # 修改了返回类型签名
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        # ▼▼▼ 归因代码: 根据标志位，选择性地返回额外信息 ▼▼▼
        if not run_attribution:
            return attn_output, None, None, None # 保持与原始API的兼容性

        return attn_output, attn_weights, value_states, key_states
        # ▲▲▲ 归因代码

import torch.nn.functional as F
from collections import defaultdict

class LlamaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)

        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    # @profile
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        # ▼▼▼ 归因代码: 接收从顶层传来的所有归因工具和参数 ▼▼▼
        run_attribution: bool = False,
        prob_calculator: Optional[Callable] = None,
        w_chosen: Optional[torch.Tensor] = None,
        query_idx: Optional[list[int]] = None,
        rag_idx: Optional[list[int]] = None,
        prompt_len: Optional[int] = None,
        # ▲▲▲ 归因代码
        **kwargs: Unpack[TransformersKwargs],
    # ▼▼▼ 优化点: 修改返回类型签名，现在返回的是Tensor字典 ▼▼▼
    ) -> tuple[torch.Tensor, Optional[dict[str, torch.Tensor]]]:
    # ▲▲▲ 优化点 ▲▲▲
        # ▼▼▼ 归因代码: 如果不执行归因，则行为和原来完全一样 ▼▼▼
        if not run_attribution:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, _, _, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                run_attribution=False, # 明确传递
                **kwargs,
            )
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
            return hidden_states, None
        # ▲▲▲ 归因代码

        # ▼▼▼ 归因代码: 执行完整的归因计算流程 ▼▼▼
        # ▼▼▼ 优化点: 初始化为普通字典 ▼▼▼
        layer_attribution = {}
        # ▲▲▲ 优化点 ▲▲▲
        
        # 1. 计算各关键节点的概率
        hs_in = hidden_states
        p_input = prob_calculator(hs_in)

        # 2. Self Attention块
        residual = hidden_states
        hidden_states_normed = self.input_layernorm(hidden_states)
        attn_output, attn_weights, value_states, _ = self.self_attn(
            hidden_states=hidden_states_normed,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            run_attribution=True, # 明确传递
            **kwargs,
        )
        hs_attn_out = residual + attn_output
        p_attn_out = prob_calculator(hs_attn_out)

        # 3. MLP块 (前馈网络)
        residual = hs_attn_out
        hidden_states_post_attn_normed = self.post_attention_layernorm(hs_attn_out)
        mlp_output = self.mlp(hidden_states_post_attn_normed)
        hs_ffn_out = residual + mlp_output
        p_ffn_out = prob_calculator(hs_ffn_out)

        # 4. 计算Attention和FFN对概率的总贡献
        delta_attn = p_attn_out - p_input
        delta_ffn = p_ffn_out - p_attn_out
        # ▼▼▼ 优化点: ffn_contrib现在是一个float，但为了统一，我们也将其转为Tensor ▼▼▼
        layer_attribution['ffn_contrib'] = torch.tensor(delta_ffn, device=hidden_states.device)
        # ▲▲▲ 优化点 ▲▲▲
        
        # 5. --- 精细化分解Attention贡献 ---
        # 确保所有张量在同一设备上
        compute_device = hidden_states.device
        
        # a) 准备分解所需的组件
        # 注意：在KV Cache模式下，query序列长度为1，所以我们只关心最后一个token的注意力
        alphas = attn_weights[:, :, -1, :].squeeze(2) # Shape: [batch, num_heads, history_len]
        
        # 对于GQA/MQA, value_states的头数可能较少，需要重复以匹配query的头数
        v = repeat_kv(value_states, self.self_attn.num_key_value_groups) # Shape: [batch, num_heads, history_len, head_dim]

        # o_proj的权重矩阵 W_o, 并塑造成每个头对应的部分
        W_o = self.self_attn.o_proj.weight.to(compute_device)
        num_heads = self.self_attn.config.num_attention_heads
        head_dim = self.self_attn.head_dim
        # W_o.T.view(...) 是将输出投影分解到每个头的正确方法
        split_Wo = W_o.T.view(num_heads, head_dim, self.hidden_size).to(compute_device)

        # b) 计算每个头对Logit的直接贡献 (步骤 4.1)
        # 假设 batch_size=1
        alphas_b1 = alphas[0] # [num_heads, history_len]
        v_b1 = v[0] # [num_heads, history_len, head_dim]
        
        # 上下文向量 o_h = sum(alpha * v)
        o_j = torch.einsum("hs,hsd->hd", alphas_b1, v_b1) # Shape: [num_heads, head_dim]
        
        # logit贡献 δL_h = w_chosen^T * W_o_h * o_h
        # w_chosen: [hidden_size], split_Wo: [num_heads, hidden_size, head_dim], o_j: [num_heads, head_dim]
        # split_Wo real shape: [num_heads, head_dim, hidden_size]
        delta_L_j = torch.einsum("hk,hkd,d->h", o_j, split_Wo, w_chosen.to(compute_device))

        # c) 将Logit贡献转化为概率贡献比例 (步骤 4.2)
        head_prop = F.softmax(delta_L_j, dim=-1)
        # head_delta_p现在是一个Tensor
        head_delta_p = torch.tensor(delta_attn, device=compute_device) * head_prop
        
        # d) 将每个头的概率贡献追溯到输入源 (步骤 4.3)
        full_seq_len = alphas_b1.shape[1]
        self_idx = full_seq_len - 1
        past_idx = list(range(prompt_len, self_idx))

        # assert max(query_idx) <= alphas_b1.shape[1], "query_idx is larger than sequence length"
        # assert max(rag_idx) <= alphas_b1.shape[1], "rag_idx is larger than sequence length"
        # assert max(past_idx) <= alphas_b1.shape[1], "past_idx is larger than sequence length"
        
        query_weights = alphas_b1[:, query_idx].sum(dim=1) if query_idx else torch.zeros_like(head_delta_p)
        rag_weights = alphas_b1[:, rag_idx].sum(dim=1) if rag_idx else torch.zeros_like(head_delta_p)
        past_weights = alphas_b1[:, past_idx].sum(dim=1) if past_idx else torch.zeros_like(head_delta_p)
        self_weights = alphas_b1[:, self_idx]

        total_weights = query_weights + rag_weights + past_weights + self_weights + 1e-9
        
        # ▼▼▼ 优化点: 移除所有 .item() 调用，直接存储和返回Tensor ▼▼▼
        query_c = (head_delta_p * query_weights / total_weights).sum()
        rag_c = (head_delta_p * rag_weights / total_weights).sum()
        past_c = (head_delta_p * past_weights / total_weights).sum()
        self_c = (head_delta_p * self_weights / total_weights).sum()

        layer_attribution['query_contrib'] = query_c
        layer_attribution['rag_contrib'] = rag_c
        layer_attribution['past_contrib'] = past_c
        layer_attribution['self_contrib'] = self_c
        
        # 返回最终的隐状态和这一层的归因字典
        return hs_ffn_out, layer_attribution
        # ▲▲▲ 归因代码

@auto_docstring
class LlamaPreTrainedModel(PreTrainedModel):
    config: LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": LlamaDecoderLayer,
        "attentions": LlamaAttention,
    }


@auto_docstring
class LlamaModel(LlamaPreTrainedModel):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @check_model_inputs
    # @profile
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        # ▼▼▼ 归因代码: 接收归因参数 ▼▼▼
        run_attribution: bool = False,
        prob_calculator: Optional[Callable] = None,
        w_chosen: Optional[torch.Tensor] = None,
        query_idx: Optional[List[int]] = None,
        rag_idx: Optional[List[int]] = None,
        prompt_len: Optional[int] = None,
        # ▲▲▲ 归因代码
        **kwargs: Unpack[TransformersKwargs],
    # ▼▼▼ 归因代码: 修改返回类型 ▼▼▼
    ) -> Union[BaseModelOutputWithPast, Tuple]:
    # ▲▲▲ 归因代码
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position: torch.Tensor = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # ▼▼▼ 优化点: 修改累加器的初始化方式，使其能够累加Tensor ▼▼▼
        total_attribution = (
            defaultdict(lambda: torch.tensor(0.0, device=hidden_states.device))
            if run_attribution
            else None
        )
        # ▲▲▲ 优化点 ▲▲▲
        
        all_hidden_states_in = [] 
        if run_attribution:
            all_hidden_states_in.append(hidden_states)

        for decoder_layer in self.layers:
            layer_output = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                run_attribution=run_attribution, # 传递下去
                prob_calculator=prob_calculator,
                w_chosen=w_chosen,
                query_idx=query_idx,
                rag_idx=rag_idx,
                prompt_len=prompt_len,
                **kwargs,
            )
            hidden_states, layer_attribution = layer_output

            if run_attribution and layer_attribution:
                for key, value in layer_attribution.items():
                    total_attribution[key] += value.to(self.device)
        
        hs_before_final_norm = hidden_states
        hidden_states = self.norm(hidden_states)
        if not run_attribution:
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=past_key_values,
            )
        else:
            # 如果执行归因，返回一个元组，包含所有需要的信息
            return (
                hidden_states,
                hs_before_final_norm,
                past_key_values,
                total_attribution, # 这里返回的是Tensor字典
                all_hidden_states_in[0]
            )
        # ▲▲▲ 归因代码

@auto_docstring
class LlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    # @profile
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        # ▼▼▼ 归因代码: 添加归因分析的入口参数 ▼▼▼
        run_attribution: bool = False,
        target_token_id: Optional[torch.LongTensor] = None,
        query_idx: Optional[List[int]] = None,
        rag_idx: Optional[List[int]] = None,
        prompt_len: Optional[int] = None,
        # ▲▲▲ 归因代码
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[CausalLMOutputWithPast, Dict]: # 修改返回类型
        
        # ▼▼▼ 归因代码: 归因模式的完整逻辑 ▼▼▼
        if run_attribution:
            # 检查必要参数
            assert target_token_id is not None, "target_token_id must be provided for attribution"
            assert query_idx is not None, "query_idx must be provided for attribution"
            assert rag_idx is not None, "rag_idx must be provided for attribution"
            assert prompt_len is not None, "prompt_len must be provided for attribution"

            compute_device = self.device
            chosen_token_id_int = target_token_id.item() 
            
            # 1. 准备归因计算工具
            unembed_matrix = self.lm_head.weight
            w_chosen = unembed_matrix[chosen_token_id_int]

            def prob_calculator_no_ln(h_state: torch.Tensor) -> float:
                """一个闭包函数，用于计算给定隐状态下目标token的概率"""
                # 只关心序列的最后一个token
                h_last_token = h_state[:, -1, :].to(compute_device)
                logits = self.lm_head(h_last_token)
                probs = F.softmax(logits, dim=-1)
                # 复用已经转换好的int
                return probs[0, chosen_token_id_int].item()
            # ▲▲▲ 优化点 ▲▲▲
            
            # 2. 调用LlamaModel
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                # 传递归因参数
                run_attribution=True,
                prob_calculator=prob_calculator_no_ln,
                w_chosen=w_chosen,
                query_idx=query_idx,
                rag_idx=rag_idx,
                prompt_len=prompt_len,
                **kwargs,
            )
            
            # 3. 解析LlamaModel的返回结果
            (
                final_hidden_states,
                hs_before_final_norm,
                past_key_values_out,
                total_attribution, # 接收到的是Tensor字典
                initial_hidden_state,
            ) = outputs

            # 4. 计算初始概率和最终LN层的贡献
            initial_prob = prob_calculator_no_ln(initial_hidden_state)
            
            # 最终概率
            final_logits = self.lm_head(final_hidden_states[:, -1, :])
            # ▼▼▼ 优化点: 复用已经转换好的int ▼▼▼
            final_prob = F.softmax(final_logits, dim=-1)[0, chosen_token_id_int].item()
            # ▲▲▲ 优化点 ▲▲▲
            
            # LN层贡献
            prob_before_ln = prob_calculator_no_ln(hs_before_final_norm)
            ln_contrib = final_prob - prob_before_ln

            # ▼▼▼ 优化点: 在这里，在所有计算结束后，才统一将Tensor转换为float ▼▼▼
            # 1. 转换累加后的Tensor字典为float字典
            total_attribution_float = {k: v.item() for k, v in total_attribution.items()}
            
            # 2. 添加其他float类型的贡献值
            total_attribution_float['initial_prob'] = initial_prob
            total_attribution_float['ln_contrib'] = ln_contrib

            # 3. 基于float字典计算最终预测概率
            predicted_prob = sum(total_attribution_float.values())
            
            # 4. 准备最终返回的字典
            attribution_result = {
                'final_prob_direct': final_prob,
                'final_prob_predicted': predicted_prob,
                'error': abs(final_prob - predicted_prob),
                'contributions': total_attribution_float, # 使用转换后的字典
                'past_key_values': past_key_values_out,
            }
            # ▲▲▲ 优化点 ▲▲▲

            return attribution_result
        # ▲▲▲ 归因代码

        # --- 如果不执行归因，则运行原始代码 ---
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class LlamaForSequenceClassification(GenericForSequenceClassification, LlamaPreTrainedModel): ...


class LlamaForQuestionAnswering(GenericForQuestionAnswering, LlamaPreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


class LlamaForTokenClassification(GenericForTokenClassification, LlamaPreTrainedModel): ...


__all__ = [
    "LlamaForCausalLM",
    "LlamaModel",
    "LlamaPreTrainedModel",
    "LlamaForSequenceClassification",
    "LlamaForQuestionAnswering",
    "LlamaForTokenClassification",
]