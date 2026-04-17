# coding=utf-8
# Copyright 2023 Mistral AI and The HuggingFace Inc. team. All rights reserved.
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
""" PyTorch Mistral model."""
from typing import Callable, Optional, Union, List, Tuple, Dict
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn

from transformers.utils.generic import check_model_inputs

from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...generation import GenerationMixin
from ...integrations import use_kernel_forward_from_hub
from ...masking_utils import create_causal_mask, create_sliding_window_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.deprecation import deprecate_kwarg
from .configuration_mistral import MistralConfig


class MistralMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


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


class MistralAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: MistralConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # ▼▼▼ Modified for Attribution ▼▼▼
        run_attribution: bool = False,
        # ▲▲▲
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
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
            sliding_window=getattr(self.config, "sliding_window", None),  # main diff with Llama
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        
        # ▼▼▼ Attribution Logic: Return intermediates if requested ▼▼▼
        if not run_attribution:
            return attn_output, None, None, None
        
        return attn_output, attn_weights, value_states, key_states


@use_kernel_forward_from_hub("RMSNorm")
class MistralRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        MistralRMSNorm is equivalent to T5LayerNorm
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


class MistralDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: MistralConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = MistralAttention(config=config, layer_idx=layer_idx)
        self.mlp = MistralMLP(config)
        self.input_layernorm = MistralRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = MistralRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        # ▼▼▼ Attribution Arguments ▼▼▼
        run_attribution: bool = False,
        prob_calculator: Optional[Callable] = None,
        w_chosen: Optional[torch.Tensor] = None,
        query_idx: Optional[list[int]] = None,
        rag_idx: Optional[list[int]] = None,
        prompt_len: Optional[int] = None,
        # ▲▲▲
        **kwargs: Unpack[TransformersKwargs],
    ) -> Tuple[torch.Tensor, Optional[dict[str, torch.Tensor]]]:
        
        # ▼▼▼ Standard Forward Path (Non-Attribution) ▼▼▼
        if not run_attribution:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            # Self Attention: unpack 4 items (as we changed MistralAttention return signature)
            attn_out_tuple = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                run_attribution=False,
                **kwargs,
            )
            hidden_states = attn_out_tuple[0] # Take only output
            hidden_states = residual + hidden_states

            # Fully Connected
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
            return hidden_states, None

        # ▼▼▼ Attribution Forward Path ▼▼▼
        layer_attribution = {}
        
        # 1. Input Prob
        hs_in = hidden_states
        p_input = prob_calculator(hs_in)

        # 2. Self Attention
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
            run_attribution=True,
            **kwargs,
        )
        hs_attn_out = residual + attn_output
        p_attn_out = prob_calculator(hs_attn_out)

        # 3. MLP
        residual = hs_attn_out
        hidden_states_post_attn_normed = self.post_attention_layernorm(hs_attn_out)
        mlp_output = self.mlp(hidden_states_post_attn_normed)
        hs_ffn_out = residual + mlp_output
        p_ffn_out = prob_calculator(hs_ffn_out)

        # 4. Deltas (Contribution from Attn block and FFN block)
        delta_attn = p_attn_out - p_input
        delta_ffn = p_ffn_out - p_attn_out
        layer_attribution['ffn_contrib'] = torch.tensor(delta_ffn, device=hidden_states.device)

        # 5. Attention Head Decomposition
        compute_device = hidden_states.device
        
        # We focus on the last token's attention weights and contribution
        # Mistral weights shape: [batch, num_heads, q_len, kv_len] -> take q_len=-1
        # batch size is assumed to be 1 for analysis
        alphas = attn_weights[:, :, -1, :].squeeze(2) # [batch, num_heads, history_len]
        
        if run_attribution: # 只在归因模式打印
            seq_len_in_model = alphas.shape[-1]
            max_rag = max(rag_idx) if rag_idx else -1
            max_query = max(query_idx) if query_idx else -1
            
            # 如果发现异常，强制报错并在终端打印具体数值
            if rag_idx and max_rag >= seq_len_in_model:
                print(f"\n[CRITICAL ERROR DETECTED]")
                print(f"Model internal seq_len (alphas width): {seq_len_in_model}")
                print(f"Your Max RAG index: {max_rag}")
                print(f"Your Max Query index: {max_query}")
                print(f"Difference: {max_rag - seq_len_in_model}")
                print("Reason: You are trying to access an index that doesn't exist in the Attention Matrix.")
                        
        # Handle GQA/MQA by repeating values to match number of query heads
        v = repeat_kv(value_states, self.self_attn.num_key_value_groups)
        
        # Work with batch index 0
        v_b1 = v[0] # [num_heads, history_len, head_dim]
        alphas_b1 = alphas[0] # [num_heads, history_len]

        # Projection Matrix W_o
        W_o = self.self_attn.o_proj.weight.to(compute_device)
        num_heads = self.self_attn.config.num_attention_heads
        head_dim = self.self_attn.head_dim
        # Reshape W_o for per-head calculation: [hidden_size, hidden_size] -> [num_heads, head_dim, hidden_size]
        # Note: Linear layer weights are [out_features, in_features]
        split_Wo = W_o.T.view(num_heads, head_dim, self.hidden_size).to(compute_device)

        # Calculate Head Output: o_h = sum(alpha * v)
        o_j = torch.einsum("hs,hsd->hd", alphas_b1, v_b1) # [num_heads, head_dim]
        
        # Calculate Head Contribution to Logit: delta_L = o_h * W_o_h * w_chosen
        delta_L_j = torch.einsum("hk,hkd,d->h", o_j, split_Wo, w_chosen.to(compute_device))

        # Distribute Probability Delta based on Logit Contribution (Softmax approximation)
        head_prop = F.softmax(delta_L_j, dim=-1)
        head_delta_p = torch.tensor(delta_attn, device=compute_device) * head_prop
        
        # Source Attribution (Backtrace to inputs)
        full_seq_len = alphas_b1.shape[1]
        self_idx = full_seq_len - 1
        past_idx = list(range(prompt_len, self_idx))

        query_weights = alphas_b1[:, query_idx].sum(dim=1) if query_idx else torch.zeros_like(head_delta_p)
        rag_weights = alphas_b1[:, rag_idx].sum(dim=1) if rag_idx else torch.zeros_like(head_delta_p)
        past_weights = alphas_b1[:, past_idx].sum(dim=1) if past_idx else torch.zeros_like(head_delta_p)
        self_weights = alphas_b1[:, self_idx]

        total_weights = query_weights + rag_weights + past_weights + self_weights + 1e-9
        
        layer_attribution['query_contrib'] = (head_delta_p * query_weights / total_weights).sum()
        layer_attribution['rag_contrib'] = (head_delta_p * rag_weights / total_weights).sum()
        layer_attribution['past_contrib'] = (head_delta_p * past_weights / total_weights).sum()
        layer_attribution['self_contrib'] = (head_delta_p * self_weights / total_weights).sum()
        
        return hs_ffn_out, layer_attribution


@auto_docstring
class MistralPreTrainedModel(PreTrainedModel):
    config: MistralConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["MistralDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": MistralDecoderLayer,
        "attentions": MistralAttention,
    }


class MistralRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: MistralConfig, device=None):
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


@auto_docstring
class MistralModel(MistralPreTrainedModel):
    def __init__(self, config: MistralConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [MistralDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = MistralRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = MistralRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @check_model_inputs
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # ▼▼▼ Attribution Arguments ▼▼▼
        run_attribution: bool = False,
        prob_calculator: Optional[Callable] = None,
        w_chosen: Optional[torch.Tensor] = None,
        query_idx: Optional[List[int]] = None,
        rag_idx: Optional[List[int]] = None,
        prompt_len: Optional[int] = None,
        # ▲▲▲
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[BaseModelOutputWithPast, Tuple]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        mask_function = create_causal_mask if self.config.sliding_window is None else create_sliding_window_causal_mask
        causal_mask = mask_function(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # ▼▼▼ Attribution Accumulator Init ▼▼▼
        total_attribution = (
            defaultdict(lambda: torch.tensor(0.0, device=hidden_states.device))
            if run_attribution
            else None
        )
        all_hidden_states_in = [] 
        if run_attribution:
            all_hidden_states_in.append(hidden_states)
        # ▲▲▲

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            # ▼▼▼ Attribution Pass Down ▼▼▼
            layer_output = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                run_attribution=run_attribution,
                prob_calculator=prob_calculator,
                w_chosen=w_chosen,
                query_idx=query_idx,
                rag_idx=rag_idx,
                prompt_len=prompt_len,
                **kwargs,
            )
            # ▲▲▲
            hidden_states, layer_attribution = layer_output

            if run_attribution and layer_attribution:
                for key, value in layer_attribution.items():
                    total_attribution[key] += value.to(hidden_states.device)

        hs_before_final_norm = hidden_states
        hidden_states = self.norm(hidden_states)
        
        if not run_attribution:
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=past_key_values if use_cache else None,
            )
        else:
            return (
                hidden_states,
                hs_before_final_norm,
                past_key_values,
                total_attribution,
                all_hidden_states_in[0]
            )


@auto_docstring
class MistralForCausalLM(MistralPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = MistralModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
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
        # ▼▼▼ Attribution Arguments ▼▼▼
        run_attribution: bool = False,
        target_token_id: Optional[torch.LongTensor] = None,
        query_idx: Optional[List[int]] = None,
        rag_idx: Optional[List[int]] = None,
        prompt_len: Optional[int] = None,
        # ▲▲▲
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[CausalLMOutputWithPast, Dict]:
        
        # ▼▼▼ Attribution Logic Entrance ▼▼▼
        if run_attribution:
            assert target_token_id is not None, "target_token_id must be provided for attribution"
            assert query_idx is not None, "query_idx must be provided for attribution"
            assert rag_idx is not None, "rag_idx must be provided for attribution"
            assert prompt_len is not None, "prompt_len must be provided for attribution"
            
            compute_device = self.device
            chosen_token_id_int = target_token_id.item() 
            
            # 1. Prepare Tools
            unembed_matrix = self.lm_head.weight
            w_chosen = unembed_matrix[chosen_token_id_int]

            def prob_calculator_no_ln(h_state: torch.Tensor) -> float:
                # Calculate probability of target token from hidden state (skipping final LN for attribution logic usually, 
                # but here we use raw hidden state. MistralModel returns raw before LN as hs_before_final_norm)
                # Note: The prob_calculator passed to layers uses the hidden state *inside* the layers.
                h_last_token = h_state[:, -1, :].to(compute_device)
                logits = self.lm_head(h_last_token)
                probs = F.softmax(logits, dim=-1)
                return probs[0, chosen_token_id_int].item()
            
            # 2. Call Model
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                run_attribution=True,
                prob_calculator=prob_calculator_no_ln,
                w_chosen=w_chosen,
                query_idx=query_idx,
                rag_idx=rag_idx,
                prompt_len=prompt_len,
                **kwargs,
            )
            
            (
                final_hidden_states,
                hs_before_final_norm,
                past_key_values_out,
                total_attribution,
                initial_hidden_state,
            ) = outputs

            # 3. Calculate Results
            initial_prob = prob_calculator_no_ln(initial_hidden_state)
            
            final_logits = self.lm_head(final_hidden_states[:, -1, :])
            final_prob = F.softmax(final_logits, dim=-1)[0, chosen_token_id_int].item()
            
            # Contribution of Final Layer Norm
            prob_before_ln = prob_calculator_no_ln(hs_before_final_norm)
            ln_contrib = final_prob - prob_before_ln

            total_attribution_float = {k: v.item() for k, v in total_attribution.items()}
            total_attribution_float['initial_prob'] = initial_prob
            total_attribution_float['ln_contrib'] = ln_contrib

            predicted_prob = sum(total_attribution_float.values())

            return {
                'final_prob_direct': final_prob,
                'final_prob_predicted': predicted_prob,
                'error': abs(final_prob - predicted_prob),
                'contributions': total_attribution_float,
                'past_key_values': past_key_values_out,
            }
        # ▲▲▲

        # Standard Forward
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


class MistralForTokenClassification(GenericForTokenClassification, MistralPreTrainedModel):
    pass


class MistralForSequenceClassification(GenericForSequenceClassification, MistralPreTrainedModel):
    pass


class MistralForQuestionAnswering(GenericForQuestionAnswering, MistralPreTrainedModel): ...


__all__ = [
    "MistralForCausalLM",
    "MistralForQuestionAnswering",
    "MistralModel",
    "MistralPreTrainedModel",
    "MistralForSequenceClassification",
    "MistralForTokenClassification",
]