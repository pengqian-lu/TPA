# ======================================================================================
# 注意：以下代码是基于 transformers 库中 Llama 模型的修改版。
# 请将这些类和函数替换掉您环境中对应的原始 Llama 代码。
# 核心修改集中在 LlamaAttention, LlamaDecoderLayer, LlamaModel, 和 LlamaForCausalLM 的 forward 方法中。
# ======================================================================================

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from transformers.models.llama.modeling_llama import (
    LlamaConfig,
    LlamaPreTrainedModel,
    LlamaRotaryEmbedding,
    LlamaRMSNorm,
    LlamaMLP,
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    Cache,
    DynamicCache,
    repeat_kv,
    apply_rotary_pos_emb,
    _prepare_4d_causal_attention_mask as create_causal_mask,
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils import (
    logging,
    replace_return_docstrings,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
)
from transformers.modeling_utils import PreTrainedModel
from typing import Optional, List, Tuple, Union, Callable
from transformers.utils.import_utils import (
    is_torch_compiler_available,
    is_torch_sdpa_available,
    is_flash_attn_2_available,
    is_torch_fx_available,
)
from transformers.integrations import is_deepspeed_zero3_enabled
from transformers.cache_utils import Cache, DynamicCache
from torch.utils.checkpoint import checkpoint
if is_torch_compiler_available():
    from torch import _dynamo
    _dynamo.config.suppress_errors = True
    
# 确保其他必要的导入也存在
# ... (可能需要从您的原始文件中复制其他导入)

# eager_attention_forward 函数保持不变，因为我们的修改在它之外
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

    # shape: 1, 32, token_len, token_len
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    if torch.isnan(attn_output).any():
        raise ValueError("NaN detected in attn_output")
    if torch.isnan(attn_weights).any():
        raise ValueError("NaN detected in attn_weights")

    return attn_output, attn_weights


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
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
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]: # 修改点 1: 返回签名
        """
        LlamaAttention 的前向传播函数 (归因修改版)。
        此版本作为“原材料供应商”，负责计算并返回后续归因所需的基础数据。
        """
        input_shape = hidden_states.shape[:-1]
        batch_size, seq_len, _ = hidden_states.shape
        
        hidden_shape = (*input_shape, -1, self.head_dim)

        # --- 步骤 1: 标准的 Q, K, V 投影和注意力计算 ---
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)
        
        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        # 假设 eager_attention_forward 返回未经 o_proj 混合的原始头输出和权重
        # attn_output_raw 形状: (B, H, S, K)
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


        # --- 步骤 2: 计算 Logit 空间的归因原材料 (仅在归因模式下) ---
        # 这是此函数的核心归因任务：计算每个头对 Logit 的贡献
        head_logit_contributions = None
        if 'unembedding_matrix' in kwargs:
            # attn_output_heads 形状: (B, S, H, D_h)
            # 我们需要形状 (B, H, S, D_h) 来进行 einsum
            attn_output_heads_einsum = attn_output.transpose(1, 2)
            
            # 预计算 W_O_i @ W_U.T，这是一个关键优化
            # W_O shape: (d, d), W_U shape: (V, d)
            # W_O_i shape: (d_h, d)
            # 我们需要计算 v_i^k @ W_O_i @ W_U.T
            # 这里我们计算每个头的 W_O_i @ W_U.T
            # o_proj.weight shape: (d, d)
            split_Wo = self.o_proj.weight.view(self.num_attention_heads, self.head_dim, self.hidden_size) # shape: (H, D_h, D)
            
            # v_proj.weight shape: (d_h, d)
            # v_states 形状: (B, num_kv_heads, S, D_h)
            # 我们需要 (B, H, S, D_h)
            expanded_value_states = repeat_kv(value_states, self.num_key_value_groups) # shape: (B, H, S, D_h)
            
            # 计算 v_i^k @ W_O_i @ W_U.T
            # v_proj_Wo_WU = torch.einsum('bhsj,hjd,dv->bhsv', expanded_value_states, split_Wo, kwargs['unembedding_matrix'].T)
            
            # 更高效的实现：先合并矩阵
            Wo_x_WU = torch.einsum('hjd,dv->hjc', split_Wo, kwargs['unembedding_matrix'].T) # shape: (H, D_h, V)
            
            # v_i^k @ (W_O_i @ W_U.T)
            head_logit_contributions = torch.einsum('bhsv,hjv->bhsj', expanded_value_states, Wo_x_WU) # shape: (B, H, S, V)
            
            # 检查是否有 NaN 值
            if torch.isnan(head_logit_contributions).any():
                raise ValueError("NaN detected in head_logit_contributions")

        # --- 步骤 3: 恢复标准的 Attention 输出流程 ---
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        # 修改点 2: 返回三个张量，将归因原材料传递给 LlamaDecoderLayer
        return attn_output, attn_weights, head_logit_contributions


class LlamaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, Optional[dict[str, torch.Tensor]]]:
        """
        LlamaDecoderLayer 的前向传播函数，集成了完整的五路归因分析。
        """
        # --- 归因模式检查 ---
        is_attribution_mode = 'unembedding_matrix' in kwargs
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        
        # --- 步骤 1: Attention 模块前的准备和概率计算 ---
        residual = hidden_states
        hidden_states_pre_attn = self.input_layernorm(hidden_states)
        
        # 计算 Attention 输入点的概率 (p_c(x_in))
        input_probs = None
        if is_attribution_mode:
            # 这里的 hidden_states 是 x_in
            logits_in = torch.matmul(hidden_states, kwargs['unembedding_matrix'].T)
            probs_in = torch.softmax(logits_in, dim=-1).squeeze(0) # shape: (S, V)
            # 使用 teacher forcing 的 labels (input_idx) 获取目标 token 的概率
            input_probs = probs_in[torch.arange(seq_len), kwargs['input_idx']] # shape: (S,)

        # --- 步骤 2: Self Attention 模块 ---
        attn_output, attn_weights, head_logit_contributions_raw = self.self_attn(
            hidden_states=hidden_states_pre_attn,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states_post_attn = residual + attn_output

        # --- 步骤 3: Attention 归因计算 ---
        att_contrib = None
        ffn_contrib = None
        query_contribs_full = None
        rag_contribs_full = None
        past_response_contribs_full = None
        self_contribs_full = None

        if is_attribution_mode:
            # --- 3a. 计算 Attention 输出点的概率和总贡献 ---
            # 这里的 hidden_states_post_attn 是 x_res1
            logits_att = torch.matmul(hidden_states_post_attn, kwargs['unembedding_matrix'].T)
            probs_att = torch.softmax(logits_att, dim=-1).squeeze(0) # shape: (S, V)
            att_probs = probs_att[torch.arange(seq_len), kwargs['input_idx']] # shape: (S,)
            att_contrib = att_probs - input_probs # Contrib_att

            # --- 3b. 预计算概率梯度 ---
            # 梯度是在起点 p_c(x_in) 处计算的
            grad_p_vs_logits = - (input_probs.unsqueeze(1) * probs_in) # shape: (S, V)
            # 对角线修正
            grad_p_vs_logits[torch.arange(seq_len), kwargs['input_idx']] = input_probs * (1 - input_probs)
            
            # --- 3c. 计算每个源头 token k 通过 head i 的贡献 ---
            # head_logit_contributions_raw shape: (B, H, S, V), S=源头, V=词汇表
            # 我们需要的是 (B, H, T, S, V), T=目标, S=源头
            # 这里我们只关心最后一个 token 的归因
            # attn_weights shape: (B, H, T, S)
            # 我们需要 (B, H, T, S, 1) 来广播
            # Contrib_{k->i} = grad @ (alpha * (v @ Wo @ Wu))
            weighted_logit_contribs = attn_weights.unsqueeze(-1) * head_logit_contributions_raw.unsqueeze(2) # (B,H,T,S,V)
            
            # 计算最终贡献
            contrib_k_to_i = torch.einsum('bhtsv,tv->bhts', weighted_logit_contribs, grad_p_vs_logits)
            
            # --- 3d. 聚合为四路归因 ---
            # 准备索引和掩码
            query_idx = kwargs['query_idx']
            rag_idx = kwargs.get('rag_idx', []) # rag_idx可能为空
            response_idx = kwargs['response_idx']
            
            # 创建掩码
            query_mask = torch.zeros(seq_len, device=device); query_mask[query_idx] = 1
            rag_mask = torch.zeros(seq_len, device=device); rag_mask[rag_idx] = 1
            
            # 聚合
            # contrib_k_to_i shape: (B, H, T, S)
            query_contribs_per_head = torch.einsum('bhts,s->bht', contrib_k_to_i, query_mask)
            rag_contribs_per_head = torch.einsum('bhts,s->bht', contrib_k_to_i, rag_mask)
            
            # self 和 past_response 的聚合稍微复杂
            self_contribs_per_head = torch.diagonal(contrib_k_to_i, offset=0, dim1=2, dim2=3).transpose(1,2) # (B, T, H)
            
            # 创建下三角矩阵 (causal mask)
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=device), diagonal=-1)
            past_response_mask = torch.zeros(seq_len, seq_len, device=device); past_response_mask[response_idx, :] = 1
            past_response_mask = past_response_mask * causal_mask
            
            past_response_contribs_per_head = torch.einsum('bhts,ts->bht', contrib_k_to_i, past_response_mask)
            
            # 对 head 维度求和，得到最终的四路归因
            # 形状都为 (B, T)
            query_contribs = query_contribs_per_head.sum(dim=1).squeeze(0)
            rag_contribs = rag_contribs_per_head.sum(dim=1).squeeze(0)
            self_contribs = self_contribs_per_head.sum(dim=2).squeeze(0)
            past_response_contribs = past_response_contribs_per_head.sum(dim=1).squeeze(0)

            # 将结果放入完整序列长度的零向量中
            query_contribs_full = torch.zeros(seq_len, device=device); query_contribs_full.scatter_(0, response_idx, query_contribs)
            rag_contribs_full = torch.zeros(seq_len, device=device); rag_contribs_full.scatter_(0, response_idx, rag_contribs)
            self_contribs_full = torch.zeros(seq_len, device=device); self_contribs_full.scatter_(0, response_idx, self_contribs)
            past_response_contribs_full = torch.zeros(seq_len, device=device); past_response_contribs_full.scatter_(0, response_idx, past_response_contribs)

        # --- 步骤 4: FFN 模块 ---
        residual = hidden_states_post_attn
        hidden_states_pre_ffn = self.post_attention_layernorm(hidden_states_post_attn)
        hidden_states_ffn_out = self.mlp(hidden_states_pre_ffn)
        hidden_states_final = residual + hidden_states_ffn_out

        # --- 步骤 5: FFN 归因计算 ---
        if is_attribution_mode:
            logits_ffn = torch.matmul(hidden_states_final, kwargs['unembedding_matrix'].T)
            probs_ffn = torch.softmax(logits_ffn, dim=-1).squeeze(0)
            ffn_probs = probs_ffn[torch.arange(seq_len), kwargs['input_idx']]
            ffn_contrib = ffn_probs - att_probs # Contrib_ffn

        # --- 步骤 6: 准备返回结果 ---
        layer_attributions = None
        if is_attribution_mode:
            layer_attributions = {
                'attn_query_contrib': query_contribs_full,
                'attn_rag_contrib': rag_contribs_full,
                'attn_past_response_contrib': past_response_contribs_full,
                'attn_self_contrib': self_contribs_full,
                'total_ffn_contrib': ffn_contrib,
            }

        return hidden_states_final, layer_attributions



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
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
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

        # =========================================================================
        # --- CUSTOMIZED MODIFICATION: 实现高效的归因累加 ---
        # =========================================================================

        # 检查是否需要进行归因分析。
        is_attribution_mode = 'response_idx' in kwargs

        # 1. 初始化用于累加所有层贡献的字典。
        final_attributions = None
        if is_attribution_mode:
            seq_len = hidden_states.shape[1]
            device = hidden_states.device
            final_attributions = {
                'attn_query_contrib': torch.zeros(seq_len, device=device),
                'attn_rag_contrib': torch.zeros(seq_len, device=device),
                'attn_past_response_contrib': torch.zeros(seq_len, device=device),
                'attn_self_contrib': torch.zeros(seq_len, device=device),
                'total_ffn_contrib': torch.zeros(seq_len, device=device),
            }

        # --- 模型主循环 ---
        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states, layer_attributions = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            # 3. 如果是归因模式，则进行原地累加
            if is_attribution_mode and layer_attributions is not None:
                for key in final_attributions.keys():
                    if key in layer_attributions:
                        final_attributions[key] += layer_attributions[key].to(final_attributions[key].device)

        # --- 循环后处理 ---
        hidden_states = self.norm(hidden_states)

        # 在 BaseModelOutputWithPast 中添加自定义输出
        # 注意：需要修改 BaseModelOutputWithPast 的定义或使用一个自定义的 dataclass
        # 为了简单起见，我们假设它能接受额外的关键字参数
        output = BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=None, # 根据需要填充
            attentions=None,    # 根据需要填充
        )
        output.final_attributions = final_attributions
        return output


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
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:

        # --- 归因模式的参数准备 ---
        # 如果 labels 存在 (teacher forcing)，将其用作我们的 'input_idx'
        if labels is not None and 'input_idx' not in kwargs:
            kwargs['input_idx'] = labels.squeeze() # 确保是一维的
            
        # 将 unembedding 矩阵传入模型内部
        # 使用 .T 来匹配我们内部的 d x V 约定
        kwargs['unembedding_matrix'] = self.lm_head.weight.clone()

        # --- 模型前向传播 ---
        outputs = self.model(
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
        logits = self.lm_head(hidden_states)
        logits = logits.float()

        # --- 损失计算 (如果提供了 labels) ---
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        # --- 组装最终输出 ---
        # 将我们的自定义归因结果添加到输出对象中
        final_attributions = getattr(outputs, 'final_attributions', None)
        
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            final_attributions=final_attributions, # 需要修改 CausalLMOutputWithPast 定义
        )