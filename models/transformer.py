import copy
import torch
import torch.nn.functional as F
from torch import nn, Tensor
from transformers.activations import ACT2FN

from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
if is_flash_attn_2_available():
    from transformers.modeling_flash_attention_utils import _flash_attention_forward
else:
    flash_attn_varlen_func = None

logger = logging.get_logger(__name__)
from typing import Any, Dict, List, Optional, Tuple, Union
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
import math


class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="silu"):
        super().__init__()
        # note: Qwen2_5_VLFlashAttention2 not support attention mask
        self.self_attn = Qwen2_5_VLSdpaAttention(hidden_size=d_model, num_attention_heads=nhead, num_heads=nhead, num_key_value_heads=int(nhead//2),
                                              attention_dropout=dropout,  )
        # Implementation of Feedforward model
        self.mlp = Qwen2MLP(d_model,dim_feedforward,activation)
        self.input_layernorm = Qwen2RMSNorm(d_model, eps=1e-12)
        self.post_attention_layernorm = Qwen2RMSNorm(d_model, eps=1e-12)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        
        # attention
        residual = src
        hidden_states = self.input_layernorm(src)

        # hidden_states: torch.Tensor,
        # attention_mask: Optional[torch.Tensor] = None,
        # position_ids: Optional[torch.LongTensor] = None,
        # past_key_value: Optional[Cache] = None,
        # output_attentions: bool = False,
        # use_cache: bool = False,
        # cache_position: Optional[torch.LongTensor] = None,
        # position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        hidden_states = self.self_attn(hidden_states=hidden_states, 
                                       attention_mask=src_mask,
                                       key_attention_mask = src_key_padding_mask)
        
        hidden_states = residual + hidden_states
        
        # mlp
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states
    

class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen2RMSNorm is equivalent to T5LayerNorm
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
    
class Qwen2MLP(nn.Module):
    def __init__(self, d_model,intermediate_size,activation):
        super().__init__()
        self.hidden_size = d_model
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[activation]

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

def rotate_half(x):
    """Rotates half of the hidden dimensions."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, sin, cos):
    """Applies rotary position embeddings to query and key tensors."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def apply_rotary_pos_emb_single(q, sin, cos):
    """Applies rotary position embeddings to query and key tensors."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    return q_embed

def get_rotary_embeddings(seq_len, dim, device):
    """Generates sine and cosine embeddings for rotary position encoding."""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(0).unsqueeze(0)
    cos = emb.cos()
    sin = emb.sin()
    return sin, cos
    
class Qwen2_5_VLAttention(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, hidden_size=512, num_attention_heads=8, num_heads=8, num_key_value_heads=8, attention_dropout=0.1,):
        super().__init__()
       
        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.head_dim = hidden_size // num_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_heads // num_key_value_heads
        self.is_causal = True
        self.attention_dropout = attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm = Qwen2RMSNorm(self.head_dim)  # unlike olmo, only on the head dim!
        self.k_norm = Qwen2RMSNorm(self.head_dim)  # thus post q_norm does not need reshape

    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        key_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        ############ deal mask ###############
        # print('hidden_states:',hidden_states.shape)
        # print('attention_mask:',attention_mask.shape)
        # print('key_attention_mask:',key_attention_mask.shape)
        if key_attention_mask is not None:
            key_attention_mask = F._canonical_mask(
                mask=key_attention_mask,
                mask_name="key_padding_mask",
                other_type=F._none_or_dtype(attention_mask),
                other_name="attn_mask",
                target_type=hidden_states.dtype,
            )
        if attention_mask is not None:
            attention_mask = F._canonical_mask(
                mask=attention_mask,
                mask_name="attn_mask",
                other_type=None,
                other_name="",
                target_type=hidden_states.dtype,
                check_other=False,
            )
            key_attention_mask = key_attention_mask.view(bsz, 1, q_len).repeat(self.num_heads, 1, 1)
            attention_mask = attention_mask + key_attention_mask
            attention_mask = attention_mask.view(bsz, -1, q_len, q_len)
        ##########################################


        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # Generate rotary embeddings
        sin, cos = get_rotary_embeddings(q_len, self.head_dim, hidden_states.device)
        # print(hidden_states.shape,query_states.shape, cos.shape, self.head_dim)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, sin, cos)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        # print('attn_weights:',attn_weights.shape)
        # print('key_states:',key_states.shape)
        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        # Fix precision issues in Qwen2-VL float16 inference
        # Replace inf values with zeros in attention weights to prevent NaN propagation
        if query_states.dtype == torch.float16:
            attn_weights = torch.where(torch.isinf(attn_weights), torch.zeros_like(attn_weights), attn_weights)

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1)

        attn_output = self.o_proj(attn_output)

        return attn_output


class Qwen2_5_VLSdpaAttention(Qwen2_5_VLAttention):
    """
    Qwen2 attention module using torch.nn.functional.scaled_dot_product_attention. This module inherits from
    `Qwen2Attention` as the weights of the module stays untouched. The only changes are on the forward pass to adapt to
    SDPA API.
    """

    # Adapted from Qwen2Attention.forward
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        key_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
       
        bsz, q_len, _ = hidden_states.size()

        ############ deal mask ###############
        # print('hidden_states:',hidden_states.shape)
        # print('attention_mask:',attention_mask.shape)
        # print('key_attention_mask:',key_attention_mask.shape)
        if key_attention_mask is not None:
            key_attention_mask = F._canonical_mask(
                mask=key_attention_mask,
                mask_name="key_padding_mask",
                other_type=F._none_or_dtype(attention_mask),
                other_name="attn_mask",
                target_type=hidden_states.dtype,
            )
        if attention_mask is not None:
            attention_mask = F._canonical_mask(
                mask=attention_mask,
                mask_name="attn_mask",
                other_type=None,
                other_name="",
                target_type=hidden_states.dtype,
                check_other=False,
            )
            # print( attention_mask.shape, key_attention_mask.shape, q_len)
            key_attention_mask = key_attention_mask.view(bsz, 1, q_len).repeat(self.num_heads, 1, 1)
            
            attention_mask = attention_mask + key_attention_mask
            attention_mask = attention_mask.view(bsz, -1, q_len, q_len)
        ##########################################
       

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # Generate rotary embeddings
        sin, cos = get_rotary_embeddings(q_len, self.head_dim, hidden_states.device)
        # print(hidden_states.shape,query_states.shape, cos.shape, self.head_dim)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, sin, cos)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
        # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
        # The q_len > 1 is necessary to match with AttentionMaskConverter.to_causal_4d that does not create a causal mask in case q_len == 1.
        is_causal = True if causal_mask is None and q_len > 1 else False

        
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        return attn_output


class Qwen2_5_VLAttention_QKV(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, hidden_size=512, num_attention_heads=8, num_heads=8, num_key_value_heads=8, attention_dropout=0.1,):
        super().__init__()
       
        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.head_dim = hidden_size // num_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_heads // num_key_value_heads
        self.is_causal = True
        self.attention_dropout = attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm = Qwen2RMSNorm(self.head_dim)  # unlike olmo, only on the head dim!
        self.k_norm = Qwen2RMSNorm(self.head_dim)  # thus post q_norm does not need reshape

    
    def forward(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        key_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = query_states.size()
        _, k_len, _ = key_states.size()

        ############ deal mask ###############
        if key_attention_mask is not None:
            key_attention_mask = F._canonical_mask(
                mask=key_attention_mask,
                mask_name="key_padding_mask",
                other_type=F._none_or_dtype(attention_mask),
                other_name="attn_mask",
                target_type=query_states.dtype,
            )
        if attention_mask is not None:
            attention_mask = F._canonical_mask(
                mask=attention_mask,
                mask_name="attn_mask",
                other_type=None,
                other_name="",
                target_type=query_states.dtype,
                check_other=False,
            )
            # print( attention_mask.shape, key_attention_mask.shape, q_len)
            # [B, 1, 1, K] keeps the batch dim and broadcasts over heads.
            key_attention_mask = key_attention_mask.view(bsz, 1, 1, k_len).repeat(1, self.num_heads, 1, 1)
            attention_mask = attention_mask + key_attention_mask
            attention_mask = attention_mask.view(bsz, -1, q_len, k_len)
        ##########################################

        # Reshape Q, K, V to multi-head format
        input_shape = query_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        input_shape2 = key_states.shape[:-1]
        hidden_shape2 = (*input_shape2, -1, self.head_dim)

        # Apply projections and normalization to Q, K, V
        query_states = self.q_norm(self.q_proj(query_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(key_states).view(hidden_shape2)).transpose(1, 2)
        value_states = self.v_proj(value_states).view(hidden_shape2).transpose(1, 2)

        # Generate rotary embeddings
        # q_sin, q_cos = get_rotary_embeddings(q_len, self.head_dim, query_states.device)
        # k_sin, k_cos = get_rotary_embeddings(k_len, self.head_dim, key_states.device)
        if q_len == k_len:
            q_sin, q_cos = get_rotary_embeddings(q_len, self.head_dim, query_states.device)
            k_sin, k_cos = q_sin, q_cos
            # print('q_sin:',q_sin.shape)
            pass
        else:
            # Generate rotary embeddings
            k_sin, k_cos = get_rotary_embeddings(k_len, self.head_dim, query_states.device)


        # Apply rotary positional embeddings to Q and K
        if q_len == k_len:
            query_states = apply_rotary_pos_emb_single(query_states, q_sin, q_cos)
            key_states = apply_rotary_pos_emb_single(key_states, k_sin, k_cos)
            pass
        else:
            key_states = apply_rotary_pos_emb_single(key_states, k_sin, k_cos)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        # Calculate attention weights
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        # Apply attention mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        # Fix precision issues in Qwen2-VL float16 inference
        # Replace inf values with zeros in attention weights to prevent NaN propagation
        if query_states.dtype == torch.float16:
            attn_weights = torch.where(torch.isinf(attn_weights), torch.zeros_like(attn_weights), attn_weights)

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        
        # Apply attention weights to values
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        # Reshape output back to original format
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1)

        # Final output projection
        attn_output = self.o_proj(attn_output)

        return attn_output

class Qwen2_5_VLSdpaAttention_QKV(Qwen2_5_VLAttention_QKV):
    """
    Qwen2 attention module using torch.nn.functional.scaled_dot_product_attention. This module inherits from
    `Qwen2Attention` as the weights of the module stays untouched. The only changes are on the forward pass to adapt to
    SDPA API.
    """

    # Adapted from Qwen2Attention.forward
    def forward(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        key_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
       
        bsz, q_len, _ = query_states.size()
        _, k_len, _ = key_states.size()
        
        ############ deal mask ###############
        if key_attention_mask is not None:
            key_attention_mask = F._canonical_mask(
                mask=key_attention_mask,
                mask_name="key_padding_mask",
                other_type=F._none_or_dtype(attention_mask),
                other_name="attn_mask",
                target_type=query_states.dtype,
            )
        if attention_mask is not None:
            attention_mask = F._canonical_mask(
                mask=attention_mask,
                mask_name="attn_mask",
                other_type=None,
                other_name="",
                target_type=query_states.dtype,
                check_other=False,
            )
            # print( attention_mask.shape, key_attention_mask.shape, q_len)
            # [B, 1, 1, K] keeps the batch dim and broadcasts over heads.
            key_attention_mask = key_attention_mask.view(bsz, 1, 1, k_len).repeat(1, self.num_heads, 1, 1)
            attention_mask = attention_mask + key_attention_mask
            attention_mask = attention_mask.view(bsz, -1, q_len, k_len)
        ##########################################
       
        # Reshape Q, K, V to multi-head format
        input_shape = query_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        input_shape2 = key_states.shape[:-1]
        hidden_shape2 = (*input_shape2, -1, self.head_dim)

        # Apply projections and normalization to Q, K, V
        query_states = self.q_norm(self.q_proj(query_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(key_states).view(hidden_shape2)).transpose(1, 2)
        value_states = self.v_proj(value_states).view(hidden_shape2).transpose(1, 2)

        # Generate rotary embeddings
        # q_sin, q_cos = get_rotary_embeddings(q_len, self.head_dim, query_states.device)
        # k_sin, k_cos = get_rotary_embeddings(k_len, self.head_dim, key_states.device)

        if q_len == k_len:
            q_sin, q_cos = get_rotary_embeddings(q_len, self.head_dim, query_states.device)
            k_sin, k_cos = q_sin, q_cos
            # print('q_sin:',q_sin.shape)
            pass
        else:
            # Generate rotary embeddings
            k_sin, k_cos = get_rotary_embeddings(k_len, self.head_dim, query_states.device)
            
        # Apply rotary positional embeddings to Q and K
        if q_len == k_len:
            query_states = apply_rotary_pos_emb_single(query_states, q_sin, q_cos)
            key_states = apply_rotary_pos_emb_single(key_states, k_sin, k_cos)
            pass
        else:
            key_states = apply_rotary_pos_emb_single(key_states, k_sin, k_cos)

        # Repeat K and V for grouped query attention
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        # Ensure contiguous memory layout for CUDA with attention mask
        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        # Determine if causal masking should be applied
        is_causal = True if causal_mask is None and q_len > 1 else False

        # Scaled dot-product attention
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        # Reshape output back to original format
        attn_output = attn_output.transpose(1, 2).contiguous()
        # print(attn_output.shape)
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)

        # Final output projection
        attn_output = self.o_proj(attn_output)

        return attn_output


class TransformerDecoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="silu"):
        super().__init__()
        self.self_attn = Qwen2_5_VLSdpaAttention_QKV(hidden_size=d_model, num_attention_heads=int(nhead), num_heads=nhead, num_key_value_heads=int(nhead//2),
                                              attention_dropout=dropout,  )
        self.multihead_attn = Qwen2_5_VLSdpaAttention_QKV(hidden_size=d_model, num_attention_heads=int(nhead), num_heads=nhead, num_key_value_heads=int(nhead//2),
                                              attention_dropout=dropout,  )
        # Implementation of Feedforward model
        self.norm1 = Qwen2RMSNorm(d_model)
        self.norm2 = Qwen2RMSNorm(d_model)
        self.post_attention_layernorm = Qwen2RMSNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.mlp = Qwen2MLP(d_model, intermediate_size=dim_feedforward, activation=activation)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    # query_states: torch.Tensor,
    # key_states: torch.Tensor,
    # value_states: torch.Tensor,
    # attention_mask: Optional[torch.Tensor] = None,
    # key_attention_mask: Optional[torch.Tensor] = None,
    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value_states=tgt2, attention_mask=tgt_mask,
                              key_attention_mask=tgt_key_padding_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)

        tgt2 = self.multihead_attn(query_states=self.with_pos_embed(tgt2, query_pos),
                                   key_states=self.with_pos_embed(memory, pos),
                                   value_states=memory, attention_mask=memory_mask,
                                   key_attention_mask=memory_key_padding_mask)
                                   
        tgt = tgt + self.dropout2(tgt2)
        # mlp
        residual = tgt
        tgt = self.post_attention_layernorm(tgt)
        tgt = self.mlp(tgt)
        tgt = tgt + residual
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        
        return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
     
    
