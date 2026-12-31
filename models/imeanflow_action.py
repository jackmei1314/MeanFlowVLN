import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for continuous time steps."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class FiLMBlock(nn.Module):
    """Feature-wise Linear Modulation (FiLM) residual block."""

    def __init__(self, input_dim, cond_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Mish(),
            nn.Linear(input_dim, input_dim),
        )
        self.cond_mapper = nn.Linear(cond_dim, input_dim * 2)

    def forward(self, x, cond):
        cond_out = self.cond_mapper(cond)
        scale, bias = torch.chunk(cond_out, 2, dim=-1)
        x = self.mlp(x)
        return x * (1 + scale) + bias


class MultiModalConditionEncoder(nn.Module):
    """Fuses language, vision, and direction features into a single condition vector."""

    def __init__(self, d_model=768):
        super().__init__()
        self.ln_lang = nn.LayerNorm(d_model)
        self.ln_vision = nn.LayerNorm(d_model)
        self.ln_dir = nn.LayerNorm(d_model)

        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.Mish(),
            nn.LayerNorm(d_model),
        )

    def forward(self, lang, emb_frames, emb_directions):
        lang = self.ln_lang(lang)
        emb_frames = self.ln_vision(emb_frames)
        emb_directions = self.ln_dir(emb_directions)

        lang_pool = lang.mean(dim=1)
        frame_curr = emb_frames.mean(dim=1)
        dir_curr = emb_directions.mean(dim=1)

        combined = torch.cat([lang_pool, frame_curr, dir_curr], dim=-1)
        return self.fusion_proj(combined)


class ScalarEmbedder(nn.Module):
    """Embed a scalar conditioning value into a vector."""

    def __init__(self, hidden_dim, freq_dim=128):
        super().__init__()
        self.pos = SinusoidalPosEmb(freq_dim)
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x):
        return self.mlp(self.pos(x))


class ImprovedMeanFlowVelocityMLP(nn.Module):
    """Dual-head velocity network inspired by the iMeanFlow DiT.

    The shared trunk is followed by two heads:
      u: average velocity field used by the fastforward sampler,
      v: instantaneous velocity used as an auxiliary training target.
    """

    def __init__(
        self,
        input_dim,
        global_cond_dim,
        hidden_dim=1024,
        depth=4,
        aux_head_depth=2,
    ):
        super().__init__()
        self.x_proj = nn.Linear(input_dim, hidden_dim)

        self.h_embedder = ScalarEmbedder(hidden_dim)

        cond_dim = global_cond_dim + hidden_dim
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.Mish(),
            nn.LayerNorm(hidden_dim),
        )

        self.shared_blocks = nn.ModuleList(
            [FiLMBlock(hidden_dim, hidden_dim) for _ in range(depth)]
        )
        self.u_heads = nn.ModuleList(
            [FiLMBlock(hidden_dim, hidden_dim) for _ in range(aux_head_depth)]
        )
        self.v_heads = nn.ModuleList(
            [FiLMBlock(hidden_dim, hidden_dim) for _ in range(aux_head_depth)]
        )

        self.u_final = nn.Linear(hidden_dim, input_dim)
        self.v_final = nn.Linear(hidden_dim, input_dim)
        nn.init.zeros_(self.u_final.weight)
        nn.init.zeros_(self.u_final.bias)
        nn.init.zeros_(self.v_final.weight)
        nn.init.zeros_(self.v_final.bias)

    def forward(self, x, t, h, global_cond):
        # iMF only conditions on h = t - r; the current t is intentionally unused.
        h_emb = self.h_embedder(h)
        cond = self.cond_proj(torch.cat([global_cond, h_emb], dim=-1))

        z = self.x_proj(x)
        for block in self.shared_blocks:
            z = F.mish(block(z, cond))

        u_seq = z
        for block in self.u_heads:
            u_seq = F.mish(block(u_seq, cond))
        u = self.u_final(u_seq)

        v_seq = z
        for block in self.v_heads:
            v_seq = F.mish(block(v_seq, cond))
        v = self.v_final(v_seq)

        return u, v


class ImprovedMeanFlowActionGenerator(nn.Module):
    """Action-query generator trained with a CFG-free improved MeanFlow objective.

    The transition is modeled as a straight path from the previous action query
    (source at t=1) to the current action query (data at t=0). During sampling
    the network's average field u is used with a fastforward ODE solver. The
    CFG/omega branch is removed, so v_g is the fixed straight-path velocity.
    """

    def __init__(
        self,
        hidden_dim=768,
        condition_dim=768,
        context_window=3,
        num_ode_steps=1,
        train_noise_std=0.05,
        velocity_hidden_dim=1024,
        depth=4,
        aux_head_depth=2,
        data_proportion=0.5,
        p_mean=-0.4,
        p_std=1.0,
        norm_p=1.0,
        norm_eps=0.01,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.context_window = context_window
        self.num_ode_steps = num_ode_steps
        self.train_noise_std = train_noise_std

        self.data_proportion = data_proportion
        self.p_mean = p_mean
        self.p_std = p_std
        self.norm_p = norm_p
        self.norm_eps = norm_eps

        global_cond_dim = condition_dim + hidden_dim
        self.velocity_net = ImprovedMeanFlowVelocityMLP(
            input_dim=hidden_dim,
            global_cond_dim=global_cond_dim,
            hidden_dim=velocity_hidden_dim,
            depth=depth,
            aux_head_depth=aux_head_depth,
        )

        self.history_encoder = nn.Sequential(
            nn.Linear(hidden_dim * context_window, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.init_query = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.condition_fusion = MultiModalConditionEncoder(d_model=self.hidden_dim)

    def get_history_context(self, history_queries, current_step=None):
        B = history_queries.shape[0]
        device = history_queries.device
        if current_step is None:
            current_step = history_queries.shape[1]

        if current_step == 0:
            return torch.zeros(B, self.hidden_dim, device=device)

        if self.training and self.train_noise_std > 0:
            noise = torch.randn_like(history_queries) * self.train_noise_std
            history_queries = history_queries + noise

        if current_step < self.context_window:
            pad = torch.zeros(
                B,
                self.context_window - current_step,
                history_queries.shape[-1],
                device=device,
            )
            context_input = torch.cat([pad, history_queries], dim=1)
        else:
            context_input = history_queries[:, -self.context_window :]

        if self.training and torch.rand(1) < 0.3:
            return torch.zeros(B, self.hidden_dim, device=device)

        context_flat = context_input.reshape(B, -1)
        return self.history_encoder(context_flat)

    def _logit_normal(self, bz, device):
        rnd = torch.randn(bz, device=device) * self.p_std + self.p_mean
        return torch.sigmoid(rnd)

    def _sample_tr(self, bz, device):
        t = self._logit_normal(bz, device)
        r = self._logit_normal(bz, device)
        t, r = torch.maximum(t, r), torch.minimum(t, r)
        data_size = int(bz * self.data_proportion)
        fm_mask = torch.arange(bz, device=device) < data_size
        r = torch.where(fm_mask, t, r)
        return t, r

    def _adaptive_loss(self, loss):
        weight = (loss + self.norm_eps) ** self.norm_p
        return loss / weight.detach()

    def training_step(self, condition, prev_query, current_query, history_queries):
        B = condition.shape[0]
        device = condition.device

        history_context = self.get_history_context(
            history_queries, history_queries.shape[1]
        )
        global_cond = torch.cat([condition, history_context], dim=-1)

        t, r = self._sample_tr(B, device)
        e = prev_query
        x = current_query
        z_t = (1.0 - t.unsqueeze(-1)) * x + t.unsqueeze(-1) * e
        v_t = e - x
        v_g = v_t.detach()

        def u_fn(x_in, t_in, r_in):
            return self.velocity_net(x_in, t_in, t_in - r_in, global_cond)

        u, du_dt, v = torch.func.jvp(
            u_fn,
            (z_t, t, r),
            (v_t.detach(), torch.ones_like(t), torch.zeros_like(r)),
            has_aux=True,
        )

        V = u + (t - r).unsqueeze(-1) * du_dt.detach()
        loss_u = ((V - v_g) ** 2).sum(dim=-1)
        loss_v = ((v - v_g) ** 2).sum(dim=-1)
        loss = self._adaptive_loss(loss_u) + self._adaptive_loss(loss_v)
        return loss.mean()

    @torch.no_grad()
    def sample_next(self, condition, current_query, history_queries):
        B = condition.shape[0]
        device = condition.device

        history_context = self.get_history_context(
            history_queries, history_queries.shape[1]
        )
        global_cond = torch.cat([condition, history_context], dim=-1)

        z = current_query.clone()
        t_steps = torch.linspace(1.0, 0.0, self.num_ode_steps + 1, device=device)

        for step in range(self.num_ode_steps):
            t = t_steps[step].expand(B)
            r = t_steps[step + 1].expand(B)
            h = t - r
            u = self.velocity_net(z, t, h, global_cond)[0]
            z = z - h.unsqueeze(-1) * u
        return z

    def forward(
        self,
        init_query,
        multimodal_info,
        timestep,
        mode="train",
        target_queries=None,
        return_history=False,
    ):
        lang, emb_frames, emb_directions = multimodal_info
        condition = self.condition_fusion(lang, emb_frames, emb_directions)

        B = condition.shape[0]
        device = condition.device

        if mode == "train":
            if timestep == 0:
                current_query = init_query
                return current_query, torch.tensor(
                    0.0, device=device, requires_grad=True
                )

            current_query = target_queries[:, timestep]
            prev_query = target_queries[:, timestep - 1]
            history_queries = target_queries[:, :timestep]
            loss = self.training_step(
                condition, prev_query, current_query, history_queries
            )
            return current_query, loss

        queries = [init_query]
        for step in range(1, timestep + 1):
            history_queries = torch.stack(queries, dim=1)
            next_query = self.sample_next(
                condition, queries[-1], history_queries
            )
            queries.append(next_query)

        if return_history:
            return torch.stack(queries, dim=1), None
        return queries[timestep], None


IMeanFlowActionGenerator = ImprovedMeanFlowActionGenerator


__all__ = [
    "ScalarEmbedder",
    "ImprovedMeanFlowVelocityMLP",
    "ImprovedMeanFlowActionGenerator",
    "IMeanFlowActionGenerator",
]
