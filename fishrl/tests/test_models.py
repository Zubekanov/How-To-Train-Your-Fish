"""Model shapes, masked-softmax legality, critic head ranges, finite gradients on real
observations, and one PPO update over a collected batch."""
import numpy as np
import torch

from fishrl.env.aec_env import FishAEC
from fishrl.models.estimators import Critic
from fishrl.models.policy import MaskedActor, masked_log_softmax
from fishrl.obs.encoder import CRITIC_DIM, OBS_DIM, encode_critic
from fishrl.spaces import action_space as A
from fishrl.train.config import Config
from fishrl.train.collector import collect_games, fill_critic_values, random_act_fn
from fishrl.train.ppo import make_optimizers, ppo_update
from fishrl.train.train_loop import build_models

TINY = dict(d=32, layers=1, heads=2, ctx_dim=64)


def _cfg(**kw):
    return Config(d_model=32, tf_layers=1, tf_heads=2, ctx_dim=64, critic_hidden=(32, 32),
                  minibatch=64, max_decisions=150, amp=False, gns_every=0, device="cpu", **kw)


def _real_obs(seed=0, n=8):
    """(x_act, mask, crit) for the first n decisions of a random-play game."""
    env = FishAEC(max_decisions=200)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    xs, ms, cs = [], [], []
    for agent in env.agent_iter(max_iter=200):
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None)
            continue
        obs = env.observe(agent)
        xs.append(obs["observation"]); ms.append(obs["action_mask"]); cs.append(encode_critic(env.g))
        env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
        if len(xs) == n:
            break
    return (torch.as_tensor(np.stack(xs)), torch.as_tensor(np.stack(ms).astype(np.float32)),
            torch.as_tensor(np.stack(cs)))


def test_actor_in_out_dims():
    actor = MaskedActor(**TINY)
    assert actor(torch.zeros(4, OBS_DIM)).shape == (4, A.N)
    assert actor(torch.zeros(OBS_DIM)).shape == (1, A.N)          # unbatched input


def test_masked_softmax_legal_support_and_sampling():
    logits = torch.randn(A.N)
    mask = torch.zeros(A.N, dtype=torch.int8)
    legal = [0, 5, 17, 100]
    for i in legal:
        mask[i] = 1
    logp = masked_log_softmax(logits, mask)
    p = logp.exp()
    assert abs(float(p.sum()) - 1.0) < 1e-5
    illegal = [i for i in range(A.N) if i not in legal]
    assert float(p[illegal].sum()) < 1e-6
    for _ in range(200):
        a = int(torch.multinomial(p, 1))
        assert a in legal
    # an all-zero mask row (CUDA-graph padding) stays a finite distribution
    assert torch.isfinite(masked_log_softmax(logits, torch.zeros(A.N))).all()


def test_actor_log_probs_respect_the_mask_on_real_observations():
    x, m, _ = _real_obs()
    actor = MaskedActor(**TINY)
    with torch.no_grad():
        logp = actor.log_probs(x, m)
    p = logp.exp()
    assert torch.allclose(p.sum(-1), torch.ones(len(x)), atol=1e-5)
    assert float(p[m == 0].sum()) < 1e-6
    ent = MaskedActor.entropy(logp)
    assert torch.isfinite(ent).all() and (ent >= -1e-6).all()
    assert (ent <= torch.log(m.sum(-1)) + 1e-4).all()             # bounded by log(#legal)


def test_critic_winprob_range_and_aux_shapes():
    critic = Critic(**TINY, hidden=(32, 32))
    _, _, c = _real_obs()
    with torch.no_grad():
        v, aux = critic.forward_with_aux(c)
        wp = critic.p1_winprob(c)
        same = critic(c)
    assert v.shape == aux.shape == (len(c),)
    assert torch.equal(same, v)
    assert float(wp.min()) >= 0.0 and float(wp.max()) <= 1.0
    assert critic(torch.zeros(CRITIC_DIM)).shape == (1,)


def test_gradients_are_finite_on_real_observations():
    x, m, c = _real_obs(seed=2)
    actor, critic = MaskedActor(**TINY), Critic(**TINY, hidden=(32, 32))
    logp = actor.log_probs(x, m)
    a = torch.multinomial(logp.exp(), 1).squeeze(-1)
    (-logp.gather(1, a[:, None]).mean() - 0.01 * MaskedActor.entropy(logp).mean()).backward()
    v, aux = critic.forward_with_aux(c)
    (v.square().mean() + aux.square().mean()).backward()
    for net in (actor, critic):
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)


def test_collection_and_ppo_update():
    cfg = _cfg(critic_deckout_aux=0.1)
    m = build_models(cfg)
    env = FishAEC(max_decisions=cfg.max_decisions)
    buf = collect_games(env, random_act_fn(np.random.default_rng(0)), 3, 50, critic=None,
                        max_decisions=cfg.max_decisions)
    fill_critic_values(buf, m.critic)
    batch = buf.compute(cfg.gamma, cfg.lam)
    assert float(batch["crit"].float().abs().sum()) > 0.0
    assert batch["value"].abs().sum() > 0.0                       # critic values filled
    assert "deckout_valid" in batch
    opt_a, opt_c = make_optimizers(m.actor, m.critic, cfg)
    stats = ppo_update(batch, m.actor, m.critic, opt_a, opt_c, cfg, ent_coef=0.01, it=0)
    for k in ("policy_loss", "critic_loss", "deckout_aux_loss", "entropy"):
        assert np.isfinite(stats[k]), k
    assert stats["choice_rows"] == int(batch["has_choice"].sum())
    assert stats["rows"] == len(buf)


def test_deckout_aux_zero_weight_is_a_noop_for_the_aux_head():
    cfg = _cfg(critic_deckout_aux=0.0)
    m = build_models(cfg)
    aux_before = {k: v.clone() for k, v in m.critic.aux_head.state_dict().items()}
    env = FishAEC(max_decisions=cfg.max_decisions)
    buf = collect_games(env, random_act_fn(np.random.default_rng(2)), 2, 80, critic=None,
                        max_decisions=cfg.max_decisions)
    fill_critic_values(buf, m.critic)
    batch = buf.compute(cfg.gamma, cfg.lam)
    opt_a, opt_c = make_optimizers(m.actor, m.critic, cfg)
    ppo_update(batch, m.actor, m.critic, opt_a, opt_c, cfg, ent_coef=0.01, it=1)
    for k, v in m.critic.aux_head.state_dict().items():
        assert torch.equal(v, aux_before[k])         # weight 0 -> the head never moved


def test_trimmed_width_matches_the_full_forward():
    """Tokens are front-packed, so running only the first `width` slots (>= every
    row's token extent) gives the full-width outputs: the PPO update's length
    buckets and the trimmed inference rely on it."""
    from fishrl.models.backbone import bucket_width, token_lengths
    torch.manual_seed(0)
    actor, critic = MaskedActor(**TINY).eval(), Critic(**TINY, hidden=(32,)).eval()
    x, m, c = _real_obs(seed=3, n=24)
    wa = int(token_lengths(x).max())
    wc = int(token_lengths(c).max())
    assert wa < 95 and wc < 95                       # there is padding to skip
    with torch.no_grad():
        full_a, full_c = actor.log_probs(x, m), critic(c)
        for w in (wa, bucket_width(wa, (48, 72))):
            assert torch.allclose(actor.log_probs(x, m, w), full_a, atol=1e-5)
        assert torch.allclose(critic(c, wc), full_c, atol=1e-5)
    assert bucket_width(10, (48, 72)) == 48 and bucket_width(73, (48, 72)) == 95
