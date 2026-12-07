"""Yaşayan ekosistem fiziği: FiLM kuralı, taşınım, adım fiziği, yeme, ön eğitim kayıpları."""

import torch

from nca.life import LifeCA

H = W = 16


def rand_state(m, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(1, m.channels, H, W, generator=gen)
    x[:, 3] = torch.rand(1, H, W, generator=gen)
    return x


def inputs(m):
    return rand_state(m), torch.rand(1, 1, H, W), torch.zeros(1, 1, H, W)


def test_film_zero_genome_matches_plain():
    torch.manual_seed(0)
    m = LifeCA()
    torch.nn.init.normal_(m.w2.weight, std=0.1)
    x, R, F = inputs(m)
    g0 = torch.zeros(1, m.n_genome, H, W)
    a = m(x, R, F, g0)
    m.film_scale = 5.0
    b = m(x, R, F, g0)
    assert all(torch.allclose(a[k], b[k]) for k in a)


def test_film_genome_changes_output():
    torch.manual_seed(0)
    m = LifeCA()
    torch.nn.init.normal_(m.w2.weight, std=0.1)
    x, R, F = inputs(m)
    a = m(x, R, F, torch.zeros(1, m.n_genome, H, W))
    b = m(x, R, F, torch.randn(1, m.n_genome, H, W))
    assert max((a[k] - b[k]).abs().max().item() for k in a) > 1e-3


def test_init_is_sedentary_and_peaceful():
    m = LifeCA()
    x, R, F = inputs(m)
    out = m(x, R, F, torch.zeros(1, m.n_genome, H, W))
    assert set(out) == {"drgb", "dh", "grow", "flow", "attack"}
    assert out["flow"].shape[1] == 9 and out["dh"].shape[1] == m.n_hidden
    assert (out["flow"][:, 0] > 0.95).all() and (out["attack"] < 0.02).all()
    assert torch.allclose(out["flow"].sum(1), torch.ones_like(out["flow"][:, 0]))


# --- taşınım ---
from nca.life import DIRS, transport  # noqa: E402


def one_dir_flow(shape, k):
    """Tüm kütle k yönüne (0 = kal) akar."""
    f = torch.zeros(shape[0], 9, *shape[2:])
    f[:, k] = 1
    return f


def test_transport_conserves_mass_and_energy():
    torch.manual_seed(0)
    m = torch.rand(1, 1, H, W)
    flow = torch.softmax(torch.randn(1, 9, H, W), 1)
    ext = torch.rand(1, 2, H, W)
    m2, ext2, _, _ = transport(m, flow, ext, torch.rand(1, 3, H, W))
    assert torch.allclose(m2.sum(), m.sum(), rtol=1e-5)
    assert torch.allclose(ext2.sum(), ext.sum(), rtol=1e-5)


def test_transport_edge_mass_stays():
    m = torch.zeros(1, 1, H, W)
    m[0, 0, 0, 0] = 1.0
    flow = one_dir_flow(m.shape, 1 + DIRS.index((-1, -1)))
    m2, _, _, _ = transport(m, flow, torch.zeros(1, 1, H, W), torch.zeros(1, 1, H, W))
    assert m2[0, 0, 0, 0] == 1.0 and m2.sum() == 1.0


def test_transport_intensive_is_mass_weighted():
    m = torch.zeros(1, 1, H, W)
    q = torch.zeros(1, 1, H, W)
    m[0, 0, 5, 4], m[0, 0, 5, 6] = 1.0, 3.0
    q[0, 0, 5, 4], q[0, 0, 5, 6] = 0.0, 4.0
    flow = torch.zeros(1, 9, H, W)
    flow[0, 1 + DIRS.index((0, 1)), 5, 4] = 1  # sağa
    flow[0, 1 + DIRS.index((0, -1)), 5, 6] = 1  # sola
    flow[0, 0] += (flow.sum(1)[0] == 0).float()
    m2, _, q2, _ = transport(m, flow, torch.zeros(1, 1, H, W), q)
    assert torch.isclose(m2[0, 0, 5, 5], torch.tensor(4.0))
    assert torch.isclose(q2[0, 0, 5, 5], torch.tensor(3.0))


def test_transport_no_nan_on_empty_grid():
    m = torch.zeros(1, 1, H, W)
    flow = torch.softmax(torch.randn(1, 9, H, W), 1)
    _, _, q2, _ = transport(m, flow, torch.zeros(1, 1, H, W), torch.rand(1, 3, H, W))
    assert torch.isfinite(q2).all() and (q2 == 0).all()


def test_transport_tags_never_mix():
    # iki blok arasında 1 hücrelik boşluk; ikisi de birbirine doğru akar
    m = torch.zeros(1, 1, H, W)
    tag = torch.zeros(1, 1, H, W)
    m[0, 0, 4:10, 2:7], tag[0, 0, 4:10, 2:7] = 1.0, 2.0  # A
    m[0, 0, 4:10, 8:13], tag[0, 0, 4:10, 8:13] = 1.0, 7.0  # B
    flow = torch.zeros(1, 9, H, W)
    flow[0, 1 + DIRS.index((0, 1)), :, :7] = 1
    flow[0, 1 + DIRS.index((0, -1)), :, 7:] = 1
    for _ in range(3):
        m2, _, _, tag2 = transport(m, flow, torch.zeros(1, 1, H, W), torch.zeros(1, 1, H, W), tag)
        for t in (2.0, 7.0):
            assert torch.isclose(m2[tag2 == t].sum(), m[tag == t].sum())
        assert torch.isclose(m2.sum(), m.sum())
        m, tag = m2, tag2
    assert m[0, 0, :, 7].sum() == 0  # boşluğa iki bireyden de kütle girmedi


# --- adım fiziği ---
from nca.evo import alive_cells  # noqa: E402
from nca.life import E_CH, M_CH, LifePhysics, life_step  # noqa: E402


def tot(x, R):
    return R.sum() + x[:, M_CH].sum() + x[:, E_CH].sum()


def blob_world(m, n=3, size=24, seed=0, e=1.0, r=1.0):
    """n küçük canlı blok, düzgün kaynak."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.zeros(1, m.channels, size, size)
    for i in range(n):
        y, xx = 4 + 7 * i, 4 + 5 * i
        x[0, M_CH, y : y + 3, xx : xx + 3] = 1.0
        x[0, E_CH, y : y + 3, xx : xx + 3] = e
        x[0, 6:, y : y + 3, xx : xx + 3] = torch.rand(m.n_hidden, 3, 3, generator=gen)
    g = torch.randn(1, m.n_genome, size, size, generator=gen) * (x[:, M_CH : M_CH + 1] > 0)
    return x, g, torch.full((1, 1, size, size), r)


def random_model(seed=0):
    torch.manual_seed(seed)
    m = LifeCA()
    torch.nn.init.normal_(m.w2.weight, std=0.1)
    return m


def test_life_step_conserves_nutrient():
    m = random_model()
    x, g, R = blob_world(m)
    t0 = tot(x, R)
    with torch.no_grad():
        for _ in range(50):
            x, g, R, _, _ = life_step(m, x, g, R, LifePhysics())
    assert alive_cells(x).any()
    assert torch.isclose(tot(x, R), t0, rtol=1e-4)


def test_starving_cell_returns_mass_to_R():
    m = LifeCA()
    x, g, R = blob_world(m, n=1, e=0.0, r=0.0)  # enerji yok, kaynak yok
    t0 = tot(x, R)
    with torch.no_grad():
        x, g, R, _, _ = life_step(m, x, g, R, LifePhysics(), fire_rate=1.0)
    assert alive_cells(x).sum() == 0 and x.abs().sum() == 0
    assert torch.isclose(tot(x, R), t0, rtol=1e-4)


def test_resource_never_negative():
    m = random_model(1)
    x, g, R = blob_world(m, n=3, r=0.01)
    with torch.no_grad():
        for _ in range(100):
            x, g, R, _, _ = life_step(m, x, g, R, LifePhysics())
            assert R.min() >= 0
    assert x[:, M_CH].min() >= 0


def test_life_step_backprop():
    m = random_model()
    x, g, R = blob_world(m)
    for _ in range(5):
        x, g, R, _, _ = life_step(m, x, g, R, LifePhysics())
    x[:, M_CH].sum().backward()
    assert m.w1.weight.grad is not None and torch.isfinite(m.w1.weight.grad).all()
    assert m.w1.weight.grad.abs().sum() > 0


# --- yeme ---
from nca.evo import V_CH  # noqa: E402
from nca.life import eat, foreign_mass  # noqa: E402


def two_bodies(m):
    """Bitişik iki blok: A (etiket 2, sütun 2-5) ve B (etiket 7, sütun 6-9)."""
    x = torch.zeros(1, m.channels, H, W)
    tag = torch.zeros(1, 1, H, W)
    x[0, M_CH, 4:10, 2:10] = 1.0
    x[0, E_CH, 4:10, 2:10] = 0.5
    tag[0, 0, 4:10, 2:6], tag[0, 0, 4:10, 6:10] = 2.0, 7.0
    A, B = (tag == 2.0)[0, 0], (tag == 7.0)[0, 0]
    return x, tag, torch.ones(1, 1, H, W), A, B


def test_foreign_mass_sees_only_other_body():
    x, tag, _, A, B = two_bodies(LifeCA())
    F = foreign_mass(x, tag)[0, 0]
    assert F[6, 5] == 3.0 and F[6, 6] == 3.0 and F[6, 3] == 0 and F[6, 8] == 0


def test_eat_transfers_to_attacker():
    x, tag, R, A, B = two_bodies(LifeCA())
    a = torch.zeros(1, 1, H, W)
    a[0, 0][A] = 1.0
    x2, R2, lost, _ = eat(x, R, tag, a, LifePhysics())
    assert x2[0, M_CH][B].sum() < x[0, M_CH][B].sum()
    assert x2[0, E_CH][A].sum() > x[0, E_CH][A].sum()
    assert lost[0, 0][A].sum() == 0 and lost[0, 0][B].sum() > 0


def test_same_tag_cannot_eat():
    x, tag, R, A, B = two_bodies(LifeCA())
    tag = torch.where(tag > 0, torch.full_like(tag, 2.0), tag)
    x2, R2, lost, _ = eat(x, R, tag, torch.ones(1, 1, H, W), LifePhysics())
    assert lost.sum() == 0 and torch.allclose(x2[:, M_CH], x[:, M_CH])
    # saldırı hedef olmasa da maliyetlidir: enerji yalnız maliyet kadar R'ye geçer
    assert torch.allclose(x[:, E_CH] - x2[:, E_CH], torch.full_like(x[:, E_CH], LifePhysics().c_attack) * (x[:, M_CH] > 0))
    assert torch.isclose(tot(x2, R2), tot(x, R), rtol=1e-5)


def test_mutual_attack_conserves_and_nonnegative():
    x, tag, R, A, B = two_bodies(LifeCA())
    phys = LifePhysics(k_eat=2.0)  # kurbanın tamamı yenebilir
    x2, R2, _, _ = eat(x, R, tag, torch.ones(1, 1, H, W), phys)
    assert x2[:, M_CH].min() >= 0 and x2[:, E_CH].min() >= 0
    assert torch.isclose(tot(x2, R2), tot(x, R), rtol=1e-5)


def test_victim_potential_rises():
    x, tag, R, A, B = two_bodies(LifeCA())
    a = torch.zeros(1, 1, H, W)
    a[0, 0][A] = 1.0
    x2, _, _, _ = eat(x, R, tag, a, LifePhysics())
    V = x2[0, V_CH]
    assert V[6, 6] > 0 and V[6, 8] == 0 and V[A].sum() == 0


# --- ön eğitim kayıpları ---
from nca.train_life import body_descriptors, debris_loss  # noqa: E402


def blocks(*rects, size=24):
    m = LifeCA()
    x = torch.zeros(1, m.channels, size, size)
    for y0, y1, x0, x1 in rects:
        x[0, M_CH, y0:y1, x0:x1] = 1.0
        x[0, 0, y0:y1, x0:x1] = 0.7
        x[0, E_CH, y0:y1, x0:x1] = 0.5
    return x


def test_debris_loss_allows_two_viable_bodies():
    x = blocks((2, 7, 2, 7), (12, 17, 12, 17))
    assert debris_loss(x, 10).item() == 0


def test_debris_loss_penalizes_small_fragment():
    x = blocks((2, 7, 2, 7), (12, 14, 12, 14))
    assert debris_loss(x, 10).item() > 0


def test_descriptors_translation_invariant():
    x = blocks((3, 9, 4, 8), (9, 11, 4, 12))  # L biçimli beden
    xs = torch.roll(x, shifts=(7, 5), dims=(2, 3))
    assert torch.allclose(body_descriptors(x), body_descriptors(xs), atol=1e-5)


def test_train_life_smoke(tmp_path):
    from nca.train_life import train
    from nca.utils import ROOT, load_config

    cfg = load_config(ROOT / "configs" / "life.yaml", [
        "iterations=3", "grid=32", "batch_size=2", "pool_size=8", "steps=[8,8]", "homeo_k=4",
        f"out_dir={tmp_path}", "damage.start_iter=0", "snapshot_every=1", "model.hidden_dim=16"])
    out = train(cfg)
    assert (out / "model.pt").exists() and (out / "log.csv").exists()


def test_eat_gain_matches_victim_loss():
    x, tag, R, A, B = two_bodies(LifeCA())
    a = torch.zeros(1, 1, H, W)
    a[0, 0][A] = 1.0
    x2, R2, lost, gain = eat(x, R, tag, a, LifePhysics())
    eloss = x[0, E_CH][B].sum() - x2[0, E_CH][B].sum()
    assert torch.isclose(gain.sum(), lost.sum() + eloss) and gain[0, 0][B].sum() == 0


def test_life_step_reports_uptake():
    m = LifeCA()
    x, g, R = blob_world(m, n=1)
    _, _, _, _, out = life_step(m, x, g, R, LifePhysics())
    assert out["uptake"].sum() > 0 and out["uptake"].shape == R.shape


def test_life_step_stays_finite_under_extreme_genome():
    # mutasyonla aşırı genomlar oluşabilir: tek bir NaN algı yoluyla tüm dünyaya yayılır
    m = random_model(2)
    m.film_scale = 50.0
    x, g, R = blob_world(m)
    g = g * 3
    with torch.no_grad():
        for _ in range(60):
            x, g, R, _, _ = life_step(m, x, g, R, LifePhysics())
    assert torch.isfinite(x).all() and torch.isfinite(R).all() and torch.isfinite(g).all()


def test_life_step_without_genome_matches_zero_genome():
    # ön eğitimde g = 0 ve FiLM kapalı: genomu taşımamak sonucu değiştirmemeli
    m = random_model(3)
    m.film_scale = 0.0
    x, _, R = blob_world(m)
    g0 = torch.zeros(1, m.n_genome, *x.shape[-2:])
    torch.manual_seed(5)
    a = life_step(m, x, g0, R, LifePhysics())
    torch.manual_seed(5)
    b = life_step(m, x, None, R, LifePhysics())
    assert b[1] is None
    assert torch.allclose(a[0], b[0]) and torch.allclose(a[2], b[2])


# --- toroidal arena (ön eğitim) ---
def test_torus_transport_wraps_edge():
    m = torch.zeros(1, 1, H, W)
    m[0, 0, 0, 0] = 1.0
    flow = one_dir_flow(m.shape, 1 + DIRS.index((-1, -1)))
    m2, _, _, _ = transport(m, flow, torch.zeros(1, 1, H, W), torch.zeros(1, 1, H, W), circular=True)
    assert m2[0, 0, H - 1, W - 1] == 1.0 and m2.sum() == 1.0


def test_torus_diffuse_conserves_and_wraps():
    from nca.life import diffuse
    R = torch.zeros(1, 1, H, W)
    R[0, 0, 0, 0] = 1.0
    R2 = diffuse(R, 0.25, circular=True)
    assert torch.isclose(R2.sum(), torch.tensor(1.0)) and R2[0, 0, H - 1, 0] > 0 and R2[0, 0, 0, W - 1] > 0


def test_torus_life_step_conserves_nutrient():
    m = random_model()
    x, g, R = blob_world(m)
    x, R = torch.roll(x, (10, 12), (2, 3)), torch.roll(R, (10, 12), (2, 3))  # bloklar kenardan taşar
    t0 = tot(x, R)
    with torch.no_grad():
        for _ in range(50):
            x, g, R, _, _ = life_step(m, x, g, R, LifePhysics(torus=True))
    assert torch.isclose(tot(x, R), t0, rtol=1e-4)


def test_center_torus_rejoins_body_split_by_edge():
    from nca.train_life import center_torus
    x = blocks((8, 14, 0, 3), (8, 14, 21, 24))  # tek beden, sol-sağ kenardan bölünmüş
    assert debris_loss(x, 20).item() > 0  # ortalanmadan iki küçük parça sanılır
    xc, Rc = center_torus(x, torch.ones(1, 1, 24, 24))
    assert debris_loss(xc, 20).item() == 0 and torch.isclose(xc[:, M_CH].sum(), x[:, M_CH].sum())


def test_eat_wraps_on_torus():
    H = W = 8
    x = torch.zeros(1, 18, H, W)
    x[0, M_CH, 3, 0] = x[0, M_CH, 3, W - 1] = 1.0  # kenarın iki yanında iki ayrı birey
    x[0, E_CH, 3, 0] = x[0, E_CH, 3, W - 1] = 1.0
    tag = torch.zeros(1, 1, H, W)
    tag[0, 0, 3, 0], tag[0, 0, 3, W - 1] = 1.0, 2.0
    a = torch.zeros(1, 1, H, W)
    a[0, 0, 3, 0] = 1.0
    R = torch.zeros(1, 1, H, W)
    _, _, lost_flat, _ = eat(x, R, tag, a, LifePhysics())
    _, _, lost_torus, _ = eat(x, R, tag, a, LifePhysics(torus=True))
    assert float(lost_flat.sum()) == 0 and float(lost_torus[0, 0, 3, W - 1]) > 0


def test_mutate_base_term_mutates_without_wound():
    from nca.evo import mutate
    x = torch.zeros(1, 18, 8, 8)
    x[0, M_CH] = 1.0  # canlı, V = 0
    g = torch.zeros(1, 4, 8, 8)
    assert torch.equal(mutate(g, x, 0.1), g)
    assert (mutate(g, x, 0.1, base=0.5) != 0).all()


def test_seed_state_nutrient_level_per_sample():
    from nca.train_life import seed_state
    m = LifeCA()
    _, _, R = seed_state(m, 3, 16, "cpu", r0=torch.tensor([0.2, 0.5, 1.0]))
    assert torch.allclose(R.mean((1, 2, 3)), torch.tensor([0.2, 0.5, 1.0]))
    _, _, R1 = seed_state(m, 2, 16, "cpu")
    assert torch.equal(R1, torch.ones_like(R1))


def test_draw_r0_range_and_default():
    from nca.train_life import draw_r0
    gen = torch.Generator().manual_seed(0)
    r = draw_r0({"r0": [0.2, 1.0]}, 1000, gen)
    assert r.min() >= 0.2 and r.max() <= 1.0 and r.std() > 0.1
    assert torch.equal(draw_r0({}, 3, gen), torch.ones(3))


def test_age_pool_advances_only_chosen_samples_without_grad():
    from nca.train_life import age_pool, seed_state
    torch.manual_seed(0)
    m = LifeCA(film_scale=0.0)  # ön eğitimdeki gibi: genom taşınmaz
    torch.nn.init.normal_(m.w2.weight, std=0.1)
    x, _, R = seed_state(m, 4, 16, "cpu")
    x0, R0 = x.clone(), R.clone()
    age = torch.zeros(4)
    idx = torch.tensor([1, 3])
    age_pool(m, x, R, age, idx, 5, LifePhysics(torus=True))
    assert torch.equal(x[[0, 2]], x0[[0, 2]]) and torch.equal(R[[0, 2]], R0[[0, 2]])
    assert not torch.equal(x[[1, 3]], x0[[1, 3]])
    assert age.tolist() == [0, 5, 0, 5] and not x.requires_grad


def test_attack_projection_zero_genome_unchanged():
    torch.manual_seed(0)
    m0 = LifeCA(attack_scale=0.0)
    m1 = LifeCA(attack_scale=3.0)
    x, R, F = inputs(m0)
    g0 = torch.zeros(1, m0.n_genome, H, W)
    a, b = m0(x, R, F, g0), m1(x, R, F, g0)
    assert all(torch.allclose(a[k], b[k]) for k in a)


def test_attack_projection_changes_attack_and_preserves_film():
    m0 = LifeCA(film_seed=0, attack_scale=0.0)
    m1 = LifeCA(film_seed=0, attack_scale=2.5)
    assert torch.equal(m0.P_s, m1.P_s) and torch.equal(m0.P_b, m1.P_b)
    x, R, F = inputs(m1)
    pa = m1.P_a[0, :, 0, 0]
    g_pos = (4.0 * pa / (pa @ pa)).view(1, -1, 1, 1).expand(1, -1, H, W)
    g_neg = -g_pos
    a_pos = m1(x, R, F, g_pos)["attack"]
    a_neg = m1(x, R, F, g_neg)["attack"]
    assert a_pos.min() > 0.45 and a_neg.max() < 0.01


def test_transport_relaxed_barrier_conserves_and_is_tag_symmetric():
    m = torch.zeros(1, 1, H, W)
    tag_a = torch.zeros(1, 1, H, W)
    m[0, 0, 5, 4], m[0, 0, 5, 5] = 2.0, 0.5  # doğrudan bitişik iki yabancı hücre
    tag_a[0, 0, 5, 4], tag_a[0, 0, 5, 5] = 2.0, 7.0
    tag_b = torch.where(tag_a == 2.0, torch.full_like(tag_a, 7.0), torch.where(tag_a == 7.0, torch.full_like(tag_a, 2.0), tag_a))
    flow = torch.zeros(1, 9, H, W)
    flow[0, 1 + DIRS.index((0, 1)), 5, 4] = 1.0  # sağa: dolu yabancı hücre (5,5)'e akar
    flow[0, 0] += (flow.sum(1)[0] == 0).float()
    ext = m.clone() * 0.5
    inten = torch.rand(1, 3, H, W)
    m2a, ext2a, _, t2a = transport(m, flow, ext, inten, tag_a, barrier=0.5)
    m2b, ext2b, _, t2b = transport(m, flow, ext, inten, tag_b, barrier=0.5)
    assert torch.isclose(m2a.sum(), m.sum()) and torch.isclose(ext2a.sum(), ext.sum())
    assert m2a[0, 0, 5, 5] > m[0, 0, 5, 5]  # bariyer gevşetildiğinde dolu yabancı hücreye kütle geçer
    assert torch.equal(m2a, m2b) and torch.equal(ext2a, ext2b)
    # büyük kütle (5,4 -> 1.0) hedef hücre (5,5 -> 0.5)'i baskın çıkarak etiketini devralmalı
    assert t2a[0, 0, 5, 5].item() == 2.0 and t2b[0, 0, 5, 5].item() == 7.0


def test_transport_relaxed_barrier_isolates_genome_by_tag():
    m = torch.zeros(1, 1, H, W)
    tag = torch.zeros(1, 1, H, W)
    m[0, 0, 5, 4], m[0, 0, 5, 5] = 1.0, 2.0
    tag[0, 0, 5, 4], tag[0, 0, 5, 5] = 2.0, 7.0
    flow = torch.zeros(1, 9, H, W)
    flow[0, 1 + DIRS.index((0, 1)), 5, 4] = 1.0  # (5,4) -> (5,5)'e 0.5 akış (0.5 < 2.0: (5,5)'te tag=7 baskın kalır)
    flow[0, 0] += (flow.sum(1)[0] == 0).float()
    ext = m.clone() * 0.5
    inten = torch.zeros(1, 6, H, W)  # 3 rgb + 3 genom (iso_from=3)
    inten[0, :3, 5, 4] = torch.tensor([1.0, 0.0, 0.0])
    inten[0, :3, 5, 5] = torch.tensor([0.0, 1.0, 0.0])
    inten[0, 3:, 5, 4] = torch.tensor([10.0, -5.0, 2.0])
    inten[0, 3:, 5, 5] = torch.tensor([-1.0, 4.0, 8.0])
    m2, ext2, inten2, tag2 = transport(m, flow, ext, inten, tag, barrier=0.5, iso_from=3)
    assert torch.isclose(m2.sum(), m.sum()) and torch.isclose(ext2.sum(), ext.sum())
    assert tag2[0, 0, 5, 5].item() == 7.0
    assert inten2[0, 0, 5, 5] > 0 and inten2[0, 1, 5, 5] > 0  # rgb (5,5)'te karışır
    assert torch.allclose(inten2[0, 3:, 5, 5], inten[0, 3:, 5, 5])  # genom yalnız 7.0'dan gelir


def test_transport_barrier_continuous_at_one():
    torch.manual_seed(0)
    alive_mask = torch.rand(1, 1, H, W) > 0.5
    m = (0.1 + 0.9 * torch.rand(1, 1, H, W)) * alive_mask
    tag = torch.where(alive_mask, torch.randint(1, 5, (1, 1, H, W)).float(), 0.0)
    flow = torch.softmax(torch.randn(1, 9, H, W), 1)
    ext = m.clone()
    inten = torch.rand(1, 15, H, W)
    a = transport(m, flow, ext, inten, tag, circular=True, barrier=1.0, iso_from=10)
    b = transport(m, flow, ext, inten, tag, circular=True, barrier=0.999999, iso_from=10)
    for ta, tb in zip(a[:3], b[:3]):
        assert torch.allclose(ta, tb, atol=1e-4)
    assert torch.equal(a[3], b[3])
