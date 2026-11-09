import numpy as np
import pytest

from jeval_v2.jlens import LABELS, margin, module_literal, spearman, tfidf_classify

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def tiny_model(layers=2, d=16):
    config = transformers.Qwen3Config(vocab_size=50, hidden_size=d, intermediate_size=32, num_hidden_layers=layers,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                      max_position_embeddings=32, tie_word_embeddings=False)
    torch.manual_seed(0)
    return transformers.Qwen3ForCausalLM(config).double().eval().requires_grad_(False)


def explicit(model, ids, w, layer, target):
    """Brute force: full Jacobian of the final residual w.r.t. the layer-l residual, contracted with w."""
    from jeval_v2.jlens import Residuals
    caps = Residuals(model)
    with torch.no_grad():
        model(input_ids=ids)
    caps.close()
    h = caps.hidden[layer].detach()
    final = model.model.layers[-1]

    def run(x):
        # rerun the whole model with the layer-l residual replaced by x; read the input to the final norm
        def replace(_, __, output):
            return (x, *output[1:]) if isinstance(output, tuple) else x
        seen = {}
        handles = [model.model.layers[layer - 1].register_forward_hook(replace),
                   final.register_forward_hook(lambda _, __, out: seen.update(h=out[0] if isinstance(out, tuple) else out))]
        try:
            model(input_ids=ids)
        finally:
            for handle in handles:
                handle.remove()
        return seen["h"]

    J = torch.autograd.functional.jacobian(run, h)[0, :, :, 0, :, :]  # (t', d_out, t, d_in)
    T = ids.shape[1]
    targets = [T - 1] if target == "last" else range(1, T)
    total = torch.zeros(w.shape[0], w.shape[1], dtype=torch.float64)
    for k in range(w.shape[0]):
        for tp in targets:
            for t in range(1, tp + 1):
                total[k] += w[k].double() @ J[tp, :, t, :]
    return total


@pytest.mark.parametrize("target", ["all", "last"])
def test_vjp_sums_match_brute_force_jacobian(target):
    from jeval_v2.jlens import vjp_sums
    model = tiny_model()
    ids = torch.tensor([[3, 7, 1, 9, 4, 2]])
    w = torch.randn(len(LABELS), 16, dtype=torch.float64)
    sums, pairs = vjp_sums(model, ids, w, target)
    assert pairs == (5 if target == "last" else 15)
    for layer in (1, 2):
        assert torch.allclose(sums[layer - 1], explicit(model, ids, w, layer, target), atol=1e-6)


def test_last_layer_last_target_is_the_unembedding_row():
    from jeval_v2.jlens import vjp_sums
    model = tiny_model()
    ids = torch.tensor([[3, 7, 1, 9]])
    w = torch.randn(len(LABELS), 16, dtype=torch.float64)
    sums, _ = vjp_sums(model, ids, w, "last")
    # at the final layer only t = t' contributes, and its Jacobian is the identity
    assert torch.allclose(sums[-1], w)


def test_margin_and_spearman():
    scores = np.array([[3.0, 1.0, 1.0, 1.0, 1.0]])
    assert margin(scores)[0] == 2.0
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


def test_module_literal_reads_bare_name_keys(tmp_path):
    source = tmp_path / "m.py"
    source.write_text('A = "a"\nGOLD: dict = {A: ["x", "y"]}\nRULES = [("m", "d", 1)]\n')
    assert module_literal(source, "GOLD") == {"A": ["x", "y"]}
    assert module_literal(source, "RULES") == [("m", "d", 1)]


def test_tfidf_classify_matches_triage_arithmetic():
    vocab = {"never": 0, "run": 1, "never_run": 2}
    coef = np.zeros((len(LABELS), 3))
    coef[0, 0] = 2.0  # CONSTRAINT likes "never"
    coef[1, 1] = 1.0  # PROCEDURAL likes "run"
    model = (vocab, np.ones(3), coef, np.zeros(len(LABELS)))
    assert tfidf_classify(model, "Never deploy") == "CONSTRAINT"
    assert tfidf_classify(model, "run tests") == "PROCEDURAL"


def test_full_jacobian_sums_agree_with_label_row_sums():
    from jeval_v2.jlens import vjp_sums
    from jeval_v2.jlens_trace import jacobian_sums
    model = tiny_model()
    ids = torch.tensor([[3, 7, 1, 9, 4, 2]])
    w = torch.randn(len(LABELS), 16, dtype=torch.float64)
    full, pairs = jacobian_sums(model, ids, batch=5)  # 16 rows in chunks of 5, last chunk partial
    rows, rows_pairs = vjp_sums(model, ids, w, "all")
    assert pairs == rows_pairs == 15
    # a_k = J^T w_k, so w @ (sum of J) must equal the label-row sums at every layer
    assert torch.allclose(torch.einsum("kd,lde->lke", w, full), rows, atol=1e-8)
