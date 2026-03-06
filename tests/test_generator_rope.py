import unittest

import torch

from src.decoder_generator import (
    ArbitraryOrderDecoder,
    ArbitraryOrderGenerator,
    CausalSequenceDecoder,
    CausalSequenceGenerator,
)


def _build_arbitrary_generator(
    *,
    positional_embedding: str,
    with_history_encoder: bool,
    n_memory_buffer_tokens: int = 0,
) -> ArbitraryOrderGenerator:
    dim_latent = 16
    heads = 4
    decoder = ArbitraryOrderDecoder(
        dim_latent=dim_latent,
        depth=2,
        heads=heads,
        ff_mult=2,
        dropout=0.0,
        flash=False,
        causal=True,
    )
    history_encoder = None
    if with_history_encoder:
        history_encoder = CausalSequenceDecoder(
            dim_latent=dim_latent,
            depth=2,
            heads=heads,
            ff_mult=2,
            dropout=0.0,
            flash=False,
            causal=True,
        )

    model = ArbitraryOrderGenerator(
        decoder=decoder,
        history_encoder=history_encoder,
        N_patches=9,
        patch_size=1,
        n_classes=0,
        dim_latent=dim_latent,
        dim_patch=8,
        positional_embedding=positional_embedding,
        num_diffusion_steps=1,
        diffusion_depth=1,
        diffusion_width=16,
        diffusion_batch_mul=1,
        use_class_conditioning=False,
        n_memory_buffer_tokens=n_memory_buffer_tokens,
    )
    model.eval()
    return model


def _build_causal_generator(
    *,
    positional_embedding: str,
    n_memory_buffer_tokens: int = 0,
) -> CausalSequenceGenerator:
    dim_latent = 16
    heads = 4
    decoder = CausalSequenceDecoder(
        dim_latent=dim_latent,
        depth=2,
        heads=heads,
        ff_mult=2,
        dropout=0.0,
        flash=False,
        causal=False,
    )
    model = CausalSequenceGenerator(
        decoder=decoder,
        N_patches=9,
        patch_size=1,
        n_classes=0,
        dim_latent=dim_latent,
        dim_patch=8,
        positional_embedding=positional_embedding,
        num_diffusion_steps=1,
        diffusion_depth=1,
        diffusion_width=16,
        diffusion_batch_mul=1,
        use_class_conditioning=False,
        n_memory_buffer_tokens=n_memory_buffer_tokens,
    )
    model.eval()
    return model


class TestGeneratorRoPE(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.batch = 2
        self.hist_len = 4
        self.query_len = 4

        self.history = torch.randn(self.batch, self.hist_len, 8)
        self.history_idx = torch.tensor(
            [[0, 1, 2, -1], [3, 4, 5, -1]], dtype=torch.long
        )
        self.history_mask = torch.tensor(
            [[True, True, True, False], [True, True, True, False]], dtype=torch.bool
        )
        self.query_idx = torch.tensor(
            [[0, 3, 6, 8], [2, 4, 5, 7]], dtype=torch.long
        )
        self.target = torch.randn(self.batch, self.query_len, 8)

    def _assert_tensor_finite(self, tensor: torch.Tensor) -> None:
        self.assertTrue(torch.isfinite(tensor).all().item())

    def test_arbitrary_rope_smoke_without_history_encoder(self) -> None:
        model = _build_arbitrary_generator(positional_embedding="rope", with_history_encoder=False)

        out = model.forward(
            history=self.history,
            history_idx=self.history_idx,
            query_idx=self.query_idx,
            condition=None,
            history_mask=self.history_mask,
            causal=True,
        )
        self.assertEqual(out.shape, (self.batch, self.query_len, model.dim_latent))
        self._assert_tensor_finite(out)

        loss = model.train_step(
            history=self.history,
            history_idx=self.history_idx,
            query_idx=self.query_idx,
            condition=None,
            target=self.target,
            history_mask=self.history_mask,
        )
        self.assertEqual(loss.ndim, 0)
        self._assert_tensor_finite(loss)

        sampled, sampled_latent = model.generate(
            history=self.history,
            history_idx=self.history_idx,
            query_idx=self.query_idx[:, :2],
            condition=None,
            history_mask=self.history_mask,
        )
        self.assertEqual(sampled.shape, (self.batch, 2, model.dim_patch))
        self.assertEqual(sampled_latent.shape, (self.batch, 2, model.dim_latent))
        self._assert_tensor_finite(sampled)
        self._assert_tensor_finite(sampled_latent)

    def test_arbitrary_rope_smoke_with_history_encoder(self) -> None:
        model = _build_arbitrary_generator(positional_embedding="rope", with_history_encoder=True)

        out = model.forward(
            history=self.history,
            history_idx=self.history_idx,
            query_idx=self.query_idx,
            condition=None,
            history_mask=self.history_mask,
            causal=True,
        )
        self.assertEqual(out.shape, (self.batch, self.query_len, model.dim_latent))
        self._assert_tensor_finite(out)

        loss = model.train_step(
            history=self.history,
            history_idx=self.history_idx,
            query_idx=self.query_idx,
            condition=None,
            target=self.target,
            history_mask=self.history_mask,
        )
        self.assertEqual(loss.ndim, 0)
        self._assert_tensor_finite(loss)

    def test_causal_sequence_rope_smoke(self) -> None:
        model = _build_causal_generator(positional_embedding="rope")

        out = model.forward(
            history=self.history,
            history_idx=self.history_idx,
            query_idx=self.query_idx,
            condition=None,
            history_mask=self.history_mask,
            causal=True,
        )
        self.assertEqual(out.shape, (self.batch, self.query_len, model.dim_latent))
        self._assert_tensor_finite(out)

        loss = model.train_step(
            history=self.history,
            history_idx=self.history_idx,
            query_idx=self.query_idx,
            condition=None,
            target=self.target,
            history_mask=self.history_mask,
        )
        self.assertEqual(loss.ndim, 0)
        self._assert_tensor_finite(loss)

        sampled, sampled_latent = model.generate(
            history=self.history,
            history_idx=self.history_idx,
            query_idx=self.query_idx[:, :2],
            condition=None,
            history_mask=self.history_mask,
        )
        self.assertEqual(sampled.shape, (self.batch, 2, model.dim_patch))
        self.assertEqual(sampled_latent.shape, (self.batch, 2, model.dim_latent))
        self._assert_tensor_finite(sampled)
        self._assert_tensor_finite(sampled_latent)

    def test_arbitrary_cache_matches_no_cache_rope(self) -> None:
        model = _build_arbitrary_generator(positional_embedding="rope", with_history_encoder=True)

        query_idx = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        reference = model.forward(
            history=self.history,
            history_idx=self.history_idx,
            query_idx=query_idx,
            condition=None,
            history_mask=self.history_mask,
            causal=False,
        )

        cache = model.init_kv_cache()
        pieces = []
        for step in range(query_idx.shape[1]):
            step_out = model.forward(
                history=self.history,
                history_idx=self.history_idx,
                query_idx=query_idx[:, step : step + 1],
                condition=None,
                history_mask=self.history_mask,
                causal=False,
                cache=cache,
            )
            pieces.append(step_out)
        cached = torch.cat(pieces, dim=1)

        self.assertEqual(cached.shape, reference.shape)
        self._assert_tensor_finite(cached)
        torch.testing.assert_close(cached, reference, atol=1e-5, rtol=1e-5)

    def test_arbitrary_regression_non_rope_embeddings(self) -> None:
        for positional_embedding in ("learned", "sinusoidal"):
            with self.subTest(positional_embedding=positional_embedding):
                model = _build_arbitrary_generator(
                    positional_embedding=positional_embedding,
                    with_history_encoder=False,
                )

                out = model.forward(
                    history=self.history,
                    history_idx=self.history_idx,
                    query_idx=self.query_idx,
                    condition=None,
                    history_mask=self.history_mask,
                    causal=True,
                )
                self.assertEqual(out.shape, (self.batch, self.query_len, model.dim_latent))
                self._assert_tensor_finite(out)

                sampled, sampled_latent = model.generate(
                    history=self.history,
                    history_idx=self.history_idx,
                    query_idx=self.query_idx[:, :2],
                    condition=None,
                    history_mask=self.history_mask,
                )
                self.assertEqual(sampled.shape, (self.batch, 2, model.dim_patch))
                self.assertEqual(sampled_latent.shape, (self.batch, 2, model.dim_latent))
                self._assert_tensor_finite(sampled)
                self._assert_tensor_finite(sampled_latent)

    def test_arbitrary_memory_tokens_affect_empty_history(self) -> None:
        model = _build_arbitrary_generator(
            positional_embedding="rope",
            with_history_encoder=True,
            n_memory_buffer_tokens=2,
        )
        self.assertIsNotNone(model.memory_buffer_tokens)

        batch = 2
        empty_history = torch.empty(batch, 0, model.dim_patch)
        empty_idx = torch.empty(batch, 0, dtype=torch.long)
        empty_mask = torch.empty(batch, 0, dtype=torch.bool)
        query_idx = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)

        with torch.no_grad():
            model.memory_buffer_tokens.zero_()
            out_zero = model.forward(
                history=empty_history,
                history_idx=empty_idx,
                query_idx=query_idx,
                condition=None,
                history_mask=empty_mask,
                causal=False,
            )
            model.memory_buffer_tokens.fill_(1.0)
            out_one = model.forward(
                history=empty_history,
                history_idx=empty_idx,
                query_idx=query_idx,
                condition=None,
                history_mask=empty_mask,
                causal=False,
            )

        self.assertEqual(out_zero.shape, out_one.shape)
        self.assertEqual(out_zero.shape, (batch, query_idx.shape[1], model.dim_latent))
        self._assert_tensor_finite(out_zero)
        self._assert_tensor_finite(out_one)
        self.assertGreater((out_one - out_zero).abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
