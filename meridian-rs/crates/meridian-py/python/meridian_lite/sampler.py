"""本家の PosteriorMCMCSampler を継承し、NUTS の部分だけを入れ替える。

今は仮の実装で、_draw() の中身は本家の NUTS のまま。Rust に替えるのはここだけ。
"""
import arviz as az
import numpy as np
from meridian import backend, constants
from meridian.model import posterior_sampler


class FastPosteriorSampler(posterior_sampler.PosteriorMCMCSampler):

    def __call__(
        self, n_chains, n_adapt, n_burnin, n_keep, *,
        max_tree_depth=10, seed=None,
        reconstruction_batch_size=constants.DEFAULT_RECONSTRUCTION_BATCH_SIZE,
        **_ignored,
    ):
        # shortcut: 使わない引数は無視している。Rust に替えるときに、未対応の設定を本家へ回す判定を入れる。
        rng = backend.RNGHandler(seed)
        chains = int(np.sum(n_chains))
        latents, trace = self._draw(chains, n_adapt, n_burnin, n_keep, max_tree_depth, rng)
        rng = rng.advance_handler()
        return self._to_inference_data(latents, trace, rng, reconstruction_batch_size)

    def _draw(self, n_chains, n_adapt, n_burnin, n_keep, max_tree_depth, rng):
        """サンプルと記録を、先頭の軸が (chain, draw) の NumPy 配列で返す。"""
        result = backend.xla_windowed_adaptive_nuts(
            n_draws=n_burnin + n_keep,
            joint_dist=self._get_joint_dist_sampling(),
            n_chains=n_chains,
            num_adaptation_steps=n_adapt,
            max_tree_depth=max_tree_depth,
            max_energy_diff=500.0,
            seed=rng.get_kernel_seed(),
        )

        def keep(v):
            v = np.asarray(v)[n_burnin:]
            if v.ndim == 1:  # ステップ幅は全チェーンで共通
                v = np.broadcast_to(v[:, None], (n_keep, n_chains))
            return np.swapaxes(v, 0, 1)

        latents = {k: keep(v) for k, v in result.all_states._asdict().items()}
        trace = {
            k: keep(v) for k, v in result.trace.items()
            if k not in constants.IGNORED_TRACE_METRICS
        }
        return latents, trace

    def _to_inference_data(self, latents, trace, rng, batch_size):
        """本家の後処理で残りの値を求め、本家と同じ形にまとめる。"""
        n_chains, n_keep = trace[constants.N_STEPS].shape
        latents = {k: backend.to_tensor(v) for k, v in latents.items()}
        rebuilt = self._reconstruct_posteriors(
            latents=self._prepare_latents_for_reconstruction(latents),
            rng_handler=rng, batch_size=batch_size,
        )
        posterior = az.convert_to_inference_data(
            self._prepare_mcmc_states(latents, rebuilt),
            coords=self._model_context.create_inference_data_coords(n_chains, n_keep),
            dims=self._model_context.create_inference_data_dims(),
        )
        coords = {constants.CHAIN: np.arange(n_chains), constants.DRAW: np.arange(n_keep)}
        stats = {
            name: trace[k] for k, name in constants.SAMPLE_STATS_METRICS.items() if k in trace
        }
        groups = [posterior]
        for group, values in (("trace", trace), ("sample_stats", stats)):
            groups.append(az.convert_to_inference_data(
                values, group=group, coords=coords,
                dims={k: [constants.CHAIN, constants.DRAW] for k in values},
            ))
        return az.concat(*groups)
