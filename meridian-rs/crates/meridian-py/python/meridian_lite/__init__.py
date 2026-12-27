"""Meridian の推定を速くする。

このモジュールの import だけでは本家を読み込まない。読み込むのは install() を呼んだとき。
"""

SUPPORTED_MERIDIAN = ("2.3.0",)
_original = None


def install(fallback="warn"):
    """これ以降に作るモデルの sample_posterior() を差し替える。

    Args:
      fallback: Rust 版が対応していない設定のときの動き。"warn" は理由を警告して本家で計算し、
        "error" は NotImplementedError を出す。
    """
    global _original
    if fallback not in ("warn", "error"):
        raise ValueError(f'fallback は "warn" か "error" です: {fallback!r}')
    from meridian.model import posterior_sampler
    from meridian.version import __version__

    if __version__ not in SUPPORTED_MERIDIAN:
        raise RuntimeError(
            f"meridian_lite は Meridian {', '.join(SUPPORTED_MERIDIAN)} だけに対応しています"
            f"(今の版: {__version__})"
        )
    from .sampler import FastPosteriorSampler

    FastPosteriorSampler.fallback = fallback
    if posterior_sampler.PosteriorMCMCSampler is not FastPosteriorSampler:
        _original = posterior_sampler.PosteriorMCMCSampler
        posterior_sampler.PosteriorMCMCSampler = FastPosteriorSampler


def uninstall():
    """本家の推定に戻す。"""
    global _original
    if _original is not None:
        from meridian.model import posterior_sampler

        posterior_sampler.PosteriorMCMCSampler = _original
        _original = None
